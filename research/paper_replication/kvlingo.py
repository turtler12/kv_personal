# pyright: reportMissingImports=false
"""Paper-faithful KV-Lingo runner for Qwen3-0.6B -> Qwen3-1.7B.

This is an independent implementation of Castin et al., *KV-Lingo: Learning
KV-Cache Translators with Distillation* (arXiv:2609.32610v1), sections 3 and
appendices C/E.  It intentionally implements only the shape-preserving,
head-mixing, pre-key-normalisation Qwen3-0.6B -> 1.7B experiment.

Input is JSONL with exactly ``id``, ``prefix``, ``continuation`` and ``split``
(``train``, ``dev`` or ``eval``).  Prefixes must already contain the rendered
Qwen3 generation template.  Both strings are encoded with
``add_special_tokens=False``.  Model arguments must be pinned local snapshot
paths; this module never downloads models or data.

Typical full replication::

    python -m research.paper_replication.kvlingo run \
      --source-model /models/Qwen3-0.6B-SNAPSHOT \
      --target-model /models/Qwen3-1.7B-SNAPSHOT \
      --dataset data/kvlingo.jsonl --output runs/kvlingo-s2l \
      --dataset-sha256 EXPECTED_SHA256

The paper defaults are 400 stage-1 conversations, 5,000 stage-2 updates,
effective batch 8, learning rate 1e-4 for this pair/direction, 5% warmup,
cosine decay, clipping at 1, and no weight decay.  ``--smoke`` is a separate,
explicitly recorded non-replication configuration.  Stages can also be run
separately with ``fit``, ``train`` and ``evaluate``.  Checkpoints are atomic
and resumable; stage-2 checkpoints include optimizer, scheduler, random-number
generator state, shuffled stream cursor, and gradient-accumulation boundary.
``run`` automatically resumes ``OUTPUT/stage2-last.pt`` or reuses
``OUTPUT/stage1.pt``.  ``fit`` refuses to overwrite an existing stage-1 file;
``train --checkpoint PATH`` is the explicit standalone resume interface.

Evaluation writes raw full-vocabulary teacher KL and continuation perplexity,
native-cache and native-reinjection controls, a cache-consumption sanity check,
and synchronized source-prefill, translation, target-handoff and cold target
timings.  The student path never prefills the prefix with the target: it maps
the source cache for ``prefix[:-1]`` and lets the target consume the held-back
last prefix token together with ``continuation[:-1]``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

import torch
from torch import nn
import torch.nn.functional as F


PAPER_URL = "https://arxiv.org/abs/2609.32610v1"
SCHEMA = "kvlingo.paper-replication.qwen3-0.6b-to-1.7b.v1"
SPLITS = ("train", "dev", "eval")


@dataclass(frozen=True)
class Protocol:
    fit_conversations: int = 400
    updates: int = 5_000
    effective_batch: int = 8
    learning_rate: float = 1e-4
    warmup_fraction: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    prefix_cap: int = 16_384
    continuation_cap: int = 2_048
    heldout: int = 64
    pinv_rtol: float = 1e-8


PAPER_PROTOCOL = Protocol()
SMOKE_PROTOCOL = Protocol(
    fit_conversations=2,
    updates=2,
    effective_batch=1,
    prefix_cap=64,
    continuation_cap=16,
    heldout=2,
)


@dataclass(frozen=True)
class Example:
    id: str
    prefix: str
    continuation: str
    split: str


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_sha256(rows: Sequence[Example]) -> str:
    payload = "".join(canonical_json(asdict(row)) + "\n" for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_jsonl(
    path: str | Path,
    *,
    expected_dataset_sha256: str | None = None,
    expected_split_sha256: Mapping[str, str | None] | None = None,
) -> tuple[dict[str, list[Example]], dict[str, str]]:
    path = Path(path)
    file_hash = sha256_file(path)
    if expected_dataset_sha256 and file_hash != expected_dataset_sha256:
        raise ValueError(
            f"dataset SHA-256 mismatch: expected {expected_dataset_sha256}, got {file_hash}"
        )
    result = {name: [] for name in SPLITS}
    ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            required = {"id", "prefix", "continuation", "split"}
            if not required <= set(raw):
                raise ValueError(
                    f"line {line_number} must have id/prefix/continuation/split"
                )
            row = Example(**{name: raw[name] for name in required})
            if (
                not isinstance(row.id, str)
                or not row.id
                or not isinstance(row.prefix, str)
                or not row.prefix
                or not isinstance(row.continuation, str)
                or not row.continuation
                or row.split not in result
            ):
                raise ValueError(f"invalid record on line {line_number}")
            if row.id in ids:
                raise ValueError(f"duplicate id across frozen splits: {row.id}")
            ids.add(row.id)
            result[row.split].append(row)
    if not result["train"] or not result["dev"] or not result["eval"]:
        raise ValueError("dataset must contain nonempty frozen train/dev/eval splits")
    hashes = {name: split_sha256(result[name]) for name in SPLITS}
    for name, expected in (expected_split_sha256 or {}).items():
        if expected and hashes[name] != expected:
            raise ValueError(
                f"{name} split SHA-256 mismatch: expected {expected}, got {hashes[name]}"
            )
    hashes["dataset"] = file_hash
    return result, hashes


def encode_example(
    tokenizer: Any,
    row: Example,
    *,
    prefix_cap: int,
    continuation_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    prefix = tokenizer.encode(row.prefix, add_special_tokens=False)
    continuation = tokenizer.encode(row.continuation, add_special_tokens=False)
    if len(prefix) < 2:
        raise ValueError(
            f"{row.id}: prefix needs at least two tokens for held-back boundary"
        )
    original = {"prefix": len(prefix), "continuation": len(continuation)}
    # Preserve the rendered generation prompt and final assistant boundary.  A
    # right-side truncation would silently turn the held-back token into an
    # arbitrary content token and make continuation metrics meaningless.
    prefix = prefix[-prefix_cap:]
    continuation = continuation[:continuation_cap]
    if not continuation:
        raise ValueError(f"{row.id}: continuation tokenized to an empty sequence")
    return (
        torch.tensor(prefix, dtype=torch.long),
        torch.tensor(continuation, dtype=torch.long),
        original,
    )


def _decoder_layers(model: Any) -> Sequence[Any]:
    base = getattr(model, "model", None)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise ValueError("expected a Qwen3ForCausalLM with model.layers")
    return layers


def _attention(layer: Any) -> Any:
    attention = getattr(layer, "self_attn", None)
    if attention is None or not all(
        hasattr(attention, name) for name in ("k_proj", "v_proj", "k_norm")
    ):
        raise ValueError("expected Qwen3 attention with k_proj, v_proj and k_norm")
    return attention


def _head_dim(attention: Any, config: Any) -> int:
    return int(getattr(attention, "head_dim", getattr(config, "head_dim", 0)))


def _kv_heads(attention: Any, width: int, config: Any) -> int:
    head_dim = _head_dim(attention, config)
    configured = int(getattr(config, "num_key_value_heads", 0))
    if (
        head_dim <= 0
        or width % head_dim
        or (configured and configured * head_dim != width)
    ):
        raise ValueError("Qwen3 KV projection geometry is inconsistent")
    return width // head_dim


@contextmanager
def capture_pre_norm_kv(
    model: Any,
) -> Iterator[list[tuple[torch.Tensor, torch.Tensor]]]:
    """Capture differentiable K before k_norm and V before cache insertion."""

    captured: list[list[torch.Tensor | None]] = [
        [None, None] for _ in _decoder_layers(model)
    ]
    handles = []
    for layer_index, layer in enumerate(_decoder_layers(model)):
        attention = _attention(layer)

        def save_k(
            _module: Any, _inputs: Any, output: torch.Tensor, index: int = layer_index
        ) -> None:
            captured[index][0] = output

        def save_v(
            _module: Any, _inputs: Any, output: torch.Tensor, index: int = layer_index
        ) -> None:
            captured[index][1] = output

        handles.append(attention.k_proj.register_forward_hook(save_k))
        handles.append(attention.v_proj.register_forward_hook(save_v))
    try:
        yield captured  # type: ignore[misc]
    finally:
        for handle in handles:
            handle.remove()


def captured_kv(
    captured: Sequence[Sequence[torch.Tensor | None]], model: Any
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    result = []
    for index, (key, value) in enumerate(captured):
        if key is None or value is None:
            raise RuntimeError(f"capture hook for layer {index} did not run")
        attention = _attention(_decoder_layers(model)[index])
        heads = _kv_heads(attention, key.shape[-1], model.config)
        dim = _head_dim(attention, model.config)
        # Linear maps use token rows with every KV head concatenated.
        key_rows = key.reshape(key.shape[0], key.shape[1], heads * dim)
        value_rows = value.reshape(value.shape[0], value.shape[1], heads * dim)
        result.append((key_rows, value_rows))
    return result


class HeadMixingTranslator(nn.Module):
    """Separate, no-bias, full-head K/V maps for corresponding layers."""

    def __init__(self, layers: int, source_width: int, target_width: int) -> None:
        super().__init__()
        self.layers = layers
        self.source_width = source_width
        self.target_width = target_width
        self.key_maps = nn.ModuleList(
            nn.Linear(source_width, target_width, bias=False, dtype=torch.float32)
            for _ in range(layers)
        )
        self.value_maps = nn.ModuleList(
            nn.Linear(source_width, target_width, bias=False, dtype=torch.float32)
            for _ in range(layers)
        )

    def forward(
        self, source: Sequence[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if len(source) != self.layers:
            raise ValueError(f"expected {self.layers} source layers, got {len(source)}")
        return [
            (
                self.key_maps[index](key.float()),
                self.value_maps[index](value.float()),
            )
            for index, (key, value) in enumerate(source)
        ]


class SecondMoments:
    """Per-layer FP64 sufficient statistics for the stage-1 normal equations."""

    def __init__(
        self,
        layers: int,
        source_width: int,
        target_width: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.count = 0
        self.xx = [
            torch.zeros(source_width, source_width, dtype=torch.float64, device=device)
            for _ in range(layers)
        ]
        self.xx_v = [
            torch.zeros(source_width, source_width, dtype=torch.float64, device=device)
            for _ in range(layers)
        ]
        self.xy_k = [
            torch.zeros(source_width, target_width, dtype=torch.float64, device=device)
            for _ in range(layers)
        ]
        self.xy_v = [
            torch.zeros(source_width, target_width, dtype=torch.float64, device=device)
            for _ in range(layers)
        ]

    def add(
        self,
        source: Sequence[tuple[torch.Tensor, torch.Tensor]],
        target: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        if len(source) != len(self.xx) or len(target) != len(self.xx):
            raise ValueError("stage-1 source/target layer count mismatch")
        token_count = int(source[0][0].shape[1])
        self.count += token_count
        device = self.xx[0].device
        for index, ((source_k, source_v), (target_k, target_v)) in enumerate(
            zip(source, target, strict=True)
        ):
            sk = source_k.reshape(-1, source_k.shape[-1]).to(
                device=device, dtype=torch.float64
            )
            sv = source_v.reshape(-1, source_v.shape[-1]).to(
                device=device, dtype=torch.float64
            )
            tk = target_k.reshape(-1, target_k.shape[-1]).to(
                device=device, dtype=torch.float64
            )
            tv = target_v.reshape(-1, target_v.shape[-1]).to(
                device=device, dtype=torch.float64
            )
            # K and V share dimensions but not inputs, so each map needs its own XX.
            self.xx[index].add_(sk.T @ sk)
            self.xx_v[index].add_(sv.T @ sv)
            self.xy_k[index].add_(sk.T @ tk)
            self.xy_v[index].add_(sv.T @ tv)


def symmetric_pinv(matrix: torch.Tensor, rtol: float = 1e-8) -> torch.Tensor:
    if matrix.dtype != torch.float64:
        raise TypeError("stage-1 pseudo-inverse must be computed in float64")
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    cutoff = eigenvalues.abs().max() * rtol
    inverse = torch.where(
        eigenvalues > cutoff, eigenvalues.reciprocal(), torch.zeros_like(eigenvalues)
    )
    return (eigenvectors * inverse.unsqueeze(0)) @ eigenvectors.T


def solve_stage1(
    translator: HeadMixingTranslator, moments: SecondMoments, rtol: float = 1e-8
) -> None:
    if moments.count <= 0:
        raise ValueError("cannot solve stage 1 without prefix positions")
    with torch.no_grad():
        for index in range(translator.layers):
            # y = x W^T, hence W = (X^T Y)^T pinv(X^T X).
            key = moments.xy_k[index].T @ symmetric_pinv(moments.xx[index], rtol)
            value = moments.xy_v[index].T @ symmetric_pinv(moments.xx_v[index], rtol)
            translator.key_maps[index].weight.copy_(key.float())
            translator.value_maps[index].weight.copy_(value.float())


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def target_cache_pairs(
    target_model: Any,
    mapped_pre_norm: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    cache_length: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Apply the target's key norm and RoPE, yielding cache-layout tensors."""

    if len(mapped_pre_norm) != len(_decoder_layers(target_model)):
        raise ValueError("mapped cache does not have one entry per target layer")
    device = next(target_model.parameters()).device
    positions = torch.arange(cache_length, device=device).unsqueeze(0)
    hidden_size = int(target_model.config.hidden_size)
    dummy = torch.zeros(
        (1, cache_length, hidden_size),
        device=device,
        dtype=next(target_model.parameters()).dtype,
    )
    cos, sin = target_model.model.rotary_emb(dummy, positions)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    result = []
    for index, (key_rows, value_rows) in enumerate(mapped_pre_norm):
        attention = _attention(_decoder_layers(target_model)[index])
        heads = _kv_heads(attention, key_rows.shape[-1], target_model.config)
        dim = _head_dim(attention, target_model.config)
        key = key_rows.to(device=device, dtype=dummy.dtype).view(
            1, cache_length, heads, dim
        )
        value = value_rows.to(device=device, dtype=dummy.dtype).view(
            1, cache_length, heads, dim
        )
        key = attention.k_norm(key).transpose(1, 2)
        key = key * cos + _rotate_half(key) * sin
        result.append((key, value.transpose(1, 2)))
    return result


def dynamic_cache(
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]], config: Any
) -> Any:
    from transformers import DynamicCache

    try:
        return DynamicCache(ddp_cache_data=list(pairs), config=config)
    except TypeError:
        cache = DynamicCache()
        if hasattr(cache, "key_cache"):
            cache.key_cache = [key for key, _ in pairs]
            cache.value_cache = [value for _, value in pairs]
            return cache
        return cache.from_legacy_cache(tuple(pairs))


def cache_pairs(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(cache, "to_legacy_cache"):
        raw = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        raw = [(layer.keys, layer.values) for layer in cache.layers]
    elif hasattr(cache, "key_cache"):
        raw = list(zip(cache.key_cache, cache.value_cache, strict=True))
    else:
        raw = cache
    return [(key, value) for key, value in raw]


def _logits_kwargs(model: Any, keep: int) -> dict[str, int]:
    signature = inspect.signature(model.forward)
    return {"logits_to_keep": keep} if "logits_to_keep" in signature.parameters else {}


def suffix_logits(
    model: Any,
    suffix_ids: torch.Tensor,
    cache: Any,
    *,
    cache_length: int,
) -> torch.Tensor:
    """Consume an injected cache with use_cache=False and return all suffix logits."""

    device = next(model.parameters()).device
    inputs = suffix_ids.unsqueeze(0).to(device)
    positions = torch.arange(
        cache_length, cache_length + inputs.shape[1], device=device
    )
    output = model(
        input_ids=inputs,
        past_key_values=cache,
        use_cache=False,
        cache_position=positions,
        position_ids=positions.unsqueeze(0),
        **_logits_kwargs(model, inputs.shape[1]),
    )
    if output.logits.shape[1] != inputs.shape[1]:
        raise RuntimeError("target did not return one logit per suffix token")
    return output.logits


def suffix_logits_with_cache_advancement(
    model: Any,
    suffix_ids: torch.Tensor,
    cache: Any,
    *,
    cache_length: int,
) -> tuple[torch.Tensor, Any]:
    """Consume the whole suffix and return logits plus the resulting cache."""

    device = next(model.parameters()).device
    inputs = suffix_ids.unsqueeze(0).to(device)
    positions = torch.arange(
        cache_length, cache_length + inputs.shape[1], device=device
    )
    output = model(
        input_ids=inputs,
        past_key_values=cache,
        use_cache=True,
        cache_position=positions,
        position_ids=positions.unsqueeze(0),
        **_logits_kwargs(model, inputs.shape[1]),
    )
    if output.logits.shape[1] != inputs.shape[1]:
        raise RuntimeError("target did not return one logit per suffix token")
    return output.logits, output.past_key_values


def cache_sequence_length(cache: Any) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    pairs = cache_pairs(cache)
    if not pairs:
        return 0
    return int(pairs[0][0].shape[-2])


def boundary_logits_with_cache(
    model: Any,
    boundary_id: torch.Tensor,
    cache: Any,
    *,
    cache_length: int,
) -> tuple[torch.Tensor, Any]:
    """Time a real target decode that advances the translated cache by one token."""

    if boundary_id.numel() != 1:
        raise ValueError("boundary timing requires exactly one held-back prefix token")
    device = next(model.parameters()).device
    position = torch.tensor([cache_length], device=device)
    output = model(
        input_ids=boundary_id.reshape(1, 1).to(device),
        past_key_values=cache,
        use_cache=True,
        cache_position=position,
        position_ids=position.unsqueeze(0),
        **_logits_kwargs(model, 1),
    )
    expected = cache_length + 1
    actual = cache_sequence_length(output.past_key_values)
    if actual != expected:
        raise RuntimeError(
            f"target boundary decode did not advance cache to full prefix: {actual} != {expected}"
        )
    return output.logits, output.past_key_values


def _prefix_capture(
    model: Any, ids: torch.Tensor
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], Any]:
    device = next(model.parameters()).device
    with capture_pre_norm_kv(model) as raw:
        output = model(
            input_ids=ids.unsqueeze(0).to(device),
            use_cache=True,
            **_logits_kwargs(model, 1),
        )
    return captured_kv(raw, model), output.past_key_values


def _full_vocab_kl(teacher: torch.Tensor, student: torch.Tensor) -> torch.Tensor:
    return (
        F.kl_div(
            F.log_softmax(student.float(), dim=-1),
            F.log_softmax(teacher.float(), dim=-1),
            reduction="batchmean",
            log_target=True,
        )
        / teacher.shape[1]
    )


def continuation_metrics(
    logits: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor
) -> dict[str, float]:
    labels = labels.to(logits.device)
    kl = _full_vocab_kl(teacher, logits)
    nll = F.cross_entropy(logits[0].float(), labels, reduction="mean")
    return {
        "kl": float(kl.detach()),
        "nll": float(nll.detach()),
        "ppl": float(nll.detach().exp()),
    }


@torch.inference_mode()
def native_split_sanity(
    target_model: Any,
    prefix: torch.Tensor,
    continuation: torch.Tensor,
) -> dict[str, float]:
    """Compare one-shot target logits with the deployment split-cache path."""

    cache_ids = prefix[:-1]
    suffix_ids, labels = _suffix(prefix, continuation)
    target_pre, native_cache = _prefix_capture(target_model, cache_ids)
    native_pairs = cache_pairs(native_cache)
    rebuilt_pairs = target_cache_pairs(
        target_model, target_pre, cache_length=cache_ids.numel()
    )
    if len(native_pairs) != len(rebuilt_pairs):
        raise RuntimeError(
            "native/reconstructed cache layer count mismatch: "
            f"{len(native_pairs)} != {len(rebuilt_pairs)}"
        )
    cache_exact = True
    key_max_abs_delta = 0.0
    value_max_abs_delta = 0.0
    for (native_key, native_value), (rebuilt_key, rebuilt_value) in zip(
        native_pairs, rebuilt_pairs, strict=True
    ):
        if native_key.shape != rebuilt_key.shape or native_key.dtype != rebuilt_key.dtype:
            cache_exact = False
        else:
            cache_exact = cache_exact and torch.equal(native_key, rebuilt_key)
            key_max_abs_delta = max(
                key_max_abs_delta,
                float((native_key.float() - rebuilt_key.float()).abs().max()),
            )
        if (
            native_value.shape != rebuilt_value.shape
            or native_value.dtype != rebuilt_value.dtype
        ):
            cache_exact = False
        else:
            cache_exact = cache_exact and torch.equal(native_value, rebuilt_value)
            value_max_abs_delta = max(
                value_max_abs_delta,
                float((native_value.float() - rebuilt_value.float()).abs().max()),
            )

    def fresh_cache(
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> Any:
        return dynamic_cache(
            [(key.clone(), value.clone()) for key, value in pairs],
            target_model.config,
        )

    native_replay, native_advanced = suffix_logits_with_cache_advancement(
        target_model,
        suffix_ids,
        fresh_cache(native_pairs),
        cache_length=cache_ids.numel(),
    )
    rebuilt_replay, rebuilt_advanced = suffix_logits_with_cache_advancement(
        target_model,
        suffix_ids,
        fresh_cache(rebuilt_pairs),
        cache_length=cache_ids.numel(),
    )
    split = suffix_logits(
        target_model,
        suffix_ids,
        fresh_cache(native_pairs),
        cache_length=cache_ids.numel(),
    )
    full_inputs = torch.cat((prefix, continuation[:-1])).unsqueeze(0)
    full = target_model(
        input_ids=full_inputs.to(next(target_model.parameters()).device),
        use_cache=False,
        **_logits_kwargs(target_model, continuation.numel()),
    ).logits
    if full.shape != split.shape:
        raise RuntimeError(
            f"full/split native logit shape mismatch: {full.shape} != {split.shape}"
        )
    labels = labels.to(full.device)
    split_nll = F.cross_entropy(split[0].float(), labels)
    full_nll = F.cross_entropy(full[0].float(), labels)
    expected_final_cache_tokens = int(cache_ids.numel() + suffix_ids.numel())
    native_final_cache_tokens = cache_sequence_length(native_advanced)
    rebuilt_final_cache_tokens = cache_sequence_length(rebuilt_advanced)
    return {
        # These one-shot/full versus split-cache values are diagnostics.  BF16
        # kernels can select a different argmax for nearly tied logits even
        # when the cache reconstruction below is bit exact.
        "kl": float(_full_vocab_kl(full, split)),
        "max_abs_logit_delta": float((full.float() - split.float()).abs().max()),
        "top1_agreement": float((full.argmax(-1) == split.argmax(-1)).float().mean()),
        "first_token_top1_agreement": float(
            full[:, 0].argmax(-1).eq(split[:, 0].argmax(-1)).float().mean()
        ),
        "split_nll": float(split_nll),
        "split_ppl": float(split_nll.exp()),
        "full_nll": float(full_nll),
        "full_ppl": float(full_nll.exp()),
        # These are the strict deployment-path controls used by preflight.
        "reconstructed_cache_exact": float(cache_exact),
        "reconstructed_key_max_abs_delta": key_max_abs_delta,
        "reconstructed_value_max_abs_delta": value_max_abs_delta,
        "reconstructed_suffix_kl": float(
            _full_vocab_kl(native_replay, rebuilt_replay)
        ),
        "reconstructed_suffix_max_abs_logit_delta": float(
            (native_replay.float() - rebuilt_replay.float()).abs().max()
        ),
        "reconstructed_suffix_logits_exact": float(
            torch.equal(native_replay, rebuilt_replay)
        ),
        "reconstructed_suffix_top1_agreement": float(
            (native_replay.argmax(-1) == rebuilt_replay.argmax(-1)).float().mean()
        ),
        "expected_final_cache_tokens": float(expected_final_cache_tokens),
        "native_final_cache_tokens": float(native_final_cache_tokens),
        "reconstructed_final_cache_tokens": float(rebuilt_final_cache_tokens),
        "native_cache_advanced": float(
            native_final_cache_tokens == expected_final_cache_tokens
        ),
        "reconstructed_cache_advanced": float(
            rebuilt_final_cache_tokens == expected_final_cache_tokens
        ),
    }


def _native_cache_control_passed(metrics: Mapping[str, float]) -> bool:
    return (
        metrics["reconstructed_cache_exact"] == 1.0
        and metrics["reconstructed_suffix_logits_exact"] == 1.0
        and metrics["native_cache_advanced"] == 1.0
        and metrics["reconstructed_cache_advanced"] == 1.0
    )


def _suffix(
    prefix: torch.Tensor, continuation: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.cat((prefix[-1:], continuation[:-1]))
    if inputs.numel() != continuation.numel():
        raise AssertionError("held-back token teacher-forcing alignment failed")
    return inputs, continuation


def example_logits(
    source_model: Any,
    target_model: Any,
    translator: HeadMixingTranslator,
    prefix: torch.Tensor,
    continuation: torch.Tensor,
    *,
    need_native_reinjection: bool = False,
    need_full_native: bool = False,
) -> dict[str, torch.Tensor]:
    cache_ids = prefix[:-1]
    suffix_ids, labels = _suffix(prefix, continuation)
    with torch.no_grad():
        source_pre, _ = _prefix_capture(source_model, cache_ids)
        target_pre, native_cache = _prefix_capture(target_model, cache_ids)
        teacher = suffix_logits(
            target_model, suffix_ids, native_cache, cache_length=cache_ids.numel()
        )
    mapped = translator(source_pre)
    translated_cache = dynamic_cache(
        target_cache_pairs(target_model, mapped, cache_length=cache_ids.numel()),
        target_model.config,
    )
    student = suffix_logits(
        target_model, suffix_ids, translated_cache, cache_length=cache_ids.numel()
    )
    result = {"teacher": teacher.detach(), "student": student, "labels": labels}
    if need_native_reinjection:
        native_rebuilt = dynamic_cache(
            target_cache_pairs(
                target_model, target_pre, cache_length=cache_ids.numel()
            ),
            target_model.config,
        )
        with torch.no_grad():
            result["native_reinjected"] = suffix_logits(
                target_model, suffix_ids, native_rebuilt, cache_length=cache_ids.numel()
            )
    if need_full_native:
        with torch.no_grad():
            full_inputs = torch.cat((prefix, continuation[:-1])).unsqueeze(0)
            full_output = target_model(
                input_ids=full_inputs.to(next(target_model.parameters()).device),
                use_cache=False,
                **_logits_kwargs(target_model, continuation.numel()),
            )
            if full_output.logits.shape[1] != continuation.numel():
                raise RuntimeError(
                    "full native target did not return continuation-aligned logits"
                )
            result["full_native"] = full_output.logits
    return result


def cosine_schedule(
    optimizer: torch.optim.Optimizer, updates: int, warmup_fraction: float
) -> Any:
    warmup = int(updates * warmup_fraction)

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / warmup
        progress = (step - warmup) / max(1, updates - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _rng_state() -> dict[str, Any]:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one durable progress record and flush it for live supervision."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(record), sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def checkpoint_payload(
    translator: HeadMixingTranslator,
    *,
    stage: str,
    metadata: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    update: int = 0,
    cursor: int = 0,
    order: Sequence[int] = (),
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "stage": stage,
        "translator": {
            name: value.detach().cpu()
            for name, value in translator.state_dict().items()
        },
        "geometry": {
            "layers": translator.layers,
            "source_width": translator.source_width,
            "target_width": translator.target_width,
        },
        "metadata": dict(metadata),
        "training": {"update": update, "cursor": cursor, "order": list(order)},
        "rng": _rng_state(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    return payload


def load_translator(
    path: str | Path, device: torch.device
) -> tuple[HeadMixingTranslator, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported KV-Lingo checkpoint schema")
    geometry = payload["geometry"]
    translator = HeadMixingTranslator(**geometry).to(device)
    translator.load_state_dict(payload["translator"], strict=True)
    return translator, payload


def _metadata(
    args: argparse.Namespace, hashes: Mapping[str, str], protocol: Protocol
) -> dict[str, Any]:
    paper_values = asdict(PAPER_PROTOCOL)
    actual_values = asdict(protocol)
    deviations = [
        f"{name}: paper={paper_values[name]!r}, run={value!r}"
        for name, value in actual_values.items()
        if value != paper_values[name]
    ]
    if args.smoke:
        deviations.insert(
            0,
            "--smoke is an explicitly reduced functional check, not a full paper replication",
        )
    deviations.extend(
        (
            f"single training seed ({args.seed}); paper reports the mean of seeds 42, 43 and 44",
            "uses the published S->L learning rate 1e-4 (or explicit override) without reproducing the paper's learning-rate sweep",
            f"timings use PyTorch {args.attention_backend} rather than a production serving engine such as vLLM",
            "evaluation currently covers held-out continuation KL/PPL and cache controls, not the paper's downstream QA suite",
        )
    )
    if args.native_sanity_calibration == "explicit override":
        deviations.append(
            "native full/split diagnostic KL reference explicitly set to "
            f"{args.native_sanity_kl_threshold}"
        )
    return {
        "paper": PAPER_URL,
        "direction": "Qwen3-0.6B -> Qwen3-1.7B",
        "source_model": str(Path(args.source_model).resolve()),
        "target_model": str(Path(args.target_model).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "hashes": dict(hashes),
        "protocol": asdict(protocol),
        "capture": "pre-k_norm K, pre-RoPE; V projection output",
        "translator": "separate corresponding-layer full-head linear K/V maps, no bias",
        "attention_backend": args.attention_backend,
        "seed": args.seed,
        "scope": "shape-preserving head-mixing Qwen3-0.6B -> Qwen3-1.7B continuation replication",
        "prefix_truncation": "left truncation preserves final chat-template generation boundary",
        "native_sanity_kl_threshold": args.native_sanity_kl_threshold,
        "native_sanity_kl_threshold_role": "full/split numerical diagnostic only",
        "native_sanity_calibration": args.native_sanity_calibration,
        "native_sanity_examples": args.native_sanity_examples,
        "native_sanity_min_prefix": 0 if args.smoke else args.native_sanity_min_prefix,
        "deviations": deviations,
    }


def _validate_checkpoint_data(
    payload: Mapping[str, Any], metadata: Mapping[str, Any]
) -> None:
    old = payload["metadata"]
    for field in ("source_model", "target_model"):
        if old[field] != metadata[field]:
            raise ValueError(f"checkpoint {field} pin differs from current run")
    if old["hashes"] != metadata["hashes"]:
        raise ValueError("checkpoint dataset/split hashes differ from current run")
    if old["protocol"] != metadata["protocol"]:
        raise ValueError("checkpoint protocol differs from current run")
    for field in ("attention_backend", "seed", "scope"):
        if field not in old:
            raise ValueError(f"checkpoint is missing required identity field: {field}")
        if old[field] != metadata.get(field):
            raise ValueError(f"checkpoint {field} differs from current run")


def _load_models(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for name in ("source_model", "target_model"):
        path = Path(getattr(args, name))
        if not path.is_dir():
            raise ValueError(
                f"--{name.replace('_', '-')} must be a pinned local snapshot directory"
            )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    source_tokenizer = AutoTokenizer.from_pretrained(
        args.source_model, local_files_only=True
    )
    if source_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError(
            "shape-preserving KV-Lingo requires identical source/target tokenizers"
        )
    source = (
        AutoModelForCausalLM.from_pretrained(
            args.source_model,
            local_files_only=True,
            dtype=dtype,
            attn_implementation=args.attention_backend,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target_model,
            local_files_only=True,
            dtype=dtype,
            attn_implementation=args.attention_backend,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    if len(_decoder_layers(source)) != len(_decoder_layers(target)):
        raise ValueError(
            "this runner implements only corresponding-layer shape-preserving transfer"
        )
    return source, target, tokenizer


def _new_translator(
    source: Any, target: Any, device: torch.device
) -> HeadMixingTranslator:
    source_attn = _attention(_decoder_layers(source)[0])
    target_attn = _attention(_decoder_layers(target)[0])
    source_width = int(source_attn.k_proj.out_features)
    target_width = int(target_attn.k_proj.out_features)
    return HeadMixingTranslator(
        len(_decoder_layers(target)), source_width, target_width
    ).to(device)


def run_native_preflight(
    args: argparse.Namespace,
    target: Any,
    tokenizer: Any,
    rows: Sequence[Example],
    protocol: Protocol,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    candidates = []
    for row in rows:
        prefix, continuation, original = encode_example(
            tokenizer,
            row,
            prefix_cap=protocol.prefix_cap,
            continuation_cap=protocol.continuation_cap,
        )
        candidates.append((int(prefix.numel()), row, prefix, continuation, original))
    candidates.sort(key=lambda item: (item[0], item[1].id))
    wanted = min(args.native_sanity_examples, len(candidates))
    if wanted == 1:
        selected = [candidates[-1]]
    else:
        indices = {
            round(index * (len(candidates) - 1) / (wanted - 1))
            for index in range(wanted)
        }
        selected = [candidates[index] for index in sorted(indices)]
    records = []
    for effective_prefix, row, prefix, continuation, original in selected:
        metrics = native_split_sanity(target, prefix, continuation)
        record_passed = _native_cache_control_passed(metrics)
        records.append(
            {
                "record_id": row.id,
                "original_tokens": original,
                "effective_prefix_tokens": effective_prefix,
                "effective_continuation_tokens": int(continuation.numel()),
                "metrics": metrics,
                "passed": record_passed,
            }
        )
    longest = max(record["effective_prefix_tokens"] for record in records)
    length_coverage_passed = args.smoke or longest >= args.native_sanity_min_prefix
    passed = all(record["passed"] for record in records) and length_coverage_passed
    result = {
        "schema": SCHEMA,
        "check": (
            "exact pre-norm native-cache reconstruction and identical suffix replay "
            "with cache advancement; one-shot full versus split native is diagnostic"
        ),
        "metadata": dict(metadata),
        "thresholds": {
            "diagnostic_full_split_kl_reference": args.native_sanity_kl_threshold,
            "reconstructed_cache_exact": 1.0,
            "reconstructed_suffix_logits_exact": 1.0,
            "native_cache_advanced": 1.0,
            "reconstructed_cache_advanced": 1.0,
            "minimum_long_prefix_tokens": 0
            if args.smoke
            else args.native_sanity_min_prefix,
        },
        "calibration": args.native_sanity_calibration,
        "summary": {
            "examples": len(records),
            "max_abs_kl": max(abs(record["metrics"]["kl"]) for record in records),
            "minimum_first_token_top1_agreement": min(
                record["metrics"]["first_token_top1_agreement"] for record in records
            ),
            "all_reconstructed_caches_exact": all(
                record["metrics"]["reconstructed_cache_exact"] == 1.0
                for record in records
            ),
            "all_reconstructed_suffix_logits_exact": all(
                record["metrics"]["reconstructed_suffix_logits_exact"] == 1.0
                for record in records
            ),
            "all_caches_advanced": all(
                record["metrics"]["native_cache_advanced"] == 1.0
                and record["metrics"]["reconstructed_cache_advanced"] == 1.0
                for record in records
            ),
            "longest_effective_prefix_tokens": longest,
            "length_coverage_passed": length_coverage_passed,
        },
        "records": records,
        "passed": passed,
    }
    output_path = Path(args.output) / "native-preflight.json"
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output_path)
    if not passed:
        raise RuntimeError(
            f"native full/split preflight failed before training; see {output_path}: "
            f"{result['summary']}"
        )
    return result


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_stage1(
    args: argparse.Namespace,
    source: Any,
    target: Any,
    tokenizer: Any,
    rows: Sequence[Example],
    metadata: Mapping[str, Any],
    protocol: Protocol,
) -> Path:
    checkpoint = Path(args.output) / "stage1.pt"
    if checkpoint.exists():
        raise FileExistsError(
            f"refusing to overwrite existing stage-1 checkpoint: {checkpoint}"
        )
    device = next(target.parameters()).device
    translator = _new_translator(source, target, device)
    moments = SecondMoments(
        translator.layers,
        translator.source_width,
        translator.target_width,
        device=device,
    )
    used = rows[: protocol.fit_conversations]
    if len(used) < protocol.fit_conversations and not args.smoke:
        raise ValueError(
            f"paper stage 1 requires {protocol.fit_conversations} train conversations"
        )
    for row in used:
        prefix, _continuation, _ = encode_example(
            tokenizer,
            row,
            prefix_cap=protocol.prefix_cap,
            continuation_cap=protocol.continuation_cap,
        )
        with torch.no_grad():
            source_pre, _ = _prefix_capture(source, prefix[:-1])
            target_pre, _ = _prefix_capture(target, prefix[:-1])
        moments.add(source_pre, target_pre)
    solve_stage1(translator, moments, protocol.pinv_rtol)
    atomic_save(
        checkpoint,
        checkpoint_payload(
            translator,
            stage="stage1",
            metadata={
                **metadata,
                "fit_records": len(used),
                "fit_prefix_positions": moments.count,
            },
        ),
    )
    return checkpoint


def train_stage2(
    args: argparse.Namespace,
    source: Any,
    target: Any,
    tokenizer: Any,
    rows: Sequence[Example],
    dev_rows: Sequence[Example],
    metadata: Mapping[str, Any],
    protocol: Protocol,
    initial: str | Path,
) -> Path:
    device = next(target.parameters()).device
    translator, payload = load_translator(initial, device)
    _validate_checkpoint_data(payload, metadata)
    optimizer = torch.optim.AdamW(
        translator.parameters(),
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
    )
    scheduler = cosine_schedule(optimizer, protocol.updates, protocol.warmup_fraction)
    update = 0
    cursor = 0
    order: list[int] = []
    if payload["stage"] == "stage2":
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        update = int(payload["training"]["update"])
        cursor = int(payload["training"]["cursor"])
        order = list(payload["training"]["order"])
        _restore_rng(payload["rng"])
    elif payload["stage"] != "stage1":
        raise ValueError("stage 2 must start from a stage1 or stage2 checkpoint")
    translator.train()
    optimizer.zero_grad(set_to_none=True)
    attempt_id = uuid.uuid4().hex
    metrics_path = Path(args.output) / f"stage2-metrics-{attempt_id}.jsonl"
    append_jsonl(
        Path(args.output) / "stage2-attempts.jsonl",
        {
            "schema": SCHEMA,
            "event": "attempt_started",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "attempt_id": attempt_id,
            "metrics_file": metrics_path.name,
            "resumed_from_update": update,
            "checkpoint": str(Path(initial).resolve()),
            "note": "rows in earlier attempt files after resumed_from_update are superseded, not deleted",
        },
    )
    training_started = time.perf_counter()
    while update < protocol.updates:
        update_loss = 0.0
        update_tokens = 0
        for _micro_step in range(protocol.effective_batch):
            if cursor >= len(order):
                order = list(range(len(rows)))
                random.shuffle(order)
                cursor = 0
            row = rows[order[cursor]]
            cursor += 1
            prefix, continuation, _ = encode_example(
                tokenizer,
                row,
                prefix_cap=protocol.prefix_cap,
                continuation_cap=protocol.continuation_cap,
            )
            outputs = example_logits(source, target, translator, prefix, continuation)
            loss = (
                _full_vocab_kl(outputs["teacher"], outputs["student"])
                / protocol.effective_batch
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite KL at update {update + 1}")
            update_loss += float(loss.detach())
            update_tokens += int(continuation.numel())
            loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            translator.parameters(), protocol.max_grad_norm
        )
        if not bool(torch.isfinite(gradient_norm)):
            raise FloatingPointError(f"non-finite gradient norm at update {update + 1}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        update += 1
        append_jsonl(
            metrics_path,
            {
                "schema": SCHEMA,
                "attempt_id": attempt_id,
                "resumed_from_update": int(payload["training"]["update"]),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.perf_counter() - training_started,
                "update": update,
                "updates_total": protocol.updates,
                "progress": update / protocol.updates,
                "examples": protocol.effective_batch,
                "continuation_tokens": update_tokens,
                "full_vocab_kl": update_loss,
                "gradient_norm_before_clip": float(gradient_norm),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "stream_cursor": cursor,
            },
        )
        checkpoint = Path(args.output) / "stage2-last.pt"
        if update % args.save_every == 0 or update == protocol.updates:
            atomic_save(
                checkpoint,
                checkpoint_payload(
                    translator,
                    stage="stage2",
                    metadata=metadata,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    update=update,
                    cursor=cursor,
                    order=order,
                ),
            )
    translator.eval()
    validation_rows = dev_rows[: protocol.heldout]
    if len(validation_rows) < protocol.heldout and not args.smoke:
        raise ValueError(
            f"paper validation requires {protocol.heldout} frozen dev conversations"
        )
    validation_kl = 0.0
    for row in validation_rows:
        prefix, continuation, _ = encode_example(
            tokenizer,
            row,
            prefix_cap=protocol.prefix_cap,
            continuation_cap=protocol.continuation_cap,
        )
        with torch.no_grad():
            outputs = example_logits(source, target, translator, prefix, continuation)
            validation_kl += float(
                _full_vocab_kl(outputs["teacher"], outputs["student"])
            )
    final_checkpoint = Path(args.output) / "stage2-last.pt"
    atomic_save(
        final_checkpoint,
        checkpoint_payload(
            translator,
            stage="stage2",
            metadata={
                **metadata,
                "validation": {
                    "split": "dev",
                    "examples": len(validation_rows),
                    "full_vocab_kl": validation_kl / len(validation_rows),
                },
            },
            optimizer=optimizer,
            scheduler=scheduler,
            update=update,
            cursor=cursor,
            order=order,
        ),
    )
    return final_checkpoint


def _timed_repeated(
    device: torch.device,
    function: Any,
    *,
    warmups: int,
    repetitions: int,
) -> tuple[Any, list[float]]:
    for _ in range(warmups):
        function()
    samples = []
    result = None
    for _ in range(repetitions):
        _sync(device)
        start = time.perf_counter()
        result = function()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1_000)
    return result, samples


@torch.inference_mode()
def evaluate(
    args: argparse.Namespace,
    source: Any,
    target: Any,
    tokenizer: Any,
    rows: Sequence[Example],
    metadata: Mapping[str, Any],
    protocol: Protocol,
    checkpoint: str | Path,
) -> dict[str, Any]:
    device = next(target.parameters()).device
    translator, payload = load_translator(checkpoint, device)
    _validate_checkpoint_data(payload, metadata)
    translator.eval()
    selected = rows[: protocol.heldout]
    if len(selected) < protocol.heldout and not args.smoke:
        raise ValueError(
            f"paper evaluation requires {protocol.heldout} frozen eval conversations"
        )
    totals = {
        name: 0.0
        for name in (
            "kl",
            "student_nll",
            "native_nll",
            "student_ppl",
            "native_ppl",
            "full_native_nll",
            "full_native_ppl",
            "student_token_nll",
            "native_token_nll",
            "tokens",
            "native_reinjection_kl",
            "full_native_split_kl",
        )
    }
    timing_names = (
        "source_prefill_ms",
        "translation_norm_rope_cache_ms",
        "target_boundary_ms",
        "handoff_ms",
        "cold_target_ms",
        "fresh_source_inclusive_ms",
    )
    timings: dict[str, list[float]] = {name: [] for name in timing_names}
    cache_consumed = []
    records = []
    for row in selected:
        prefix, continuation, lengths = encode_example(
            tokenizer,
            row,
            prefix_cap=protocol.prefix_cap,
            continuation_cap=protocol.continuation_cap,
        )
        output = example_logits(
            source,
            target,
            translator,
            prefix,
            continuation,
            need_native_reinjection=True,
            need_full_native=True,
        )
        student = continuation_metrics(
            output["student"], output["teacher"], output["labels"]
        )
        native = continuation_metrics(
            output["teacher"], output["teacher"], output["labels"]
        )
        full_native = continuation_metrics(
            output["full_native"], output["full_native"], output["labels"]
        )
        reinjection_kl = float(
            _full_vocab_kl(output["teacher"], output["native_reinjected"])
        )
        full_native_split_kl = float(
            _full_vocab_kl(output["full_native"], output["teacher"])
        )
        native_control = native_split_sanity(target, prefix, continuation)
        totals["kl"] += student["kl"]
        totals["student_nll"] += student["nll"]
        totals["native_nll"] += native["nll"]
        totals["student_ppl"] += student["ppl"]
        totals["native_ppl"] += native["ppl"]
        totals["full_native_nll"] += full_native["nll"]
        totals["full_native_ppl"] += full_native["ppl"]
        token_count = int(continuation.numel())
        totals["student_token_nll"] += student["nll"] * token_count
        totals["native_token_nll"] += native["nll"] * token_count
        totals["tokens"] += token_count
        totals["native_reinjection_kl"] += reinjection_kl
        totals["full_native_split_kl"] += full_native_split_kl

        cache_ids = prefix[:-1]
        suffix_ids, _ = _suffix(prefix, continuation)
        (source_pre, _), source_samples = _timed_repeated(
            device,
            lambda: _prefix_capture(source, cache_ids),
            warmups=args.timing_warmups,
            repetitions=args.timing_repetitions,
        )

        def build_translated_cache() -> Any:
            mapped = translator(source_pre)
            pairs = target_cache_pairs(target, mapped, cache_length=cache_ids.numel())
            return dynamic_cache(pairs, target.config)

        translated_cache, translation_samples = _timed_repeated(
            device,
            build_translated_cache,
            warmups=args.timing_warmups,
            repetitions=args.timing_repetitions,
        )
        translated_pairs = cache_pairs(translated_cache)
        _, boundary_samples = _timed_repeated(
            device,
            lambda: boundary_logits_with_cache(
                target,
                suffix_ids[:1],
                dynamic_cache(translated_pairs, target.config),
                cache_length=cache_ids.numel(),
            ),
            warmups=args.timing_warmups,
            repetitions=args.timing_repetitions,
        )

        def handoff() -> tuple[torch.Tensor, Any]:
            return boundary_logits_with_cache(
                target,
                suffix_ids[:1],
                build_translated_cache(),
                cache_length=cache_ids.numel(),
            )

        _, handoff_samples = _timed_repeated(
            device,
            handoff,
            warmups=args.timing_warmups,
            repetitions=args.timing_repetitions,
        )
        _, cold_target_samples = _timed_repeated(
            device,
            lambda: target(
                input_ids=prefix.unsqueeze(0).to(device),
                use_cache=True,
                **_logits_kwargs(target, 1),
            ),
            warmups=args.timing_warmups,
            repetitions=args.timing_repetitions,
        )

        def fresh_source_inclusive() -> tuple[torch.Tensor, Any]:
            fresh_source_pre, _ = _prefix_capture(source, cache_ids)
            mapped = translator(fresh_source_pre)
            pairs = target_cache_pairs(target, mapped, cache_length=cache_ids.numel())
            return boundary_logits_with_cache(
                target,
                suffix_ids[:1],
                dynamic_cache(pairs, target.config),
                cache_length=cache_ids.numel(),
            )

        _, inclusive_samples = _timed_repeated(
            device,
            fresh_source_inclusive,
            warmups=args.timing_warmups,
            repetitions=args.timing_repetitions,
        )
        zero_pairs = [
            (torch.zeros_like(key), torch.zeros_like(value))
            for key, value in translated_pairs
        ]
        zero_logits = suffix_logits(
            target,
            suffix_ids[:1],
            dynamic_cache(zero_pairs, target.config),
            cache_length=cache_ids.numel(),
        )
        consumed = not torch.allclose(
            output["student"][:, :1], zero_logits, atol=1e-6, rtol=1e-5
        )
        cache_consumed.append(consumed)
        record_timings = {
            "source_prefill_ms": source_samples,
            "translation_norm_rope_cache_ms": translation_samples,
            "target_boundary_ms": boundary_samples,
            "handoff_ms": handoff_samples,
            "cold_target_ms": cold_target_samples,
            "fresh_source_inclusive_ms": inclusive_samples,
        }
        for name, samples in record_timings.items():
            timings[name].extend(samples)
        records.append(
            {
                "id": row.id,
                "effective_prefix_tokens": int(prefix.numel()),
                "effective_continuation_tokens": int(continuation.numel()),
                "original_tokens": lengths,
                "kl": student["kl"],
                "translated_ppl": student["ppl"],
                "native_ppl": native["ppl"],
                "native_reinjection_kl": reinjection_kl,
                "full_native_split_kl": full_native_split_kl,
                "full_native_split_max_abs_logit_delta": float(
                    (output["full_native"].float() - output["teacher"].float())
                    .abs()
                    .max()
                ),
                "full_native_split_top1_agreement": float(
                    (output["full_native"].argmax(-1) == output["teacher"].argmax(-1))
                    .float()
                    .mean()
                ),
                "full_native_split_first_token_top1_agreement": float(
                    output["full_native"][:, 0]
                    .argmax(-1)
                    .eq(output["teacher"][:, 0].argmax(-1))
                    .float()
                    .mean()
                ),
                "full_native_ppl": full_native["ppl"],
                "native_cache_control": native_control,
                "cache_consumed": consumed,
                "timing_ms": record_timings,
            }
        )
    count = len(selected)
    token_count = int(totals["tokens"])
    translated_token_nll = totals["student_token_nll"] / token_count
    native_token_nll = totals["native_token_nll"] / token_count
    result = {
        "schema": SCHEMA,
        "metadata": dict(metadata),
        "checkpoint": str(Path(checkpoint).resolve()),
        "examples": count,
        "raw": {
            "kl": totals["kl"] / count,
            "continuation_tokens": token_count,
            "translated_nll_token_weighted": translated_token_nll,
            "translated_ppl": math.exp(translated_token_nll),
            "translated_nll_example_mean": totals["student_nll"] / count,
            "translated_ppl_from_example_mean_nll": math.exp(
                totals["student_nll"] / count
            ),
            "translated_ppl_example_mean": totals["student_ppl"] / count,
            "native_nll_token_weighted": native_token_nll,
            "native_ppl": math.exp(native_token_nll),
            "native_nll_example_mean": totals["native_nll"] / count,
            "native_ppl_from_example_mean_nll": math.exp(totals["native_nll"] / count),
            "native_ppl_example_mean": totals["native_ppl"] / count,
            "native_reinjection_kl": totals["native_reinjection_kl"] / count,
            "full_native_split_kl": totals["full_native_split_kl"] / count,
            "full_native_nll_example_mean": totals["full_native_nll"] / count,
            "full_native_ppl_example_mean": totals["full_native_ppl"] / count,
        },
        "sanity": {
            "all_suffix_calls_consumed_cache": all(cache_consumed),
            "native_reinjection_max_kl": max(
                abs(record["native_reinjection_kl"]) for record in records
            ),
            "full_native_split_max_kl": max(
                abs(record["full_native_split_kl"]) for record in records
            ),
            "full_native_split_max_abs_logit_delta": max(
                record["full_native_split_max_abs_logit_delta"] for record in records
            ),
            "full_native_split_top1_agreement": sum(
                record["full_native_split_top1_agreement"] for record in records
            )
            / count,
            "all_full_native_split_first_token_top1_agree": all(
                record["full_native_split_first_token_top1_agreement"] == 1.0
                for record in records
            ),
            "native_split_kl_threshold": args.native_sanity_kl_threshold,
            "native_split_kl_threshold_is_diagnostic": True,
            "all_native_cache_controls_passed": all(
                _native_cache_control_passed(record["native_cache_control"])
                for record in records
            ),
            "all_reconstructed_caches_exact": all(
                record["native_cache_control"]["reconstructed_cache_exact"] == 1.0
                for record in records
            ),
            "all_reconstructed_suffix_logits_exact": all(
                record["native_cache_control"][
                    "reconstructed_suffix_logits_exact"
                ]
                == 1.0
                for record in records
            ),
            "all_native_and_reconstructed_caches_advanced": all(
                record["native_cache_control"]["native_cache_advanced"] == 1.0
                and record["native_cache_control"][
                    "reconstructed_cache_advanced"
                ]
                == 1.0
                for record in records
            ),
        },
        "timing_protocol": {
            "warmups": args.timing_warmups,
            "repetitions": args.timing_repetitions,
            "synchronized": device.type == "cuda",
            "handoff_excludes_source_prefill": True,
            "fresh_source_inclusive_includes_source_prefill": True,
        },
        "timing_mean_ms": {
            name: sum(samples) / len(samples) for name, samples in timings.items()
        },
        "timing_raw_ms": timings,
        "records": records,
    }
    output_path = Path(args.output) / "evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output_path)
    if not result["sanity"]["all_suffix_calls_consumed_cache"]:
        raise RuntimeError(
            "injected-cache sanity failed: target logits did not depend on the cache"
        )
    if not result["sanity"]["all_native_cache_controls_passed"]:
        raise RuntimeError(
            "native cache reconstruction or suffix replay failed; diagnostics were written to "
            f"{output_path}: {result['sanity']}"
        )
    return result


def protocol_from_args(args: argparse.Namespace) -> Protocol:
    base = SMOKE_PROTOCOL if args.smoke else PAPER_PROTOCOL
    values = asdict(base)
    for field in values:
        override = getattr(args, field, None)
        if override is not None:
            values[field] = override
    protocol = Protocol(**values)
    if (
        protocol.fit_conversations <= 0
        or protocol.updates <= 0
        or protocol.effective_batch <= 0
        or protocol.learning_rate <= 0
        or not 0 <= protocol.warmup_fraction < 1
        or protocol.weight_decay < 0
        or protocol.max_grad_norm <= 0
        or protocol.prefix_cap < 2
        or protocol.continuation_cap <= 0
        or protocol.heldout <= 0
        or not 0 < protocol.pinv_rtol < 1
    ):
        raise ValueError("invalid KV-Lingo protocol")
    return protocol


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--attention-backend", choices=("sdpa", "eager"), default="sdpa"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dataset-sha256")
    for split in SPLITS:
        parser.add_argument(f"--{split}-sha256")
    parser.add_argument("--fit-conversations", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--effective-batch", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--warmup-fraction", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--prefix-cap", type=int)
    parser.add_argument("--continuation-cap", type=int)
    parser.add_argument("--heldout", type=int)
    parser.add_argument("--pinv-rtol", type=float)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--timing-warmups", type=int, default=1)
    parser.add_argument("--timing-repetitions", type=int, default=3)
    parser.add_argument("--native-sanity-kl-threshold", type=float)
    parser.add_argument("--native-sanity-examples", type=int, default=4)
    parser.add_argument("--native-sanity-min-prefix", type=int, default=128)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "train", "evaluate", "run"):
        child = subparsers.add_parser(command)
        _add_common(child)
        if command in ("train", "evaluate"):
            child.add_argument("--checkpoint", required=True)
    return parser


def run_resume_checkpoint(output: str | Path) -> Path | None:
    output = Path(output)
    for name in ("stage2-last.pt", "stage1.pt"):
        checkpoint = output / name
        if checkpoint.exists():
            return checkpoint
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        args.save_every <= 0
        or args.timing_warmups < 0
        or args.timing_repetitions <= 0
        or args.native_sanity_examples <= 0
        or args.native_sanity_min_prefix < 2
        or (
            args.native_sanity_kl_threshold is not None
            and (
                not math.isfinite(args.native_sanity_kl_threshold)
                or args.native_sanity_kl_threshold < 0
            )
        )
    ):
        raise ValueError("save interval and timing repetition settings must be valid")
    protocol = protocol_from_args(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    splits, hashes = load_jsonl(
        args.dataset,
        expected_dataset_sha256=args.dataset_sha256,
        expected_split_sha256={
            name: getattr(args, f"{name}_sha256") for name in SPLITS
        },
    )
    Path(args.output).mkdir(parents=True, exist_ok=True)
    source, target, tokenizer = _load_models(args)
    if args.native_sanity_kl_threshold is None:
        if next(target.parameters()).dtype == torch.bfloat16:
            args.native_sanity_kl_threshold = 1e-2
            args.native_sanity_calibration = (
                "BF16 full/split numerical diagnostic reference 0.01; acceptance requires "
                "bit-exact reconstruction of the native cache, bit-exact identical-suffix "
                "logits, and correct native/reconstructed cache advancement"
            )
        else:
            args.native_sanity_kl_threshold = 1e-3
            args.native_sanity_calibration = (
                "float32 full/split numerical diagnostic reference 0.001; acceptance requires "
                "bit-exact reconstruction of the native cache, bit-exact identical-suffix "
                "logits, and correct native/reconstructed cache advancement"
            )
    else:
        args.native_sanity_calibration = "explicit override"
    metadata = _metadata(args, hashes, protocol)
    run_native_preflight(args, target, tokenizer, splits["dev"], protocol, metadata)
    resume_checkpoint = (
        run_resume_checkpoint(args.output) if args.command == "run" else None
    )
    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
    elif args.command in ("fit", "run"):
        checkpoint = fit_stage1(
            args, source, target, tokenizer, splits["train"], metadata, protocol
        )
        if args.command == "fit":
            print(checkpoint)
            return 0
    else:
        checkpoint = Path(args.checkpoint)
    if args.command in ("train", "run"):
        checkpoint = train_stage2(
            args,
            source,
            target,
            tokenizer,
            splits["train"],
            splits["dev"],
            metadata,
            protocol,
            checkpoint,
        )
        if args.command == "train":
            print(checkpoint)
            return 0
    result = evaluate(
        args, source, target, tokenizer, splits["eval"], metadata, protocol, checkpoint
    )
    print(json.dumps(result["raw"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
