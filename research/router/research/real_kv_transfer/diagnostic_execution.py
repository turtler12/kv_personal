"""Real-checkpoint diagnostic execution for fitted KV-transfer mappers.

This module is deliberately isolated from the existing pipeline entrypoints.  It
uses their public and private helpers, but keeps replay orchestration injectable
so CPU tests can validate the metric wiring without loading large checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import write_artifact_json
from .config import load_config
from .evaluate import (
    kl_divergence_from_logits,
    oracle_forced_multistep_fidelity,
    top1_agreement,
)
from .execution import (
    BoundaryVariants,
    _attention_cosines_by_layer,
    _clone_legacy,
    _greedy_rollout,
    _score_continuation,
)
from .k_replay import ReplayMetrics, run_replay
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import QwenRotaryAdapter
from .pipeline import RealKvTransferPipeline, _capture_attention_outputs, _decode_boundary
from .cache_adapter import create_dynamic_cache, to_legacy_cache

SCHEMA_VERSION = "kv-transfer-diagnostic-execution/v1"
DIAGNOSTIC_SPLIT = "diagnostic_validation"
DEFAULT_DATASET_SPLIT = "validation"
_FORBIDDEN_DATASET_SPLITS = {"test", "final", "final_test", "heldout_test"}


def _torch() -> Any:
    import torch

    return torch


def token_hash(tokens: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(token)) for token in tokens).encode("utf-8")).hexdigest()


def validate_dataset_split(split: str) -> str:
    normalized = str(split).strip()
    if normalized.lower() in _FORBIDDEN_DATASET_SPLITS:
        raise ValueError("diagnostic replay must not use test/final dataset splits")
    if not normalized:
        raise ValueError("dataset split must be non-empty")
    return normalized


def _walk_values(value: Any) -> list[Any]:
    values = [value]
    if isinstance(value, Mapping):
        for item in value.values():
            values.extend(_walk_values(item))
    elif isinstance(value, list | tuple):
        for item in value:
            values.extend(_walk_values(item))
    return values


def load_excluded_sample_ids(run_dir: Path) -> set[str]:
    """Load token hashes and exact IDs already used by evaluation artifacts."""

    excluded: set[str] = set()
    for path in list(run_dir.rglob("evaluation_sample_ids.json")) + list(run_dir.rglob("sample_ids.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for value in _walk_values(payload):
            if isinstance(value, Mapping):
                for key in ("token_hash", "token_sha256", "exact_id", "id"):
                    item = value.get(key)
                    if item is not None:
                        excluded.add(str(item))
            elif isinstance(value, str):
                excluded.add(value)
    return excluded


@dataclass(frozen=True, slots=True)
class DiagnosticChunk:
    tokens: tuple[int, ...]
    token_offset: int
    token_sha256: str
    exact_id: str
    split: str = DIAGNOSTIC_SPLIT
    source_dataset_split: str = DEFAULT_DATASET_SPLIT

    def to_sample(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "token_offset": self.token_offset,
            "token_hash": self.token_sha256,
            "token_sha256": self.token_sha256,
            "exact_id": self.exact_id,
            "split": self.split,
            "source_dataset_split": self.source_dataset_split,
        }


def load_diagnostic_validation_chunks(
    *,
    tokenizer: Any,
    dataset_loader: Callable[..., Any] | None = None,
    dataset_id: str = "Salesforce/wikitext",
    name: str | None = "wikitext-103-raw-v1",
    split: str = DEFAULT_DATASET_SPLIT,
    revision: str | None = None,
    text_key: str = "text",
    chunk_length: int,
    count: int,
    chunk_offset: int,
    excluded_ids: set[str] | None = None,
    allow_final_split: bool = False,
) -> list[DiagnosticChunk]:
    """Load fresh disjoint WikiText chunks after ``chunk_offset``.

    ``chunk_offset`` is counted in complete chunks.  Starting after that offset
    makes it easy to reserve low-index chunks for final evaluation and prove the
    replay split never consumes them.  The returned samples retain token offsets
    and content hashes for auditability.
    """

    if chunk_length <= 0 or count < 0 or chunk_offset < 0:
        raise ValueError("chunk_length must be positive and count/chunk_offset non-negative")
    if allow_final_split:
        split = str(split).strip()
        if not split:
            raise ValueError("dataset split must be non-empty")
    else:
        split = validate_dataset_split(split)
    excluded_ids = set(excluded_ids or set())
    if dataset_loader is None:
        from datasets import load_dataset as dataset_loader

    kwargs: dict[str, Any] = {"path": dataset_id, "split": split}
    if name is not None:
        kwargs["name"] = name
    if revision is not None:
        kwargs["revision"] = revision
    dataset = dataset_loader(**kwargs)
    text = "\n\n".join(str(row[text_key]) for row in dataset if str(row[text_key]).strip())
    token_ids = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    chunks: list[DiagnosticChunk] = []
    first_chunk = chunk_offset + 1
    sample_index = 0
    chunk_index = first_chunk
    while len(chunks) < count:
        start = chunk_index * chunk_length
        chunk = token_ids[start : start + chunk_length]
        if len(chunk) != chunk_length:
            raise ValueError(f"WikiText diagnostic split supplied only {len(chunks)} complete chunks")
        digest = token_hash(chunk)
        exact_id = f"wikitext:{split}:chunk-{chunk_index}:offset-{start}:sha256-{digest[:16]}"
        chunk_index += 1
        if digest in excluded_ids or exact_id in excluded_ids:
            continue
        chunks.append(
            DiagnosticChunk(
                tokens=tuple(chunk),
                token_offset=start,
                token_sha256=digest,
                exact_id=exact_id,
                source_dataset_split=split,
            )
        )
        sample_index += 1
    return chunks


def _sync(device: Any | None = None) -> None:
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def oracle_forced_decode_logits(
    model: Any,
    oracle_logits: Any,
    oracle_cache: Any,
    candidate_logits: Any,
    candidate_cache: Any,
    *,
    steps: int,
) -> tuple[Any, Any, list[int]]:
    """True oracle-forced decoding.

    At every step the target oracle greedy token is fed into both caches.  The
    function returns the next-step logits collected from the oracle and candidate
    paths, plus the oracle tokens used for forcing.
    """

    if steps <= 0:
        raise ValueError("steps must be positive")
    torch = _torch()
    oracle_dynamic = create_dynamic_cache(_clone_legacy(oracle_cache))
    candidate_dynamic = create_dynamic_cache(_clone_legacy(candidate_cache))
    position = int(to_legacy_cache(oracle_cache)[0][0].shape[2])
    ref_next = oracle_logits
    cand_next = candidate_logits
    ref_logits = []
    cand_logits = []
    forced: list[int] = []
    for offset in range(steps):
        ref_logits.append(ref_next.detach())
        cand_logits.append(cand_next.detach())
        if offset == steps - 1:
            break
        token = torch.argmax(ref_next, dim=-1, keepdim=True)
        forced.append(int(token.item()))
        cache_position = torch.tensor([position + offset], device=token.device, dtype=torch.long)
        with torch.inference_mode():
            ref_out = model(
                input_ids=token,
                past_key_values=oracle_dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
            cand_out = model(
                input_ids=token,
                past_key_values=candidate_dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        oracle_dynamic = ref_out.past_key_values
        candidate_dynamic = cand_out.past_key_values
        ref_next = ref_out.logits[:, -1, :]
        cand_next = cand_out.logits[:, -1, :]
    return torch.stack(ref_logits, dim=-2), torch.stack(cand_logits, dim=-2), forced


def _common_prefix(first: Sequence[int], second: Sequence[int]) -> int:
    for index, (left, right) in enumerate(zip(first, second, strict=False)):
        if int(left) != int(right):
            return index
    return min(len(first), len(second))


def validate_positive_ints(values: Sequence[int], name: str) -> tuple[int, ...]:
    result = tuple(int(value) for value in values)
    if not result or any(value <= 0 for value in result):
        raise ValueError(f"{name} must contain positive integers")
    return result


@dataclass(slots=True)
class PreparedSample:
    prompt_tokens: Any
    continuation: Any
    source_cache: Any
    oracle_logits: Any
    oracle_cache: Any
    oracle_attentions: list[Any]


def prepare_sample_once(
    source_model: Any,
    target_model: Any,
    tokens: Any,
) -> PreparedSample:
    torch = _torch()
    midpoint = max(2, tokens.shape[1] // 2)
    prompt_tokens = tokens[:, :midpoint]
    continuation = tokens[:, midpoint:]
    prefix = prompt_tokens[:, :-1]
    with torch.inference_mode():
        source_output = source_model(input_ids=prefix, use_cache=True)
    source_cache = to_legacy_cache(source_output.past_key_values)
    with _capture_attention_outputs(target_model) as captured, torch.inference_mode():
        oracle_output = target_model(input_ids=prompt_tokens, use_cache=True)
    oracle_cache = tuple((key.detach(), value.detach()) for key, value in to_legacy_cache(oracle_output.past_key_values))
    return PreparedSample(
        prompt_tokens=prompt_tokens,
        continuation=continuation,
        source_cache=source_cache,
        oracle_logits=oracle_output.logits[:, -1, :].detach(),
        oracle_cache=oracle_cache,
        oracle_attentions=list(captured),
    )


def mapped_variant_from_prepared(
    target_model: Any,
    mapper: Any,
    prepared: PreparedSample,
    *,
    source_rope: Any,
    target_rope: Any,
) -> tuple[BoundaryVariants, float]:
    torch = _torch()
    positions = torch.arange(prepared.prompt_tokens.shape[1] - 1, device=prepared.prompt_tokens.device)
    _sync()
    started = time.perf_counter()
    mapped = map_source_cache_to_target_cache(
        prepared.source_cache,
        mapper,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
    )
    _sync()
    mapping_time = time.perf_counter() - started
    mapped_cache = tuple((layer.keys, layer.values) for layer in mapped)
    boundary = prepared.prompt_tokens[:, -1:]
    with _capture_attention_outputs(target_model) as captured:
        output = _decode_boundary(target_model, boundary, mapped_cache)
    variants = BoundaryVariants(
        logits={"oracle": prepared.oracle_logits, "mapped": output.logits[:, -1, :].detach()},
        caches={
            "oracle": prepared.oracle_cache,
            "mapped": tuple((key.detach(), value.detach()) for key, value in to_legacy_cache(output.past_key_values)),
        },
        attentions={"oracle": prepared.oracle_attentions, "mapped": list(captured)},
    )
    return variants, mapping_time


DIRECT_CANDIDATE_ID = 0


def direct_variant_from_prepared(
    target_model: Any,
    prepared: PreparedSample,
    *,
    source_rope: Any,
    target_rope: Any,
) -> tuple[BoundaryVariants, float]:
    del source_rope, target_rope
    boundary = prepared.prompt_tokens[:, -1:]
    _sync()
    started = time.perf_counter()
    with _capture_attention_outputs(target_model) as captured:
        output = _decode_boundary(target_model, boundary, prepared.source_cache)
    _sync()
    injection_time = time.perf_counter() - started
    variants = BoundaryVariants(
        logits={"oracle": prepared.oracle_logits, "mapped": output.logits[:, -1, :].detach()},
        caches={
            "oracle": prepared.oracle_cache,
            "mapped": tuple((key.detach(), value.detach()) for key, value in to_legacy_cache(output.past_key_values)),
        },
        attentions={"oracle": prepared.oracle_attentions, "mapped": list(captured)},
    )
    return variants, injection_time


class DiagnosticReplayEvaluator:
    """Stateful evaluator that loads each mapper-k artifact once."""

    def __init__(
        self,
        *,
        source_model: Any,
        target_model: Any,
        mapper_paths: Mapping[int, Path],
        device: str,
        source_rope: Any | None = None,
        target_rope: Any | None = None,
        rollout_tokens: int = 32,
        oracle_checkpoints: Sequence[int] = (1, 8, 32, 128),
        mapper_loader: Callable[..., Any] = load_mapper_artifact,
        prepare_fn: Callable[..., PreparedSample] = prepare_sample_once,
        mapped_variant_fn: Callable[..., tuple[BoundaryVariants, float]] = mapped_variant_from_prepared,
        direct_variant_fn: Callable[..., tuple[BoundaryVariants, float]] = direct_variant_from_prepared,
        score_continuation_fn: Callable[..., float] = _score_continuation,
        greedy_rollout_fn: Callable[..., list[int]] = _greedy_rollout,
        oracle_forced_fn: Callable[..., tuple[Any, Any, list[int]]] = oracle_forced_decode_logits,
        attention_cosine_fn: Callable[..., list[float]] = _attention_cosines_by_layer,
    ) -> None:
        self.source_model = source_model
        self.target_model = target_model
        self.device = device
        self.source_rope = source_rope if source_rope is not None else QwenRotaryAdapter(source_model)
        self.target_rope = target_rope if target_rope is not None else QwenRotaryAdapter(target_model)
        self.rollout_tokens = int(rollout_tokens)
        self.oracle_checkpoints = validate_positive_ints(oracle_checkpoints, "oracle_checkpoints")
        self.prepare_fn = prepare_fn
        self.mapped_variant_fn = mapped_variant_fn
        self.direct_variant_fn = direct_variant_fn
        self.score_continuation_fn = score_continuation_fn
        self.greedy_rollout_fn = greedy_rollout_fn
        self.oracle_forced_fn = oracle_forced_fn
        self.attention_cosine_fn = attention_cosine_fn
        self.mappers = {int(k): mapper_loader(path, device=device) for k, path in mapper_paths.items()}
        self._prepared_key: str | None = None
        self._prepared_value: PreparedSample | None = None

    def __call__(self, k: int, sample: Mapping[str, Any]) -> ReplayMetrics:
        torch = _torch()
        candidate_id = int(k)
        mapper = None if candidate_id == DIRECT_CANDIDATE_ID else self.mappers[candidate_id]
        tokens = torch.tensor([list(map(int, sample["tokens"]))], device=self.device, dtype=torch.long)
        if tokens.shape[1] < 3:
            raise ValueError("diagnostic samples need at least prefix, boundary, and continuation tokens")
        sample_key = str(sample.get("token_hash") or sample.get("token_sha256") or token_hash(sample["tokens"]))
        prepared = self._prepared_value if self._prepared_key == sample_key else None
        if prepared is None:
            prepared = self.prepare_fn(self.source_model, self.target_model, tokens)
            self._prepared_key = sample_key
            self._prepared_value = prepared
        continuation = prepared.continuation
        if candidate_id == DIRECT_CANDIDATE_ID:
            variants, mapping_time = self.direct_variant_fn(
                self.target_model,
                prepared,
                source_rope=self.source_rope,
                target_rope=self.target_rope,
            )
            candidate_label = "direct"
        else:
            variants, mapping_time = self.mapped_variant_fn(
                self.target_model,
                mapper,
                prepared,
                source_rope=self.source_rope,
                target_rope=self.target_rope,
            )
            candidate_label = f"mapped-k{candidate_id}"
        oracle_logits = variants.logits["oracle"]
        mapped_logits = variants.logits["mapped"]
        next_kl = kl_divergence_from_logits(oracle_logits, mapped_logits)
        next_top1 = top1_agreement(oracle_logits, mapped_logits)
        nll = self.score_continuation_fn(
            self.target_model,
            mapped_logits,
            variants.caches["mapped"],
            continuation,
        )
        oracle_nll = self.score_continuation_fn(
            self.target_model,
            oracle_logits,
            variants.caches["oracle"],
            continuation,
        )
        ppl = math.exp(float(nll)) if math.isfinite(float(nll)) else float("inf")
        oracle_ppl = math.exp(float(oracle_nll)) if math.isfinite(float(oracle_nll)) else float("inf")
        attention = self.attention_cosine_fn(variants.attentions["oracle"], variants.attentions["mapped"])
        attention_cosine = float(np.mean(attention)) if attention else None
        rollout_steps = min(self.rollout_tokens, max(1, int(continuation.shape[1])))
        oracle_rollout = self.greedy_rollout_fn(
            self.target_model, oracle_logits, variants.caches["oracle"], tokens=rollout_steps
        )
        mapped_rollout = self.greedy_rollout_fn(
            self.target_model, mapped_logits, variants.caches["mapped"], tokens=rollout_steps
        )
        prefix = _common_prefix(oracle_rollout, mapped_rollout)
        agreement = prefix / rollout_steps if rollout_steps else 1.0
        forced_steps = max(self.oracle_checkpoints)
        ref, cand, forced_tokens = self.oracle_forced_fn(
            self.target_model,
            oracle_logits,
            variants.caches["oracle"],
            mapped_logits,
            variants.caches["mapped"],
            steps=forced_steps,
        )
        forced = oracle_forced_multistep_fidelity(ref, cand, checkpoints=self.oracle_checkpoints)
        checkpoint_kl = tuple(
            float(forced["checkpoints"][checkpoint]["mean_kl_from_oracle"])
            for checkpoint in self.oracle_checkpoints
        )
        final_checkpoint = self.oracle_checkpoints[-1]
        return ReplayMetrics(
            next_token_kl=float(next_kl),
            next_token_top1_agreement=float(next_top1),
            oracle_forced_checkpoint_kl=checkpoint_kl,
            continuation_nll=float(nll),
            continuation_perplexity=float(ppl),
            attention_cosine=attention_cosine,
            mapping_time_s=float(mapping_time),
            common_prefix_token_agreement=float(agreement),
            multistep_kl=float(forced["checkpoints"][final_checkpoint]["mean_kl_from_oracle"]),
            extras={
                "boundary_kl": float(next_kl),
                "boundary_top1_agreement": float(next_top1),
                "continuation_oracle_nll": float(oracle_nll),
                "continuation_nll_ratio": float(nll / oracle_nll) if oracle_nll else float("inf"),
                "continuation_oracle_perplexity": float(oracle_ppl),
                "continuation_perplexity_ratio": float(ppl / oracle_ppl) if oracle_ppl else float("inf"),
                "attention_cosines_by_layer": [float(value) for value in attention],
                "oracle_greedy_rollout": [int(value) for value in oracle_rollout],
                "mapped_greedy_rollout": [int(value) for value in mapped_rollout],
                "common_prefix_tokens": int(prefix),
                "oracle_forced_tokens": [int(value) for value in forced_tokens],
                "oracle_forced": forced,
                "candidate_label": candidate_label,
            },
        )


def _mapper_paths(run_dir: Path, checkpoints: Sequence[int]) -> dict[int, Path]:
    result = {}
    for k in checkpoints:
        if int(k) == DIRECT_CANDIDATE_ID:
            continue
        matches = sorted(run_dir.rglob(f"mapper-k{int(k)}.safetensors"))
        if not matches:
            raise FileNotFoundError(f"could not find mapper-k{int(k)}.safetensors under {run_dir}")
        result[int(k)] = matches[0]
    return result


def _attach_diagnostic_provenance(
    result: dict[str, Any],
    output: Path,
    *,
    dataset_id: str,
    dataset_name: str | None,
    dataset_revision: str | None,
    source_dataset_split: str,
    chunk_offset: int,
    count: int,
    chunks: Sequence[DiagnosticChunk],
) -> dict[str, Any]:
    provenance = {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "dataset_revision": dataset_revision,
        "source_dataset_split": source_dataset_split,
        "diagnostic_split": DIAGNOSTIC_SPLIT,
        "chunk_offset": int(chunk_offset),
        "count": int(count),
        "samples": [
            {
                "exact_id": chunk.exact_id,
                "token_hash": chunk.token_sha256,
                "token_sha256": chunk.token_sha256,
                "token_offset": chunk.token_offset,
                "source_dataset_split": chunk.source_dataset_split,
            }
            for chunk in chunks
        ],
    }
    result = dict(result)
    result["diagnostic_provenance"] = provenance
    write_artifact_json(output, result)
    return result


def run_real_replay(
    *,
    config_path: Path,
    run_dir: Path,
    output: Path,
    count: int,
    chunk_offset: int,
    candidate_ks: Sequence[int] | None = None,
    oracle_checkpoints: Sequence[int] = (1, 8, 32, 128),
    rollout_tokens: int = 32,
    baseline_k: int | None = None,
    dataset_split: str = DEFAULT_DATASET_SPLIT,
) -> dict[str, Any]:
    config = load_config(config_path)
    dataset_split = validate_dataset_split(dataset_split)
    raw_candidate_ks = tuple(int(k) for k in (candidate_ks or config.transfer.k_candidates))
    if DIRECT_CANDIDATE_ID in raw_candidate_ks:
        if raw_candidate_ks.count(DIRECT_CANDIDATE_ID) != 1:
            raise ValueError("direct candidate id 0 may appear at most once")
        validate_positive_ints([k for k in raw_candidate_ks if k != DIRECT_CANDIDATE_ID], "candidate_ks")
        resolved_candidate_ks = raw_candidate_ks
    else:
        resolved_candidate_ks = validate_positive_ints(raw_candidate_ks, "candidate_ks")
    resolved_oracle_checkpoints = validate_positive_ints(oracle_checkpoints, "oracle_checkpoints")
    baseline = int(baseline_k if baseline_k is not None else resolved_candidate_ks[0])
    mapper_paths = _mapper_paths(run_dir, resolved_candidate_ks)
    data = config.data
    if data is None:
        raise ValueError("diagnostic replay requires a config data section")
    pipeline = RealKvTransferPipeline(config, run_dir, enforce_acceptance_hardware=False)
    source = pipeline.load_model(config.source)
    target = pipeline.load_model(config.target)
    chunk_length = data.wikitext_prefix_length + data.wikitext_continuation_length
    chunks = load_diagnostic_validation_chunks(
        tokenizer=target.tokenizer,
        dataset_id=data.wikitext.dataset_id,
        name=data.wikitext.name,
        split=dataset_split,
        revision=data.wikitext.revision,
        text_key=data.wikitext.text_key,
        chunk_length=chunk_length,
        count=count,
        chunk_offset=chunk_offset,
        excluded_ids=load_excluded_sample_ids(run_dir),
    )
    device = "cuda" if _torch().cuda.is_available() else "cpu"
    evaluator = DiagnosticReplayEvaluator(
        source_model=source.model,
        target_model=target.model,
        mapper_paths=mapper_paths,
        device=device,
        rollout_tokens=rollout_tokens,
        oracle_checkpoints=resolved_oracle_checkpoints,
    )
    result = run_replay(
        [chunk.to_sample() for chunk in chunks],
        resolved_candidate_ks,
        baseline,
        output,
        evaluator,
        split=DIAGNOSTIC_SPLIT,
    )
    return _attach_diagnostic_provenance(
        result,
        output,
        dataset_id=data.wikitext.dataset_id,
        dataset_name=data.wikitext.name,
        dataset_revision=data.wikitext.revision,
        source_dataset_split=dataset_split,
        chunk_offset=chunk_offset,
        count=count,
        chunks=chunks,
    )


def _candidate_by_k(result: Mapping[str, Any], k: int) -> Mapping[str, Any]:
    for candidate in result.get("aggregate", {}).get("candidates", []):
        if int(candidate.get("k", -1)) == int(k):
            return candidate
    raise ValueError(f"candidate k={k} missing from replay aggregate")


def strict_gate_summary(
    result: Mapping[str, Any], *, mapper_k: int, guard: float = 0.05, recovery_threshold: float = 0.8
) -> dict[str, Any]:
    direct = _candidate_by_k(result, DIRECT_CANDIDATE_ID)
    mapped = _candidate_by_k(result, mapper_k)
    direct_kl32 = float(direct["primary_mean"])
    mapped_kl32 = float(mapped["primary_mean"])
    if direct_kl32 < guard:
        mode = "absolute_mapped_kl32"
        gap_recovery = None
        passed = mapped_kl32 <= guard
    else:
        mode = "direct_to_mapped_gap_recovery"
        gap_recovery = (direct_kl32 - mapped_kl32) / direct_kl32
        passed = gap_recovery >= recovery_threshold
    return {
        "passed": bool(passed),
        "mode": mode,
        "guard_kl32": float(guard),
        "recovery_threshold": float(recovery_threshold),
        "direct_candidate_id": DIRECT_CANDIDATE_ID,
        "mapper_k": int(mapper_k),
        "direct_kl32_mean": direct_kl32,
        "mapped_kl32_mean": mapped_kl32,
        "gap_recovery": gap_recovery,
        "rule": "if mean direct KL32 < guard 0.05, pass iff mapped KL32 <= 0.05; otherwise gap recovery=(direct-mapped)/direct >= 0.8",
    }


def _append_candidate_labels(result: dict[str, Any], mapper_k: int) -> dict[str, Any]:
    labels = {DIRECT_CANDIDATE_ID: "direct", int(mapper_k): f"mapped-k{int(mapper_k)}"}
    result["candidate_labels"] = {str(k): value for k, value in labels.items()}
    for candidate in result.get("aggregate", {}).get("candidates", []):
        candidate["label"] = labels.get(int(candidate["k"]), f"k{candidate['k']}")
    for record in result.get("records", []):
        label = labels.get(int(record["k"]), f"k{record['k']}")
        record["candidate_label"] = label
        record.setdefault("metrics", {}).setdefault("candidate_label", label)
    return result


def run_strict_gate(
    *,
    config_path: Path,
    run_dir: Path,
    output: Path,
    count: int,
    chunk_offset: int,
    mapper_k: int,
    rollout_tokens: int = 32,
    dataset_split: str = DEFAULT_DATASET_SPLIT,
    guard_kl32: float = 0.05,
    recovery_threshold: float = 0.8,
) -> dict[str, Any]:
    result = run_real_replay(
        config_path=config_path,
        run_dir=run_dir,
        output=output,
        count=count,
        chunk_offset=chunk_offset,
        candidate_ks=(DIRECT_CANDIDATE_ID, int(mapper_k)),
        oracle_checkpoints=(1, 8, 32),
        rollout_tokens=rollout_tokens,
        baseline_k=DIRECT_CANDIDATE_ID,
        dataset_split=dataset_split,
    )
    result = _append_candidate_labels(dict(result), mapper_k)
    result["strict_gate"] = strict_gate_summary(
        result, mapper_k=mapper_k, guard=guard_kl32, recovery_threshold=recovery_threshold
    )
    write_artifact_json(output, result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run real-checkpoint KV-transfer diagnostic replay")
    sub = parser.add_subparsers(dest="command")
    replay = sub.add_parser("replay", help="run diagnostic_validation k replay")
    replay.add_argument("--config", type=Path, required=True)
    replay.add_argument("--run-dir", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--count", type=int, required=True)
    replay.add_argument("--chunk-offset", type=int, required=True)
    replay.add_argument("--candidate-ks", type=int, nargs="+", default=None, help="candidate k values")
    replay.add_argument("--checkpoints", type=int, nargs="+", default=None, help="deprecated alias for --candidate-ks")
    replay.add_argument("--oracle-checkpoints", type=int, nargs="+", default=(1, 8, 32, 128))
    replay.add_argument("--rollout-tokens", type=int, default=32)
    replay.add_argument("--baseline-k", type=int, default=None)
    replay.add_argument("--dataset-split", default=DEFAULT_DATASET_SPLIT)
    strict = sub.add_parser("strict-gate", help="run direct-versus-mapped oracle-forced KL32 gate")
    strict.add_argument("--config", type=Path, required=True)
    strict.add_argument("--run-dir", type=Path, required=True)
    strict.add_argument("--output", type=Path, required=True)
    strict.add_argument("--count", type=int, required=True)
    strict.add_argument("--chunk-offset", type=int, required=True)
    strict.add_argument("--mapper-k", type=int, required=True)
    strict.add_argument("--rollout-tokens", type=int, default=32)
    strict.add_argument("--dataset-split", default=DEFAULT_DATASET_SPLIT)
    strict.add_argument("--guard-kl32", type=float, default=0.05)
    strict.add_argument("--recovery-threshold", type=float, default=0.8)
    args = parser.parse_args(argv)
    if args.command not in {"replay", "strict-gate"}:
        parser.print_help()
        raise SystemExit(2)
    if args.command == "strict-gate":
        result = run_strict_gate(
            config_path=args.config,
            run_dir=args.run_dir,
            output=args.output,
            count=args.count,
            chunk_offset=args.chunk_offset,
            mapper_k=args.mapper_k,
            rollout_tokens=args.rollout_tokens,
            dataset_split=args.dataset_split,
            guard_kl32=args.guard_kl32,
            recovery_threshold=args.recovery_threshold,
        )
        print(json.dumps({"schema_version": SCHEMA_VERSION, "output": str(args.output), "strict_gate": result["strict_gate"]}, indent=2))
        return
    result = run_real_replay(
        config_path=args.config,
        run_dir=args.run_dir,
        output=args.output,
        count=args.count,
        chunk_offset=args.chunk_offset,
        candidate_ks=args.candidate_ks or args.checkpoints,
        oracle_checkpoints=args.oracle_checkpoints,
        rollout_tokens=args.rollout_tokens,
        baseline_k=args.baseline_k,
        dataset_split=args.dataset_split,
    )
    print(json.dumps({"schema_version": SCHEMA_VERSION, "output": str(args.output), "selection": result.get("selection")}, indent=2))


if __name__ == "__main__":
    main()
