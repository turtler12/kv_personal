# pyright: reportMissingImports=false
"""Minimal Hugging Face runtime for native and cross-model prefix reuse.

The runtime deliberately keeps orchestration out of this module.  It provides
only pinned model loading, immutable dense prefix snapshots, greedy continuation,
and an explicitly configured transfer edge.  FLOP figures are analytical dense
matmul counts; they exclude norms, activations, softmax, sampling, cache copies,
and kernel/communication overhead.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from research.router.research.real_kv_transfer.cache_adapter import to_legacy_cache
from research.router.research.real_kv_transfer.mapper import (
    load_mapper_artifact,
    pack_linear_mapper,
)
from research.router.research.real_kv_transfer.modeling import QwenRotaryAdapter

LayerPair = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Immutable Hugging Face checkpoint identity."""

    model_id: str
    revision: str

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id is required")
        if re.fullmatch(r"[0-9a-fA-F]{40}", self.revision) is None:
            raise ValueError("revision must be a full 40-character commit SHA")


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    model_id: str
    revision: str
    token_hash: str
    cache_kind: str
    mapper_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class PrefixSnapshot:
    """Immutable-by-contract dense KV tensors for one token prefix.

    ``fork`` creates a mutable HF DynamicCache.  The default path shares tensor
    storage with this snapshot; DynamicCache growth replaces each layer tensor
    with a concatenation, so advancing one child cannot mutate its siblings.
    ``deep_clone=True`` is available as a conservative compatibility fallback.
    """

    pairs: tuple[LayerPair, ...]
    length: int
    identity: CacheIdentity

    def __post_init__(self) -> None:
        if self.length < 0:
            raise ValueError("prefix length must be non-negative")
        if self.length == 0 and self.pairs:
            raise ValueError("an empty prefix must not contain cache layers")
        if self.length > 0 and not self.pairs:
            raise ValueError("a non-empty prefix must contain cache layers")
        for index, (key, value) in enumerate(self.pairs):
            if key.ndim != 4 or value.ndim != 4:
                raise ValueError(f"cache layer {index} must be rank four")
            if key.shape[-2] != self.length or value.shape[-2] != self.length:
                raise ValueError(f"cache layer {index} has the wrong prefix length")

    @property
    def resident_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for pair in self.pairs
            for tensor in pair
        )

    def fork(self, *, deep_clone: bool = False) -> Any:
        pairs = (
            tuple((key.clone(), value.clone()) for key, value in self.pairs)
            if deep_clone
            else self.pairs
        )
        return _dynamic_cache_referencing(pairs)


class Backend:
    """Pinned causal-LM backend with prefix capture and deterministic decoding."""

    def __init__(
        self,
        spec: ModelSpec,
        device: str | torch.device,
        dtype: str | torch.dtype = "bfloat16",
        local_files_only: bool = True,
        attention_implementation: str = "sdpa",
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec = spec
        self.device = torch.device(device)
        self.dtype = _resolve_dtype(dtype)
        if attention_implementation not in {"sdpa", "eager"}:
            raise ValueError("attention_implementation must be 'sdpa' or 'eager'")
        if (model is None) != (tokenizer is None):
            raise ValueError("model and tokenizer must be supplied together")
        if model is None:
            tokenizer = AutoTokenizer.from_pretrained(
                spec.model_id,
                revision=spec.revision,
                local_files_only=local_files_only,
                trust_remote_code=False,
            )
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_id,
                revision=spec.revision,
                local_files_only=local_files_only,
                trust_remote_code=False,
                torch_dtype=self.dtype,
                attn_implementation=attention_implementation,
            )
            assert model is not None
            model.to(self.device)
        else:
            set_attention = getattr(model, "set_attn_implementation", None)
            if not callable(set_attention):
                raise TypeError("injected model does not support set_attn_implementation()")
            set_attention(attention_implementation)
            model.to(device=self.device, dtype=self.dtype)
        assert model is not None and tokenizer is not None
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.config = self.model.config
        self.attention_implementation = str(
            getattr(self.config, "_attn_implementation", "unknown")
        )
        if self.attention_implementation != attention_implementation:
            raise ValueError(
                "model loader selected attention implementation "
                f"{self.attention_implementation!r}, requested {attention_implementation!r}"
            )
        signature = inspect.signature(self.model.forward)
        self._supports_logits_to_keep = "logits_to_keep" in signature.parameters
        self._metrics = self._empty_metrics()

    def reset_metrics(self) -> None:
        self._metrics = self._empty_metrics()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def metrics(self) -> dict[str, int | float]:
        metrics = dict(self._metrics)
        metrics["peak_memory_bytes"] = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else 0
        )
        return metrics

    def prefill(self, ids: list[int]) -> PrefixSnapshot:
        token_ids = _validate_ids(ids, name="ids", allow_empty=True)
        if not token_ids:
            return PrefixSnapshot(
                pairs=(),
                length=0,
                identity=CacheIdentity(
                    model_id=self.spec.model_id,
                    revision=self.spec.revision,
                    token_hash=_token_hash(token_ids),
                    cache_kind="native",
                ),
            )
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        self._sync()
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self._forward(input_ids, past_key_values=None, past_length=0)
        self._sync()
        elapsed = time.perf_counter() - started
        pairs = tuple(
            (key.detach(), value.detach())
            for key, value in to_legacy_cache(outputs.past_key_values)
        )
        self._record_forward(tokens=len(token_ids), past_length=0)
        self._metrics["prefill_seconds"] += elapsed
        return PrefixSnapshot(
            pairs=pairs,
            length=len(token_ids),
            identity=CacheIdentity(
                model_id=self.spec.model_id,
                revision=self.spec.revision,
                token_hash=_token_hash(token_ids),
                cache_kind="native",
            ),
        )

    def generate(
        self,
        prefix: PrefixSnapshot,
        suffix_ids: list[int],
        max_new_tokens: int,
    ) -> dict[str, Any]:
        if prefix.identity.model_id != self.spec.model_id or prefix.identity.revision != self.spec.revision:
            raise ValueError("prefix identity does not match backend checkpoint")
        suffix = _validate_ids(suffix_ids, name="suffix_ids")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if max_new_tokens == 0:
            return {
                "text": "",
                "token_ids": [],
                "first_token_seconds": 0.0,
                "first_token_at": None,
                "total_seconds": 0.0,
                "generated_tokens": 0,
                "cache_length": prefix.length,
                "consumed_tokens": 0,
                "truncated": False,
                "stopped_on_eos": False,
                "pending_token_id": None,
            }

        fork_started = time.perf_counter()
        cache = prefix.fork()
        fork_elapsed = time.perf_counter() - fork_started
        self._metrics["cache_fork_seconds"] += fork_elapsed

        self._sync()
        started = time.perf_counter()
        input_ids = torch.tensor([suffix], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            outputs = self._forward(
                input_ids,
                past_key_values=cache,
                past_length=prefix.length,
            )
        self._record_forward(tokens=len(suffix), past_length=prefix.length)
        next_token = int(outputs.logits[0, -1].argmax(dim=-1).item())
        self._sync()
        first_token_at = time.perf_counter()
        first_token_seconds = first_token_at - started
        generated = [next_token]
        eos_ids = _eos_ids(self.tokenizer, self.config)

        while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
            consumed_before = prefix.length + len(suffix) + len(generated) - 1
            step = torch.tensor([[generated[-1]]], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                outputs = self._forward(
                    step,
                    past_key_values=outputs.past_key_values,
                    past_length=consumed_before,
                )
            self._record_forward(tokens=1, past_length=consumed_before)
            generated.append(int(outputs.logits[0, -1].argmax(dim=-1).item()))

        self._sync()
        total_seconds = time.perf_counter() - started
        consumed_generated = max(0, len(generated) - 1)
        cache_length = prefix.length + len(suffix) + consumed_generated
        self._metrics["decode_seconds"] += total_seconds
        self._metrics["generated_tokens"] += len(generated)
        stopped_on_eos = bool(generated and generated[-1] in eos_ids)
        truncated = len(generated) == max_new_tokens and not stopped_on_eos
        return {
            "text": self.tokenizer.decode(generated, skip_special_tokens=True),
            "token_ids": generated,
            "first_token_seconds": first_token_seconds,
            "first_token_at": first_token_at,
            "total_seconds": total_seconds,
            "generated_tokens": len(generated),
            "cache_length": cache_length,
            "consumed_tokens": len(suffix) + consumed_generated,
            "truncated": truncated,
            "stopped_on_eos": stopped_on_eos,
            "pending_token_id": generated[-1],
        }

    def choose(
        self,
        prefix: PrefixSnapshot,
        suffix_ids: list[int],
        labels: list[str],
    ) -> dict[str, Any]:
        """Select one single-token label without entering a decode loop."""

        if prefix.identity.model_id != self.spec.model_id or prefix.identity.revision != self.spec.revision:
            raise ValueError("prefix identity does not match backend checkpoint")
        suffix = _validate_ids(suffix_ids, name="suffix_ids")
        if not labels or any(not isinstance(label, str) or not label for label in labels):
            raise ValueError("labels must be a non-empty list of non-empty strings")
        if len(set(labels)) != len(labels):
            raise ValueError("labels must be unique")
        label_ids: list[int] = []
        for label in labels:
            encoded = self.tokenizer.encode(label, add_special_tokens=False)
            if not isinstance(encoded, list) or len(encoded) != 1:
                raise ValueError(f"label must encode to exactly one token: {label!r}")
            label_ids.append(int(encoded[0]))
        if len(set(label_ids)) != len(label_ids):
            raise ValueError("labels must encode to distinct token IDs")

        fork_started = time.perf_counter()
        cache = prefix.fork()
        self._metrics["cache_fork_seconds"] += time.perf_counter() - fork_started
        input_ids = torch.tensor([suffix], dtype=torch.long, device=self.device)
        label_index = torch.tensor(label_ids, dtype=torch.long, device=self.device)
        self._sync()
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self._forward(
                input_ids,
                past_key_values=cache,
                past_length=prefix.length,
            )
            selected_logits = outputs.logits[0, -1].index_select(0, label_index)
        self._record_forward(tokens=len(suffix), past_length=prefix.length)
        self._sync()
        first_token_at = time.perf_counter()
        elapsed = first_token_at - started
        scores = [float(score) for score in selected_logits.tolist()]
        chosen_index = max(range(len(labels)), key=scores.__getitem__)
        chosen_id = label_ids[chosen_index]
        self._metrics["decode_seconds"] += elapsed
        self._metrics["generated_tokens"] += 1
        return {
            "text": labels[chosen_index],
            "token_ids": [chosen_id],
            "choice_scores": dict(zip(labels, scores, strict=True)),
            "first_token_seconds": elapsed,
            "first_token_at": first_token_at,
            "total_seconds": elapsed,
            "generated_tokens": 1,
            "cache_length": prefix.length + len(suffix),
            "consumed_tokens": len(suffix),
            "truncated": False,
            "stopped_on_eos": False,
            "pending_token_id": chosen_id,
            "stop_reason": "choice_complete",
        }

    def _forward(self, input_ids: torch.Tensor, *, past_key_values: Any, past_length: int) -> Any:
        tokens = int(input_ids.shape[1])
        positions = torch.arange(
            past_length,
            past_length + tokens,
            dtype=torch.long,
            device=self.device,
        )
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones(
                (1, past_length + tokens), dtype=torch.long, device=self.device
            ),
            "position_ids": positions.unsqueeze(0),
            "cache_position": positions,
            "past_key_values": past_key_values,
            "use_cache": True,
            "return_dict": True,
        }
        if self._supports_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        outputs = self.model(**kwargs)
        last_logits = outputs.logits[..., -1, :]
        if not bool(torch.isfinite(last_logits).all().item()):
            raise FloatingPointError(
                "non-finite last-position logits from "
                f"{self.spec.model_id}@{self.spec.revision} on {self.device} "
                f"with dtype={self.dtype} attention={self.attention_implementation} "
                f"at past_length={past_length} input_tokens={tokens}; "
                "stop this result and retry only with a validated attention backend/device/dtype"
            )
        return outputs

    def _record_forward(self, *, tokens: int, past_length: int) -> None:
        self._metrics["forward_calls"] += 1
        self._metrics["input_tokens"] += tokens
        self._metrics["model_forward_flops"] += _dense_forward_flops(
            self.config, tokens=tokens, past_length=past_length
        )

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @staticmethod
    def _empty_metrics() -> dict[str, int | float]:
        return {
            "forward_calls": 0,
            "input_tokens": 0,
            "generated_tokens": 0,
            "model_forward_flops": 0,
            "prefill_seconds": 0.0,
            "decode_seconds": 0.0,
            "cache_fork_seconds": 0.0,
            "cache_clone_bytes": 0,
        }


class Transfer:
    """Explicit directed cache edge from one pinned backend to another.

    A mapper path uses the trained ridge artifact and performs source RoPE
    stripping followed by target RoPE application.  ``path=None`` is an
    explicitly requested, approximate sibling-cache reuse edge and is accepted
    only when tokenizer, cache geometry, and RoPE configuration are identical.
    """

    def __init__(
        self,
        source: Backend,
        target: Backend,
        path: str | Path | None,
        *,
        source_preprocessor: Callable[[tuple[LayerPair, ...]], Sequence[LayerPair]] | None = None,
        mapper_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.source = source
        self.target = target
        self.path = None if path is None else Path(path)
        self.source_preprocessor = source_preprocessor
        self._metrics: dict[str, int | float] = {
            "applications": 0,
            "transfer_seconds": 0.0,
            "mapping_seconds": 0.0,
            "device_transfer_bytes": 0,
            "mapper_flops": 0,
            "mapper_resident_bytes": 0,
        }
        _validate_tokenizers(source.tokenizer, target.tokenizer)
        if self.path is None:
            _validate_direct_geometry(source.config, target.config)
            same_execution_contract = (
                source.spec == target.spec
                and source.dtype == target.dtype
                and source.attention_implementation == target.attention_implementation
            )
            self.kind = (
                "exact_same_checkpoint"
                if same_execution_contract
                else "direct_approximate"
            )
            self.mapper_sha256 = None
            self.artifact = None
            self.runtime = None
        else:
            artifact = load_mapper_artifact(self.path, device="cpu", dtype=torch.float32)
            if (artifact.source_model_id, artifact.source_revision) != (
                source.spec.model_id,
                source.spec.revision,
            ):
                raise ValueError("mapper source identity does not match source backend")
            if (artifact.target_model_id, artifact.target_revision) != (
                target.spec.model_id,
                target.spec.revision,
            ):
                raise ValueError("mapper target identity does not match target backend")
            _validate_mapper_geometry(artifact, source.config, target.config)
            self.kind = "mapped"
            self.mapper_sha256 = _file_sha256(self.path)
            self.artifact = artifact
            self.runtime = pack_linear_mapper(
                artifact, device=target.device, dtype=mapper_dtype
            )
            self._metrics["mapper_resident_bytes"] = self.runtime.resident_bytes

    def reset_metrics(self) -> None:
        resident = self._metrics["mapper_resident_bytes"]
        self._metrics = {
            "applications": 0,
            "transfer_seconds": 0.0,
            "mapping_seconds": 0.0,
            "device_transfer_bytes": 0,
            "mapper_flops": 0,
            "mapper_resident_bytes": resident,
        }

    def metrics(self) -> dict[str, int | float]:
        return dict(self._metrics)

    def apply(
        self,
        prefix: PrefixSnapshot,
        *,
        preprocess: Callable[[tuple[LayerPair, ...]], Sequence[LayerPair]] | None = None,
    ) -> PrefixSnapshot:
        if (prefix.identity.model_id, prefix.identity.revision) != (
            self.source.spec.model_id,
            self.source.spec.revision,
        ):
            raise ValueError("prefix identity does not match transfer source")
        if prefix.identity.cache_kind != "native":
            raise ValueError("transfer requires a native source cache; chaining is disabled")
        pairs: Sequence[LayerPair] = prefix.pairs
        transform = preprocess or self.source_preprocessor
        if transform is not None:
            pairs = tuple(transform(tuple(pairs)))
        if len(pairs) != len(prefix.pairs):
            raise ValueError("source preprocessor changed the cache layer count")

        self.source._sync()
        self.target._sync()
        started = time.perf_counter()
        if self.path is None:
            mapped = tuple(
                (
                    key.to(device=self.target.device, dtype=self.target.dtype),
                    value.to(device=self.target.device, dtype=self.target.dtype),
                )
                for key, value in pairs
            )
            mapping_elapsed = 0.0
            mapper_flops = 0
        else:
            assert self.runtime is not None and self.artifact is not None
            positions = torch.arange(prefix.length, device=pairs[0][0].device)
            source_rope = QwenRotaryAdapter(self.source.model)
            stripped: list[LayerPair] = []
            for layer_index, (key, value) in enumerate(pairs):
                content_key = source_rope.strip_keys(key, positions, layer_index)
                stripped.append(
                    (
                        content_key.to(device=self.target.device, dtype=self.runtime.dtype),
                        value.to(device=self.target.device, dtype=self.runtime.dtype),
                    )
                )
            self.target._sync()
            mapping_started = time.perf_counter()
            layers = self.runtime.map(
                tuple(stripped),
                positions=torch.arange(prefix.length, device=self.target.device),
                source_rope=None,
                target_rope=QwenRotaryAdapter(self.target.model),
            )
            self.target._sync()
            mapping_elapsed = time.perf_counter() - mapping_started
            mapped = tuple(
                (
                    layer.keys.to(dtype=self.target.dtype),
                    layer.values.to(dtype=self.target.dtype),
                )
                for layer in layers
            )
            mapper_flops = _mapper_flops(self.artifact, prefix.length)
        self.target._sync()
        elapsed = time.perf_counter() - started
        transferred_bytes = sum(
            tensor.numel() * tensor.element_size()
            for pair in pairs
            for tensor in pair
            if tensor.device != self.target.device or tensor.dtype != self.target.dtype
        )
        self._metrics["applications"] += 1
        self._metrics["transfer_seconds"] += elapsed
        self._metrics["mapping_seconds"] += mapping_elapsed
        self._metrics["device_transfer_bytes"] += transferred_bytes
        self._metrics["mapper_flops"] += mapper_flops
        return PrefixSnapshot(
            pairs=mapped,
            length=prefix.length,
            identity=CacheIdentity(
                model_id=self.target.spec.model_id,
                revision=self.target.spec.revision,
                token_hash=prefix.identity.token_hash,
                cache_kind=self.kind,
                mapper_sha256=self.mapper_sha256,
            ),
        )


def _dynamic_cache_referencing(pairs: Sequence[LayerPair]) -> Any:
    """Build a DynamicCache whose initial storage aliases ``pairs``."""

    from transformers import DynamicCache

    cache: Any = DynamicCache()
    if hasattr(cache, "layers"):
        from transformers.cache_utils import DynamicLayer

        layers = []
        for key, value in pairs:
            layer = DynamicLayer()
            layer.keys = key
            layer.values = value
            layer.dtype = key.dtype
            layer.device = key.device
            layer.is_initialized = True
            layers.append(layer)
        cache.layers = layers
        return cache
    # Transformers <=4.55 used list-backed DynamicCache storage.
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        cache.key_cache = [key for key, _ in pairs]
        cache.value_cache = [value for _, value in pairs]
        return cache
    # Compatibility fallback copies once but preserves sibling isolation.
    return cache.from_legacy_cache(tuple(pairs))


def _validate_ids(ids: list[int], *, name: str, allow_empty: bool = False) -> list[int]:
    if not isinstance(ids, list) or (not ids and not allow_empty):
        qualifier = "a 1D" if allow_empty else "a non-empty 1D"
        raise ValueError(f"{name} must be {qualifier} list of token IDs")
    if any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids):
        raise ValueError(f"{name} must contain non-negative integers")
    return ids


def _token_hash(ids: Sequence[int]) -> str:
    encoded = json.dumps(list(ids), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    aliases = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return aliases[dtype.lower()]
    except KeyError as error:
        raise ValueError(f"unsupported dtype: {dtype}") from error


def _eos_ids(tokenizer: Any, config: Any) -> set[int]:
    raw = getattr(tokenizer, "eos_token_id", None)
    if raw is None:
        raw = getattr(config, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(item) for item in raw}


def _dense_forward_flops(config: Any, *, tokens: int, past_length: int) -> int:
    hidden = int(config.hidden_size)
    heads = int(config.num_attention_heads)
    kv_heads = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", hidden // heads))
    intermediate = int(config.intermediate_size)
    layers = int(config.num_hidden_layers)
    vocab = int(config.vocab_size)
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    projections = 2 * tokens * hidden * (q_width + 2 * kv_width + q_width)
    mlp = 6 * tokens * hidden * intermediate
    causal_pairs = tokens * past_length + tokens * (tokens + 1) // 2
    attention = 4 * heads * head_dim * causal_pairs
    final_logits = 2 * hidden * vocab
    return layers * (projections + mlp + attention) + final_logits


def _validate_tokenizers(source: Any, target: Any) -> None:
    if source.get_vocab() != target.get_vocab():
        raise ValueError("source and target tokenizer vocabularies differ")
    source_special = {
        str(key): str(value) for key, value in source.special_tokens_map.items()
    }
    target_special = {
        str(key): str(value) for key, value in target.special_tokens_map.items()
    }
    if source_special != target_special:
        raise ValueError("source and target special-token mappings differ")


def _geometry(config: Any) -> tuple[int, int, int, int]:
    heads = int(config.num_attention_heads)
    hidden = int(config.hidden_size)
    return (
        int(config.num_hidden_layers),
        int(config.num_key_value_heads),
        int(getattr(config, "head_dim", hidden // heads)),
        heads,
    )


def _rope_signature(config: Any) -> tuple[Any, Any, Any]:
    scaling = getattr(config, "rope_scaling", None)
    normalized = json.dumps(scaling, sort_keys=True, default=str) if scaling is not None else None
    return (
        getattr(config, "rope_theta", None),
        normalized,
        getattr(config, "max_position_embeddings", None),
    )


def _validate_direct_geometry(source: Any, target: Any) -> None:
    if _geometry(source) != _geometry(target):
        raise ValueError("direct approximate transfer requires identical cache geometry")
    if _rope_signature(source) != _rope_signature(target):
        raise ValueError("direct approximate transfer requires identical RoPE configuration")


def _validate_mapper_geometry(artifact: Any, source: Any, target: Any) -> None:
    source_geometry = _geometry(source)
    target_geometry = _geometry(target)
    if artifact.source_kv_heads != source_geometry[1] or artifact.head_dim != source_geometry[2]:
        raise ValueError("mapper source geometry does not match source model")
    target_layers = sorted(layer.target_layer for layer in artifact.layer_maps)
    if target_layers != list(range(target_geometry[0])):
        raise ValueError("mapper must cover every target layer exactly once")
    for layer in artifact.layer_maps:
        if layer.kv_heads != target_geometry[1]:
            raise ValueError("mapper target KV-head geometry does not match target model")
        if any(head.weights.shape[-1] != target_geometry[2] for head in (*layer.key_maps, *layer.value_maps)):
            raise ValueError("mapper target head dimension does not match target model")


def _mapper_flops(artifact: Any, sequence_length: int) -> int:
    return sum(
        2 * sequence_length * int(head.weights.numel())
        for layer in artifact.layer_maps
        for head in (*layer.key_maps, *layer.value_maps)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synchronize(*devices: str | torch.device) -> None:
    """Synchronize only selected devices; leave other experiments untouched."""

    for device in {torch.device(value) for value in devices}:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()


__all__ = [
    "Backend",
    "CacheIdentity",
    "ModelSpec",
    "PrefixSnapshot",
    "Transfer",
    "synchronize",
]
