# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false
"""Capture and shard real-model KV caches for the Qwen3 transfer POC."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CacheLayer:
    """Keys and values for one decoder layer, shaped batch x heads x seq x dim."""

    keys: Any
    values: Any


@dataclass(frozen=True, slots=True)
class CaptureSpec:
    """Cache capture settings recorded with every shard set."""

    model_id: str
    revision: str
    sample_ids: tuple[str, ...]
    stride: int = 4
    dtype: str = "bfloat16"
    post_rope: bool = True
    rope_stripped: bool = True

    def __post_init__(self) -> None:
        if self.stride <= 0:
            raise ValueError("stride must be positive")
        if not self.model_id or not self.revision:
            raise ValueError("model_id and revision are required")


@dataclass(frozen=True, slots=True)
class CacheShardManifest:
    """Metadata for safetensors shards emitted by capture."""

    spec: CaptureSpec
    output_dir: str
    shards: tuple[str, ...]
    tensor_count: int
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def manifest_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def capture_dynamic_cache(
    model: Any,
    input_ids: Any,
    *,
    attention_mask: Any | None = None,
    forward_kwargs: Mapping[str, Any] | None = None,
) -> tuple[Any, tuple[CacheLayer, ...]]:
    """Run a model prefill and return logits plus post-RoPE DynamicCache layers."""

    kwargs = dict(forward_kwargs or {})
    kwargs.update({"use_cache": True})
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    with _inference_context(input_ids):
        outputs = model(input_ids=input_ids, **kwargs)
    cache = getattr(outputs, "past_key_values", None)
    if cache is None:
        raise ValueError("model output did not include past_key_values")
    return getattr(outputs, "logits", None), normalise_cache_layers(cache)


def normalise_cache_layers(cache: Any) -> tuple[CacheLayer, ...]:
    """Convert HF DynamicCache, legacy tuples, or simple fakes into CacheLayer objects."""

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return tuple(
            CacheLayer(keys=key, values=value)
            for key, value in zip(cache.key_cache, cache.value_cache, strict=True)
        )
    if hasattr(cache, "to_legacy_cache"):
        return normalise_cache_layers(cache.to_legacy_cache())
    layers: list[CacheLayer] = []
    for layer in cache:
        if isinstance(layer, CacheLayer):
            layers.append(layer)
        elif isinstance(layer, tuple) and len(layer) >= 2:
            layers.append(CacheLayer(keys=layer[0], values=layer[1]))
        elif hasattr(layer, "keys") and hasattr(layer, "values"):
            layers.append(CacheLayer(keys=layer.keys, values=layer.values))
        else:
            raise TypeError(f"unsupported cache layer type: {type(layer)!r}")
    return tuple(layers)


def strip_rope_from_cache(
    cache: Sequence[CacheLayer],
    *,
    positions: Any,
    rope: Any | None,
) -> tuple[CacheLayer, ...]:
    """Remove RoPE from keys using an injected rope adapter, leaving values unchanged."""

    stripped: list[CacheLayer] = []
    for layer_index, layer in enumerate(cache):
        keys = (
            layer.keys
            if rope is None
            else _call_rope(rope, "strip", layer.keys, positions, layer_index)
        )
        stripped.append(CacheLayer(keys=keys, values=layer.values))
    return tuple(stripped)


def stride_sample_cache(
    cache: Sequence[CacheLayer], *, stride: int, offset: int = 0
) -> tuple[CacheLayer, ...]:
    """Keep every ``stride`` token along the sequence dimension of cache tensors."""

    if stride <= 0:
        raise ValueError("stride must be positive")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    return tuple(
        CacheLayer(
            keys=_slice_sequence(layer.keys, stride=stride, offset=offset),
            values=_slice_sequence(layer.values, stride=stride, offset=offset),
        )
        for layer in cache
    )


def shard_cache_safetensors(
    cache: Sequence[CacheLayer],
    *,
    output_dir: str | Path,
    spec: CaptureSpec,
    metadata: Mapping[str, str] | None = None,
    tensors_per_shard: int = 16,
) -> CacheShardManifest:
    """Write cache tensors to safetensors shards with reproducibility metadata."""

    if tensors_per_shard <= 0:
        raise ValueError("tensors_per_shard must be positive")
    from safetensors.torch import save_file  # type: ignore

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    base_metadata = {
        "model_id": spec.model_id,
        "revision": spec.revision,
        "stride": str(spec.stride),
        "dtype": spec.dtype,
        "post_rope": str(spec.post_rope).lower(),
        "rope_stripped": str(spec.rope_stripped).lower(),
        "sample_ids_sha256": _hash_sequence(spec.sample_ids),
    }
    if metadata:
        base_metadata.update({str(key): str(value) for key, value in metadata.items()})

    pending: dict[str, Any] = {}
    shards: list[str] = []
    shard_index = 0
    for layer_index, layer in enumerate(cache):
        pending[f"layers.{layer_index}.keys"] = _to_torch_tensor(layer.keys)
        pending[f"layers.{layer_index}.values"] = _to_torch_tensor(layer.values)
        if len(pending) >= tensors_per_shard:
            shard_name = f"cache-{shard_index:05d}.safetensors"
            save_file(pending, path / shard_name, metadata=base_metadata)
            shards.append(shard_name)
            pending = {}
            shard_index += 1
    if pending:
        shard_name = f"cache-{shard_index:05d}.safetensors"
        save_file(pending, path / shard_name, metadata=base_metadata)
        shards.append(shard_name)

    return CacheShardManifest(
        spec=spec,
        output_dir=str(path),
        shards=tuple(shards),
        tensor_count=2 * len(cache),
        metadata=dict(base_metadata),
    )


def load_cache_safetensors(
    input_dir: str | Path,
    *,
    expected_layers: int | None = None,
    device: str = "cpu",
) -> tuple[CacheLayer, ...]:
    """Load a sharded cache directory and fail closed on incomplete geometry."""

    from safetensors.torch import load_file  # type: ignore

    path = Path(input_dir)
    shards = tuple(sorted(path.glob("cache-*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no cache safetensors shards found in {path}")
    tensors: dict[str, Any] = {}
    name_pattern = re.compile(r"layers\.(\d+)\.(keys|values)$")
    for shard in shards:
        for name, tensor in load_file(shard, device=device).items():
            if name in tensors:
                raise ValueError(f"duplicate cache tensor across shards: {name}")
            if name_pattern.fullmatch(name) is None:
                raise ValueError(f"unexpected cache tensor name: {name}")
            tensors[name] = tensor
    indices = sorted({int(name.split(".")[1]) for name in tensors})
    if indices != list(range(len(indices))):
        raise ValueError(f"cache layer indices are not contiguous: {indices}")
    if expected_layers is not None and len(indices) != expected_layers:
        raise ValueError(
            f"cache must contain {expected_layers} layers, found {len(indices)}"
        )
    layers: list[CacheLayer] = []
    for index in indices:
        key_name = f"layers.{index}.keys"
        value_name = f"layers.{index}.values"
        if key_name not in tensors or value_name not in tensors:
            raise ValueError(f"cache layer {index} is missing keys or values")
        keys = tensors[key_name]
        values = tensors[value_name]
        if tuple(keys.shape) != tuple(values.shape) or keys.ndim != 4:
            raise ValueError(
                f"cache layer {index} must have matching rank-4 K/V tensors"
            )
        layers.append(CacheLayer(keys=keys, values=values))
    return tuple(layers)


def _inference_context(reference: Any) -> Any:
    if _is_torch_tensor(reference):
        import torch  # type: ignore

        return torch.inference_mode()
    return _NullContext()


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> bool:
        return False


def _slice_sequence(tensor: Any, *, stride: int, offset: int) -> Any:
    index = slice(offset, None, stride)
    return tensor[:, :, index, ...]


def _call_rope(rope: Any, action: str, keys: Any, positions: Any, layer_index: int) -> Any:
    names = {
        "strip": ("strip_keys", "strip_rope", "strip"),
        "apply": ("apply_keys", "apply_rope", "apply"),
    }[action]
    for name in names:
        method = getattr(rope, name, None)
        if method is None:
            continue
        try:
            return method(keys, positions=positions, layer_index=layer_index)
        except TypeError:
            try:
                return method(keys, positions)
            except TypeError:
                return method(keys)
    raise TypeError(f"rope adapter does not implement {action} for keys")


def _to_torch_tensor(value: Any) -> Any:
    if _is_torch_tensor(value):
        return value.detach().cpu().contiguous()
    import torch  # type: ignore

    return torch.as_tensor(value).cpu().contiguous()


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch")


def _hash_sequence(values: Sequence[str]) -> str:
    payload = json.dumps(list(values), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
