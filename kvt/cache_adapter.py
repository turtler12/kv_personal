"""Cache adapters for legacy tuples and Transformers DynamicCache objects."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, TypeAlias, cast

TensorLike: TypeAlias = Any
LayerPair: TypeAlias = tuple[TensorLike, TensorLike]
LegacyCache: TypeAlias = tuple[LayerPair, ...]
CACHE_METADATA_FORMAT = "trustrouter.real_kv_transfer.cache.v1"


def is_dynamic_cache(cache: object) -> bool:
    """Return whether ``cache`` looks like a Transformers DynamicCache."""

    return callable(getattr(cache, "to_legacy_cache", None)) or (
        hasattr(cache, "key_cache") and hasattr(cache, "value_cache")
    )


def is_legacy_cache(cache: object) -> bool:
    """Return whether ``cache`` is a tuple/list of ``(key, value)`` layers."""

    if not isinstance(cache, Sequence) or isinstance(cache, bytes | str):
        return False
    sequence = cast(Sequence[object], cache)
    return all(_is_layer_pair(layer) for layer in sequence)


def to_legacy_cache(cache: object) -> LegacyCache:
    """Convert a supported cache object to immutable legacy tuple form."""

    if is_legacy_cache(cache):
        return tuple(_coerce_layer_pair(layer) for layer in cast(Sequence[object], cache))
    to_legacy = getattr(cache, "to_legacy_cache", None)
    if callable(to_legacy):
        raw = to_legacy()
        if not is_legacy_cache(raw):
            raise ValueError("DynamicCache.to_legacy_cache() returned an invalid cache")
        return tuple(_coerce_layer_pair(layer) for layer in cast(Sequence[object], raw))
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if isinstance(key_cache, Sequence) and isinstance(value_cache, Sequence):
        keys = cast(Sequence[TensorLike], key_cache)
        values = cast(Sequence[TensorLike], value_cache)
        if len(keys) != len(values):
            raise ValueError("DynamicCache key/value layer counts differ")
        return tuple((key, value) for key, value in zip(keys, values, strict=True))
    layers = getattr(cache, "layers", None)
    get_seq_length = getattr(cache, "get_seq_length", None)
    if isinstance(layers, Sequence) and callable(get_seq_length):
        length = int(get_seq_length())
        pairs = []
        for layer in layers:
            key = getattr(layer, "keys", None)
            value = getattr(layer, "values", None)
            if key is None or value is None:
                raise ValueError("StaticCache contains an uninitialized layer")
            pairs.append((key[..., :length, :], value[..., :length, :]))
        return tuple(pairs)
    raise TypeError("unsupported cache type")


def create_cache(
    layer_pairs: Sequence[LayerPair],
    *,
    dynamic: bool = False,
) -> LegacyCache | object:
    """Create a legacy tuple or a Transformers DynamicCache from layer pairs."""

    legacy = _validated_legacy(layer_pairs)
    if dynamic:
        return create_dynamic_cache(legacy)
    return legacy


def create_dynamic_cache(layer_pairs: Sequence[LayerPair]) -> object:
    """Create a Transformers DynamicCache without importing transformers at module import."""

    legacy = _validated_legacy(layer_pairs)
    dynamic_cache = _load_dynamic_cache_class()
    return _dynamic_from_legacy(legacy, dynamic_cache)


def slice_cache(
    cache: object,
    *,
    start: int | None = None,
    end: int | None = None,
    sequence_axis: int = -2,
    preserve_type: bool = True,
) -> LegacyCache | object:
    """Slice all layer keys and values along the cache sequence axis."""

    legacy = to_legacy_cache(cache)
    sliced = tuple(
        (
            _slice_tensor(key, start=start, end=end, axis=sequence_axis),
            _slice_tensor(value, start=start, end=end, axis=sequence_axis),
        )
        for key, value in legacy
    )
    if preserve_type and is_dynamic_cache(cache):
        return _dynamic_from_legacy(sliced, cache.__class__)
    return sliced


def cache_shapes(cache: object) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Return per-layer key/value tensor shapes."""

    return tuple((_shape_tuple(key), _shape_tuple(value)) for key, value in to_legacy_cache(cache))


def validate_cache_shapes(
    cache: object,
    *,
    expected_layers: int | None = None,
    sequence_axis: int = -2,
) -> None:
    """Validate layer count and per-layer key/value sequence shapes."""

    legacy = to_legacy_cache(cache)
    if expected_layers is not None and len(legacy) != expected_layers:
        raise ValueError("cache layer count does not match expected_layers")
    for index, (key, value) in enumerate(legacy):
        key_shape = _shape_tuple(key)
        value_shape = _shape_tuple(value)
        if len(key_shape) != len(value_shape):
            raise ValueError(f"cache layer {index} key/value ranks differ")
        key_axis = sequence_axis if sequence_axis >= 0 else len(key_shape) + sequence_axis
        value_axis = sequence_axis if sequence_axis >= 0 else len(value_shape) + sequence_axis
        if not 0 <= key_axis < len(key_shape) or not 0 <= value_axis < len(value_shape):
            raise ValueError(f"cache layer {index} sequence_axis is out of range")
        if key_shape[key_axis] != value_shape[value_axis]:
            raise ValueError(f"cache layer {index} key/value sequence lengths differ")


def save_cache_safetensors(
    cache: object,
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Save a supported cache to a safetensors file atomically."""

    safetensors_torch = cast(Any, import_module("safetensors.torch"))

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tensors = _cache_tensor_map(to_legacy_cache(cache))
    safe_metadata = _safetensors_metadata(cache, metadata)
    temporary_path: Path | None = None
    with tempfile.NamedTemporaryFile(
        delete=False,
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        safetensors_torch.save_file(tensors, str(temporary_path), metadata=safe_metadata)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def load_cache_safetensors(path: str | Path, *, dynamic: bool = False) -> LegacyCache | object:
    """Load a cache saved by :func:`save_cache_safetensors`."""

    safetensors_torch = cast(Any, import_module("safetensors.torch"))

    tensors = cast(Mapping[str, TensorLike], safetensors_torch.load_file(str(path)))
    layer_indices = _layer_indices(tensors)
    legacy = tuple(
        (tensors[f"layers.{index}.key"], tensors[f"layers.{index}.value"])
        for index in layer_indices
    )
    if dynamic:
        return create_dynamic_cache(legacy)
    return legacy


def load_cache_metadata(path: str | Path) -> Mapping[str, str]:
    """Load safetensors metadata without materializing tensors."""

    safetensors = cast(Any, import_module("safetensors"))

    with safetensors.safe_open(str(path), framework="pt") as handle:
        metadata = cast(Mapping[str, str] | None, handle.metadata())
    return {} if metadata is None else dict(metadata)


def _validated_legacy(layer_pairs: Sequence[LayerPair]) -> LegacyCache:
    pairs = cast(Sequence[object], layer_pairs)
    legacy = tuple(_coerce_layer_pair(layer) for layer in pairs)
    validate_cache_shapes(legacy)
    return legacy


def _is_layer_pair(layer: object) -> bool:
    if not isinstance(layer, Sequence) or isinstance(layer, bytes | str):
        return False
    return len(cast(Sequence[object], layer)) == 2


def _coerce_layer_pair(layer: object) -> LayerPair:
    if not _is_layer_pair(layer):
        raise ValueError("cache layer must be a (key, value) pair")
    sequence = cast(Sequence[TensorLike], layer)
    return sequence[0], sequence[1]


def _slice_tensor(
    tensor: TensorLike,
    *,
    start: int | None,
    end: int | None,
    axis: int,
) -> TensorLike:
    shape = _shape_tuple(tensor)
    normalized_axis = axis if axis >= 0 else len(shape) + axis
    if not 0 <= normalized_axis < len(shape):
        raise ValueError("sequence_axis is out of range")
    slices = [slice(None)] * len(shape)
    slices[normalized_axis] = slice(start, end)
    return tensor[tuple(slices)]


def _shape_tuple(tensor: TensorLike) -> tuple[int, ...]:
    shape = getattr(tensor, "shape", None)
    if shape is None:
        raise ValueError("cache tensors must expose a shape")
    return tuple(int(dimension) for dimension in shape)


def _cache_tensor_map(cache: LegacyCache) -> dict[str, TensorLike]:
    tensors: dict[str, TensorLike] = {}
    for index, (key, value) in enumerate(cache):
        tensors[f"layers.{index}.key"] = _contiguous(key)
        tensors[f"layers.{index}.value"] = _contiguous(value)
    return tensors


def _contiguous(tensor: TensorLike) -> TensorLike:
    detach = getattr(tensor, "detach", None)
    if callable(detach):
        tensor = detach()
    cpu = getattr(tensor, "cpu", None)
    if callable(cpu):
        tensor = cpu()
    contiguous = getattr(tensor, "contiguous", None)
    return contiguous() if callable(contiguous) else tensor


def _safetensors_metadata(
    cache: object,
    metadata: Mapping[str, str] | None,
) -> dict[str, str]:
    safe_metadata = {
        "format": CACHE_METADATA_FORMAT,
        "layers": str(len(to_legacy_cache(cache))),
        "shapes": json.dumps(cache_shapes(cache), separators=(",", ":")),
    }
    if metadata is not None:
        for key, value in metadata.items():
            safe_metadata[str(key)] = str(value)
    return safe_metadata


def _layer_indices(tensors: Mapping[str, TensorLike]) -> tuple[int, ...]:
    indices: set[int] = set()
    for name in tensors:
        parts = name.split(".")
        if len(parts) == 3 and parts[0] == "layers" and parts[2] in {"key", "value"}:
            indices.add(int(parts[1]))
    ordered = tuple(sorted(indices))
    if not ordered:
        raise ValueError("safetensors file contains no cache layers")
    if ordered != tuple(range(len(ordered))):
        raise ValueError("cache layer indices must be contiguous from zero")
    for index in ordered:
        if f"layers.{index}.key" not in tensors or f"layers.{index}.value" not in tensors:
            raise ValueError(f"missing key/value tensor for cache layer {index}")
    return ordered


def _load_dynamic_cache_class() -> type[object]:
    transformers = cast(Any, import_module("transformers"))
    return cast(type[object], transformers.DynamicCache)


def _dynamic_from_legacy(legacy: LegacyCache, dynamic_cache_class: type[object]) -> object:
    # New Transformers DynamicCache layers expose their backing tensors directly.
    # Adopt the mapped tensors instead of `from_legacy_cache`, whose first update
    # concatenates into a second full-size allocation. That duplicate is fatal for
    # million-token caches even though the original cache itself fits.
    cache = dynamic_cache_class()
    layers = getattr(cache, "layers", None)
    layer_class = getattr(cache, "layer_class_to_replicate", None)
    if isinstance(layers, list) and isinstance(layer_class, type):
        for key, value in legacy:
            layer = layer_class()
            if not all(hasattr(layer, name) for name in ("keys", "values", "is_initialized")):
                break
            layer.keys = key
            layer.values = value
            layer.is_initialized = True
            layers.append(layer)
        else:
            return cache
        layers.clear()

    from_legacy = getattr(dynamic_cache_class, "from_legacy_cache", None)
    if callable(from_legacy):
        return from_legacy(legacy)
    update = getattr(cache, "update", None)
    if callable(update):
        for index, (key, value) in enumerate(legacy):
            update(key, value, index)
        return cache
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        cache_any = cast(Any, cache)
        cache_any.key_cache = [key for key, _value in legacy]
        cache_any.value_cache = [value for _key, value in legacy]
        return cache
    raise TypeError("DynamicCache class cannot be constructed from legacy cache")
