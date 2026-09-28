"""Validated file transport for independently consumable target KV caches."""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers import DynamicCache


SCHEMA_VERSION = "cross-family-cache-transport/v1"
_SCHEMA_KEYS = {
    "schema_version",
    "target_model_id",
    "prefix_tokens",
    "tensor_dtype",
    "layers",
    "metadata_json",
}


def _pairs(cache: Any) -> tuple[tuple[Tensor, Tensor], ...]:
    if hasattr(cache, "to_legacy_cache"):
        raw = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        raw = tuple((layer.keys, layer.values) for layer in cache.layers)
    else:
        raise TypeError("cache must expose to_legacy_cache() or layers")
    try:
        pairs = tuple((key, value) for key, value in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("cache layers must contain key/value tensor pairs") from exc
    return pairs


def _validate_geometry(
    layers: tuple[tuple[Tensor, Tensor], ...],
    *,
    prefix_tokens: int,
    expected_geometry: tuple[int, int, int] | None = None,
    expected_dtype: torch.dtype | None = None,
) -> tuple[int, int, int, int, torch.dtype]:
    if not layers:
        raise ValueError("cache must contain at least one layer")
    reference_shape: tuple[int, int, int, int] | None = None
    reference_dtype: torch.dtype | None = None
    for layer_index, (key, value) in enumerate(layers):
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            raise ValueError(f"cache layer {layer_index} key and value must be tensors")
        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(
                f"cache layer {layer_index} must have shape "
                "[batch,heads,prefix_tokens,head_dim]"
            )
        if key.shape != value.shape:
            raise ValueError(f"cache layer {layer_index} key/value shapes differ")
        shape = (
            int(key.shape[0]),
            int(key.shape[1]),
            int(key.shape[2]),
            int(key.shape[3]),
        )
        if min(shape) <= 0:
            raise ValueError(f"cache layer {layer_index} dimensions must be positive")
        if shape[2] != prefix_tokens:
            raise ValueError(
                f"cache layer {layer_index} prefix length {shape[2]} "
                f"does not match declared {prefix_tokens}"
            )
        if reference_shape is None:
            reference_shape = shape
        elif shape != reference_shape:
            raise ValueError("all cache layers must have uniform geometry")
        if not key.is_floating_point() or not value.is_floating_point():
            raise ValueError(f"cache layer {layer_index} tensors must use floating dtype")
        if key.dtype != value.dtype:
            raise ValueError(f"cache layer {layer_index} key/value dtypes differ")
        if reference_dtype is None:
            reference_dtype = key.dtype
        elif key.dtype != reference_dtype:
            raise ValueError("all cache layers must use the same dtype")
        if not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"cache layer {layer_index} contains non-finite values")

    assert reference_shape is not None and reference_dtype is not None
    batch, heads, _, head_dim = reference_shape
    if expected_geometry is not None:
        expected_layers, expected_heads, expected_head_dim = expected_geometry
        observed = (len(layers), heads, head_dim)
        if observed != (expected_layers, expected_heads, expected_head_dim):
            raise ValueError(
                f"cache geometry {observed} does not match expected "
                f"{expected_geometry}"
            )
    if expected_dtype is not None and reference_dtype != expected_dtype:
        raise ValueError(
            f"cache dtype {reference_dtype} does not match requested {expected_dtype}; "
            "silent casts are not allowed"
        )
    return len(layers), batch, heads, head_dim, reference_dtype


def export_cache(
    cache: Any,
    path: Path | str,
    target_model_id: str,
    prefix_tokens: int,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Serialize a validated cache as detached CPU tensors."""
    if not isinstance(target_model_id, str) or not target_model_id.strip():
        raise ValueError("target_model_id must be a non-empty string")
    if isinstance(prefix_tokens, bool) or not isinstance(prefix_tokens, int) or prefix_tokens <= 0:
        raise ValueError("prefix_tokens must be a positive integer")
    try:
        metadata_json = json.dumps(dict(metadata or {}), sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must be JSON serializable") from exc
    decoded_metadata = json.loads(metadata_json)
    if not isinstance(decoded_metadata, dict):
        raise ValueError("metadata must serialize to an object")

    layers = _pairs(cache)
    _, _, _, _, dtype = _validate_geometry(layers, prefix_tokens=prefix_tokens)
    cpu_layers = tuple(
        (key.detach().cpu().contiguous(), value.detach().cpu().contiguous())
        for key, value in layers
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "target_model_id": target_model_id,
        "prefix_tokens": prefix_tokens,
        "tensor_dtype": str(dtype),
        "layers": cpu_layers,
        "metadata_json": metadata_json,
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return output


def import_cache(
    path: Path | str,
    target_model_id: str,
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    expected_geometry: tuple[int, int, int],
) -> DynamicCache:
    """Load a cache after exact identity, schema, geometry, and dtype checks."""
    if not isinstance(target_model_id, str) or not target_model_id.strip():
        raise ValueError("target_model_id must be a non-empty string")
    if not isinstance(expected_geometry, tuple) or len(expected_geometry) != 3:
        raise ValueError("expected_geometry must be (layers, heads, head_dim)")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in expected_geometry
    ):
        raise ValueError("expected geometry dimensions must be positive integers")
    try:
        floating_dtype = torch.empty((), dtype=dtype).is_floating_point()
    except (TypeError, RuntimeError) as exc:
        raise ValueError("dtype must be a torch floating dtype") from exc
    if not floating_dtype:
        raise ValueError("dtype must be a torch floating dtype")

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"cannot load cache transport: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != _SCHEMA_KEYS:
        raise ValueError("cache transport does not match the fixed schema")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported cache transport schema version")
    if payload["target_model_id"] != target_model_id:
        raise ValueError("cache target model identity does not match requested target")
    prefix_tokens = payload["prefix_tokens"]
    if isinstance(prefix_tokens, bool) or not isinstance(prefix_tokens, int) or prefix_tokens <= 0:
        raise ValueError("cache transport prefix_tokens must be a positive integer")
    metadata_json = payload["metadata_json"]
    if not isinstance(metadata_json, str):
        raise ValueError("cache transport metadata_json must be a string")
    try:
        metadata = json.loads(metadata_json)
    except json.JSONDecodeError as exc:
        raise ValueError("cache transport metadata_json is invalid") from exc
    if not isinstance(metadata, dict):
        raise ValueError("cache transport metadata must be an object")
    raw_layers = payload["layers"]
    if not isinstance(raw_layers, (tuple, list)):
        raise ValueError("cache transport layers must be a sequence")
    try:
        layers = tuple((item[0], item[1]) for item in raw_layers)
    except (TypeError, IndexError) as exc:
        raise ValueError("cache transport layers must contain key/value pairs") from exc
    if any(not isinstance(item, (tuple, list)) or len(item) != 2 for item in raw_layers):
        raise ValueError("cache transport layers must contain key/value pairs")
    _, _, _, _, stored_dtype = _validate_geometry(
        layers,
        prefix_tokens=prefix_tokens,
        expected_geometry=expected_geometry,
        expected_dtype=dtype,
    )
    if payload["tensor_dtype"] != str(stored_dtype):
        raise ValueError("declared tensor dtype does not match serialized tensors")

    destination = torch.device(device)
    result = DynamicCache()
    for layer_index, (key, value) in enumerate(layers):
        result.update(key.to(destination), value.to(destination), layer_index)
    return result


__all__ = ["SCHEMA_VERSION", "export_cache", "import_cache"]
