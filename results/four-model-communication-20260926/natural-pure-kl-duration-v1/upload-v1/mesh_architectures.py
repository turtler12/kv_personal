"""Cache/content conversion for the four-model communication mesh.

The supported contract is deliberately narrow: dense Hugging Face causal-LM
caches with uniform ``[batch, kv_heads, sequence, head_dim]`` layers from
Granite, Llama, OLMo2, Qwen3, Phi3, or StableLM.  Keys are represented before
rotary position embedding while values are unchanged.  StableLM's non-rotary
key suffix is carried through without modification.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


_SUPPORTED_MODEL_TYPES = frozenset(
    {"granite", "llama", "olmo2", "qwen3", "phi3", "stablelm"}
)


@dataclass(frozen=True, slots=True)
class ArchitectureGeometry:
    model_type: str
    layers: int
    kv_heads: int
    head_dim: int
    rotary_dim: int


def geometry(model: Any) -> ArchitectureGeometry:
    """Return validated dense-cache geometry for a supported frozen model."""

    config = getattr(model, "config", None)
    if config is None:
        raise TypeError("model must expose a config")
    model_type = str(getattr(config, "model_type", ""))
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(f"unsupported mesh architecture: {model_type or '<missing>'}")

    try:
        layers = int(config.num_hidden_layers)
        attention_heads = int(config.num_attention_heads)
        configured_kv_heads = getattr(config, "num_key_value_heads", None)
        kv_heads = attention_heads if configured_kv_heads is None else int(configured_kv_heads)
        hidden_size = int(config.hidden_size)
        head_dim = int(getattr(config, "head_dim", hidden_size // attention_heads))
    except (AttributeError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("model config does not declare valid cache geometry") from exc
    partial = float(getattr(config, "partial_rotary_factor", 1.0))
    rotary_dim = int(head_dim * partial)
    if min(layers, kv_heads, head_dim, rotary_dim) <= 0:
        raise ValueError("cache geometry dimensions must be positive")
    if rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary dimension must be even and no larger than head_dim")
    if model_type != "stablelm" and rotary_dim != head_dim:
        raise ValueError(f"partial RoPE is unsupported for {model_type}")
    return ArchitectureGeometry(model_type, layers, kv_heads, head_dim, rotary_dim)


def cache_pairs(cache: Any) -> tuple[tuple[Tensor, Tensor], ...]:
    """Normalize a Transformers cache to validated key/value tensor pairs."""

    if hasattr(cache, "to_legacy_cache"):
        raw = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        raw = tuple((layer.keys, layer.values) for layer in cache.layers)
    else:
        try:
            raw = tuple(cache)
        except TypeError as exc:
            raise TypeError("cache must expose layers or to_legacy_cache()") from exc
    try:
        raw_layers = tuple(raw)
    except TypeError as exc:
        raise ValueError("cache layers must be key/value pairs") from exc
    if any(not isinstance(item, (tuple, list)) or len(item) != 2 for item in raw_layers):
        raise ValueError("cache layers must be key/value pairs")
    try:
        pairs = tuple((item[0], item[1]) for item in raw_layers)
    except (TypeError, IndexError) as exc:
        raise ValueError("cache layers must be key/value pairs") from exc
    if not pairs:
        raise ValueError("cache must contain at least one layer")
    for index, pair in enumerate(pairs):
        if len(pair) != 2 or not all(isinstance(value, Tensor) for value in pair):
            raise ValueError(f"cache layer {index} must contain two tensors")
        key, value = pair
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
            raise ValueError(f"cache layer {index} must have matching rank-four K/V tensors")
    return pairs


def _rotate_half(values: Tensor) -> Tensor:
    first, second = values.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _model_dtype(model: Any) -> torch.dtype:
    dtype = getattr(model, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        return next(model.parameters()).dtype
    except (AttributeError, StopIteration) as exc:
        raise TypeError("model must expose a floating parameter dtype") from exc


def _rotary_embedding(model: Any) -> Any:
    base = getattr(model, "model", None)
    rotary = getattr(base, "rotary_emb", None)
    if rotary is None or not callable(rotary):
        raise TypeError("model must expose callable model.rotary_emb")
    return rotary


def _validate_position_gate(model: Any, length: int) -> None:
    """Reject positions beyond the model's certified context window.

    Phi3 LongRoPE prefixes on either side of
    ``original_max_position_embeddings`` are valid.  Calling the model's own
    rotary module with the full contiguous prefix length selects the same short
    or long factor regime used during native prefill.
    """

    maximum = int(getattr(model.config, "max_position_embeddings", 0))
    if maximum <= 0 or length > maximum:
        raise ValueError(
            f"prefix length {length} exceeds certified context length {maximum}"
        )


def _angles(model: Any, length: int, rotary_dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    _validate_position_gate(model, length)
    positions = torch.arange(length, dtype=torch.long, device=device).unsqueeze(0)
    reference = torch.zeros((1, length, 1), dtype=torch.float32, device=device)
    cos, sin = _rotary_embedding(model)(reference, positions)
    if cos.ndim != 3 or sin.shape != cos.shape or cos.shape[:2] != (1, length):
        raise ValueError("rotary embedding returned unexpected angle geometry")
    if cos.shape[-1] != rotary_dim:
        raise ValueError(
            f"rotary embedding width {cos.shape[-1]} does not match {rotary_dim}"
        )
    return cos.float().unsqueeze(1), sin.float().unsqueeze(1)


def cache_to_content(cache: Any, model: Any) -> Tensor:
    """Remove RoPE and pack a cache as ``[layers, tokens, 2 * H * D]``."""

    spec = geometry(model)
    pairs = cache_pairs(cache)
    if len(pairs) != spec.layers:
        raise ValueError("cache layer count does not match model geometry")
    first_key = pairs[0][0]
    batch, heads, length, head_dim = map(int, first_key.shape)
    if batch != 1:
        raise ValueError("mesh content conversion requires cache batch size one")
    if (heads, head_dim) != (spec.kv_heads, spec.head_dim):
        raise ValueError("cache head geometry does not match model")
    cos, sin = _angles(model, length, spec.rotary_dim, first_key.device)

    packed: list[Tensor] = []
    for index, (key, value) in enumerate(pairs):
        if key.shape != first_key.shape or value.shape != first_key.shape:
            raise ValueError(f"cache layer {index} has nonuniform geometry")
        rotating = key[..., : spec.rotary_dim].float()
        denominator = (cos.square() + sin.square()).clamp_min(1e-12)
        unrotated = (rotating * cos - _rotate_half(rotating) * sin) / denominator
        # Do not numerically transform StableLM's pass-through dimensions.
        content_key = torch.cat((unrotated, key[..., spec.rotary_dim :].float()), dim=-1)
        packed.append(
            torch.cat(
                (
                    content_key[0].transpose(0, 1).reshape(length, -1),
                    value[0].float().transpose(0, 1).reshape(length, -1),
                ),
                dim=-1,
            )
        )
    return torch.stack(packed)


def content_layers_to_cache(content: Sequence[Tensor], model: Any) -> Any:
    """Apply target RoPE to independent content layers without stacking them."""

    spec = geometry(model)
    layers = tuple(content)
    if not layers or any(not isinstance(layer, Tensor) or layer.ndim != 2 for layer in layers):
        raise ValueError("content layers must have shape [tokens, 2 * H * D]")
    length, width = map(int, layers[0].shape)
    expected_width = 2 * spec.kv_heads * spec.head_dim
    if len(layers) != spec.layers or length <= 0 or width != expected_width:
        raise ValueError(
            "content geometry does not match model: "
            f"observed={(len(layers), length, width)} expected="
            f"{(spec.layers, 'tokens>0', expected_width)}"
        )
    first = layers[0]
    for index, layer in enumerate(layers):
        if (
            layer.shape != first.shape
            or layer.device != first.device
            or layer.dtype != first.dtype
        ):
            raise ValueError(
                f"content layer {index} has nonuniform geometry, device, or dtype"
            )
        if not layer.is_floating_point():
            raise ValueError("content layers must use a floating dtype")
    cos, sin = _angles(model, length, spec.rotary_dim, first.device)
    target_dtype = _model_dtype(model)
    dynamic_cache = importlib.import_module("transformers").DynamicCache
    result = dynamic_cache()
    for layer_index, layer in enumerate(layers):
        key_flat, value_flat = layer.chunk(2, dim=-1)
        key = key_flat.reshape(length, spec.kv_heads, spec.head_dim).transpose(0, 1).unsqueeze(0)
        value = value_flat.reshape(length, spec.kv_heads, spec.head_dim).transpose(0, 1).unsqueeze(0)
        rotating = key[..., : spec.rotary_dim].float()
        rotated = rotating * cos + _rotate_half(rotating) * sin
        # Concatenation keeps gradients connected and leaves pass-through values exact.
        key = torch.cat((rotated, key[..., spec.rotary_dim :].float()), dim=-1)
        result.update(key.to(target_dtype), value.to(target_dtype), layer_index)
    return result


def content_to_cache(content: Tensor, model: Any) -> Any:
    """Apply target RoPE and unpack stacked mesh content into a differentiable cache."""

    if not isinstance(content, Tensor) or content.ndim != 3:
        raise ValueError("content must have shape [layers, tokens, 2 * H * D]")
    return content_layers_to_cache(content.unbind(0), model)


__all__ = [
    "ArchitectureGeometry",
    "cache_pairs",
    "cache_to_content",
    "content_layers_to_cache",
    "content_to_cache",
    "geometry",
]
