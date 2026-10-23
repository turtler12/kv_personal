"""Device/RoPE bridging helpers for cross-device prefill→decode.

Clean inlined copies of the only three helpers the boundary engine needs from the
research `residual_rollout` module (no residual-campaign code is imported). For the
common same-GPU case these are trivial fast paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mapper import CacheLayer, normalise_cache_layers


def cache_to_device(cache: Any, device: Any) -> tuple[CacheLayer, ...]:
    """Move a complete KV cache to ``device``."""

    return tuple(
        CacheLayer(keys=layer.keys.to(device), values=layer.values.to(device))
        for layer in normalise_cache_layers(cache)
    )


def _config_value(config: Any, name: str) -> Any:
    return getattr(config, name, None) if config is not None else None


def _rope_config_signature(model: Any) -> tuple[tuple[str, Any], ...]:
    """Conservative signature for reusing one model's rotary geometry for another.

    Values are taken from config rather than model size identity. Unknown or newly-added
    rotary fields make the models incompatible instead of silently guessing.
    """

    config = getattr(model, "config", None)
    head_dim = _config_value(config, "head_dim")
    if head_dim is None:
        hidden = _config_value(config, "hidden_size")
        heads = _config_value(config, "num_attention_heads")
        head_dim = hidden // heads if hidden is not None and heads else None
    fields = (
        "rope_theta",
        "rope_scaling",
        "rope_parameters",
        "max_position_embeddings",
        "original_max_position_embeddings",
        "partial_rotary_factor",
        "rotary_pct",
        "rotary_dim",
    )
    values = [(name, _config_value(config, name)) for name in fields]
    values.append(("effective_head_dim", head_dim))
    return tuple(values)


def _sibling_rope_compatible(source_model: Any, target_model: Any) -> bool:
    source_config = getattr(source_model, "config", None)
    target_config = getattr(target_model, "config", None)
    fields = (
        "rope_theta",
        "rope_scaling",
        "max_position_embeddings",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    )
    return all(
        _config_value(source_config, name) == _config_value(target_config, name) for name in fields
    )


def _rope_geometry_compatible(source_model: Any, target_model: Any) -> bool:
    """Whether source rotary can safely stand in for target rotary."""

    source = _rope_config_signature(source_model)
    target = _rope_config_signature(target_model)
    source_values = dict(source)
    target_values = dict(target)
    # Do not infer compatibility for arbitrary configs that expose no usable geometry.
    if source_values["rope_theta"] is None or source_values["effective_head_dim"] is None:
        return False
    if target_values["rope_theta"] is None or target_values["effective_head_dim"] is None:
        return False
    return source == target


@dataclass(frozen=True, slots=True)
class DeviceBridgedRopeAdapter:
    """Run a RoPE adapter on its own model device, returning results to the cache device."""

    rope: Any
    rope_device: str

    def strip_keys(self, keys: Any, positions: Any, layer_index: int | None = None) -> Any:
        return self._call("strip_keys", keys, positions, layer_index)

    def apply_keys(self, keys: Any, positions: Any, layer_index: int | None = None) -> Any:
        return self._call("apply_keys", keys, positions, layer_index)

    def _call(self, method: str, keys: Any, positions: Any, layer_index: int | None) -> Any:
        cache_device = keys.device
        rope_keys = keys.to(self.rope_device)
        rope_positions = positions.to(self.rope_device)
        transformed = getattr(self.rope, method)(rope_keys, rope_positions, layer_index=layer_index)
        return transformed.to(cache_device)


def source_cache_rope_for_device(
    *,
    source_model: Any,
    target_model: Any,
    source_rope: Any,
    target_rope: Any,
    source_device: str,
    target_device: str,
) -> Any:
    """Pick the RoPE adapter to strip source keys with, given where models live.

    Same device → use the source rope directly (fast path). Different devices →
    if the models are exact RoPE-compatible siblings the target rope is a valid
    stand-in on the target device; otherwise bridge the source rope across devices.
    """

    if source_device == target_device:
        return source_rope
    if _sibling_rope_compatible(source_model, target_model):
        return target_rope
    return DeviceBridgedRopeAdapter(source_rope, source_device)


def target_cache_rope_for_device(
    *, source_model: Any, target_model: Any, source_rope: Any, target_rope: Any,
    source_device: str, target_device: str,
) -> Any:
    """Apply target rotary geometry where mapping runs, without moving the target module.

    Compatible siblings may use the source adapter because its actual rotary-relevant
    configuration is identical. Otherwise the target adapter executes on its own device
    and only the one in-flight target layer crosses devices.
    """

    if source_device == target_device:
        return target_rope
    if _rope_geometry_compatible(source_model, target_model):
        return source_rope
    return DeviceBridgedRopeAdapter(target_rope, target_device)
