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


def _sibling_rope_compatible(source_model: Any, target_model: Any) -> bool:
    source_config = getattr(source_model, "config", None)
    target_config = getattr(target_model, "config", None)
    fields = (
        "model_type",  # the RoPE convention follows the family (kvt/arch.py: half-split vs ERNIE interleaved)
        "rope_theta",
        "rope_scaling",
        "partial_rotary_factor",  # GLM: rotary on part of each head (absent elsewhere: None == None)
        "max_position_embeddings",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    )
    return all(
        _config_value(source_config, name) == _config_value(target_config, name) for name in fields
    )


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
