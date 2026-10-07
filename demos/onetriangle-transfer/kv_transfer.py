"""Token-level KV-cache preparation for complete OneTriangle chat prompts.

This module contains no session storage.  Every returned cache belongs to one
request and is allowed to be mutated by the target model during generation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


CachePairs = tuple[tuple[torch.Tensor, torch.Tensor], ...]


def dynamic_cache_from_pairs(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> Any:
    """Build a Transformers DynamicCache through its public conversion API."""

    from transformers import DynamicCache

    legacy = tuple((key, value) for key, value in pairs)
    cache = DynamicCache()
    for layer_index, (key, value) in enumerate(legacy):
        cache.update(key, value, layer_index)
    if legacy and int(cache.get_seq_length()) != int(legacy[0][0].shape[-2]):
        raise ValueError("DynamicCache length does not match the injected KV prefix")
    return cache


def prefill_prefix(runtime: Any, token_ids: Sequence[int]) -> CachePairs:
    """Capture a contiguous prefix with explicit masks and zero-based positions."""

    if not token_ids:
        raise ValueError("source prefix must contain at least one token")
    device = input_device(runtime)
    length = len(token_ids)
    input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
    positions = torch.arange(length, dtype=torch.long, device=device)
    attention_mask = torch.ones((1, length), dtype=torch.long, device=device)
    with torch.inference_mode():
        outputs = runtime.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
            logits_to_keep=1,
        )
    result = cache_pairs(outputs.past_key_values)
    validate_cache(result, runtime, expected_length=length)
    return result


def map_prefix(
    mapper: Any,
    source_pairs: CachePairs,
    target_runtime: Any,
) -> CachePairs:
    """Translate and place one request-owned prefix on target layer devices."""

    mapped = tuple(mapper.packed.map(source_pairs))
    if not mapped:
        raise ValueError("mapper produced an empty cache")
    if hasattr(mapped[0], "keys") and hasattr(mapped[0], "values"):
        mapped = tuple((layer.keys, layer.values) for layer in mapped)
    if not isinstance(mapped[0], tuple) or len(mapped[0]) != 2:
        raise TypeError("mapper returned an unsupported cache representation")
    devices = _layer_devices(target_runtime)
    if len(mapped) != len(devices):
        raise ValueError("mapped cache layer count does not match target model")
    placed = tuple(
        (
            key.to(device=devices[index], dtype=target_runtime.dtype),
            value.to(device=devices[index], dtype=target_runtime.dtype),
        )
        for index, (key, value) in enumerate(mapped)
    )
    validate_cache(placed, target_runtime, expected_length=source_pairs[0][0].shape[-2])
    return placed


def validate_cache(pairs: CachePairs, runtime: Any, *, expected_length: int) -> None:
    config = runtime.model.config
    expected_layers = int(config.num_hidden_layers)
    expected_heads = int(config.num_key_value_heads)
    expected_dim = int(config.head_dim)
    if len(pairs) != expected_layers:
        raise ValueError("cache layer count does not match target model")
    layer_devices = _layer_devices(runtime)
    for index, (key, value) in enumerate(pairs):
        if key.ndim != 4 or key.shape != value.shape:
            raise ValueError("cache must contain matching rank-four K/V tensors")
        if key.shape[0] != 1:
            raise ValueError("chat cache transfer supports batch size one")
        if key.shape[1] != expected_heads or key.shape[-1] != expected_dim:
            raise ValueError("cache geometry does not match target model")
        if key.shape[-2] != expected_length:
            raise ValueError("cache sequence length does not match the prompt prefix")
        if key.dtype != runtime.dtype or value.dtype != runtime.dtype:
            raise ValueError("cache dtype does not match target runtime")
        if key.device != layer_devices[index] or value.device != layer_devices[index]:
            raise ValueError("cache device does not match target layer placement")


def cache_pairs(cache: Any) -> CachePairs:
    if hasattr(cache, "to_legacy_cache"):
        raw = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        raw = tuple((layer.keys, layer.values) for layer in cache.layers)
    elif hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        raw = tuple(zip(cache.key_cache, cache.value_cache, strict=True))
    elif isinstance(cache, (tuple, list)):
        raw = cache
    else:
        raise TypeError(f"unsupported cache type: {type(cache).__name__}")
    result = tuple((key.detach(), value.detach()) for key, value in raw)
    if not result:
        raise ValueError("model returned an empty KV cache")
    return result


def input_device(runtime: Any) -> torch.device:
    if getattr(runtime, "input_device", None) is not None:
        return runtime.input_device
    parameter = next(runtime.model.get_input_embeddings().parameters(), None)
    runtime.input_device = parameter.device if parameter is not None else runtime.device
    return runtime.input_device


def _layer_devices(runtime: Any) -> tuple[torch.device, ...]:
    if getattr(runtime, "layer_devices", ()):
        return runtime.layer_devices
    layers = getattr(getattr(runtime.model, "model", None), "layers", None)
    if layers is None:
        count = int(runtime.model.config.num_hidden_layers)
        runtime.layer_devices = tuple(runtime.device for _ in range(count))
    else:
        runtime.layer_devices = tuple(
            (
                parameter.device
                if (parameter := next(layer.parameters(), None)) is not None
                else runtime.device
            )
            for layer in layers
        )
    return runtime.layer_devices


__all__ = [
    "CachePairs",
    "cache_pairs",
    "dynamic_cache_from_pairs",
    "input_device",
    "map_prefix",
    "prefill_prefix",
    "validate_cache",
]
