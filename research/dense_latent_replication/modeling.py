"""Core Dense Latent Communication adapter from arXiv:2606.13594v2.

The paper specifies the fixed layer/group routing, separate two-layer GELU
transforms for keys and values, expansion factor 16, and one shared K/V gate
per receiver layer and KV group.  It does not specify parameter initialization,
gate parameterization, or activation chunking.  This replication uses PyTorch
``nn.Linear`` initialization independently for every transform, represents the
bounded gate as ``sigmoid(logit)`` (logit initialized to zero by default), and
allows receiver layer/group chunks without changing the computation.

The adapter consumes and returns *content* caches: keys have no RoPE phase and
values are unchanged from the model cache.  Use :func:`remove_rope` before the
adapter and :func:`apply_rope` before receiver cache reinjection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import torch
import torch.nn.functional as F
from torch import Tensor, nn


CachePair: TypeAlias = tuple[Tensor, Tensor]
LegacyCache: TypeAlias = tuple[CachePair, ...]


@dataclass(frozen=True)
class DenseLatentGeometry:
    """Sender/receiver KV geometry for one directed adapter."""

    source_layers: int
    target_layers: int
    source_kv_groups: int
    target_kv_groups: int
    source_head_dim: int
    target_head_dim: int
    expansion: int = 16

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value <= 0:
                raise ValueError(f"{name} must be positive; got {value}")
        if self.expansion != 16:
            raise ValueError("Dense Latent Communication specifies expansion=16")

    @property
    def hidden_dim(self) -> int:
        return self.expansion * self.source_head_dim


def _round_ratio_ties_to_even(numerator: int, denominator: int) -> int:
    """Round an integer ratio using Python's ties-to-even rule exactly."""
    quotient, remainder = divmod(numerator, denominator)
    doubled = 2 * remainder
    if doubled < denominator:
        return quotient
    if doubled > denominator:
        return quotient + 1
    return quotient if quotient % 2 == 0 else quotient + 1


def layer_map(source_layers: int, target_layers: int) -> tuple[int, ...]:
    """Return paper eq. 12: ``min(round(l*Ls/Lr), Ls-1)``.

    Rounding is implemented with integer arithmetic so exact half-way cases
    follow Python's ties-to-even semantics without floating-point ambiguity.
    """
    if source_layers <= 0 or target_layers <= 0:
        raise ValueError("source_layers and target_layers must be positive")
    return tuple(
        min(
            _round_ratio_ties_to_even(layer * source_layers, target_layers),
            source_layers - 1,
        )
        for layer in range(target_layers)
    )


def _rotate_half(values: Tensor) -> Tensor:
    if values.shape[-1] % 2:
        raise ValueError("full RoPE requires an even head dimension")
    first, second = values.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _canonical_angles(angles: Tensor, values: Tensor, name: str) -> Tensor:
    dim = values.shape[-1]
    seq_len = values.shape[-2]
    if angles.shape[-1] != dim:
        raise ValueError(f"{name} last dimension must equal head dimension {dim}")
    if angles.ndim == 2:
        if angles.shape[0] != seq_len:
            raise ValueError(f"{name} sequence dimension must be {seq_len}")
        angles = angles[None, None]
    elif angles.ndim == 3:
        if angles.shape[-2] != seq_len:
            raise ValueError(f"{name} sequence dimension must be {seq_len}")
        angles = angles[:, None]
    elif angles.ndim == 4:
        if angles.shape[-2] != seq_len:
            raise ValueError(f"{name} sequence dimension must be {seq_len}")
    else:
        raise ValueError(f"{name} must have shape [S,D], [B,S,D], or [B,1,S,D]")
    try:
        torch.broadcast_shapes(values.shape, angles.shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} is not broadcastable to the cache shape") from exc
    return angles.to(device=values.device, dtype=values.dtype)


def apply_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply full half-split Llama/Qwen RoPE using actual model cos/sin.

    ``values`` must be ``[B,H,S,D]``.  Model outputs ``[B,S,D]`` as well as
    ``[S,D]`` and already-expanded ``[B,1,S,D]`` angles are supported.
    """
    if values.ndim != 4 or not values.is_floating_point():
        raise ValueError("values must be a floating tensor shaped [B,H,S,D]")
    if cos.shape != sin.shape:
        raise ValueError("cos and sin must have the same shape")
    cos = _canonical_angles(cos, values, "cos")
    sin = _canonical_angles(sin, values, "sin")
    return values * cos + _rotate_half(values) * sin


def remove_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Exactly invert full half-split RoPE, including scaled cos/sin.

    Division by ``cos**2 + sin**2`` is required for scaled rotary embeddings;
    simply negating sine is only an inverse when the angle norm is one.
    """
    if values.ndim != 4 or not values.is_floating_point():
        raise ValueError("values must be a floating tensor shaped [B,H,S,D]")
    if cos.shape != sin.shape:
        raise ValueError("cos and sin must have the same shape")
    cos = _canonical_angles(cos, values, "cos")
    sin = _canonical_angles(sin, values, "sin")
    denominator = cos.square() + sin.square()
    if bool(torch.any(denominator == 0)):
        raise ValueError("RoPE angles have a zero scaling denominator")
    return (values * cos - _rotate_half(values) * sin) / denominator


def cache_to_legacy(cache: Any) -> LegacyCache:
    """Normalize legacy or Transformers cache objects to K/V tuples."""
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        cache = tuple((layer.keys, layer.values) for layer in cache.layers)
    result = tuple((key, value) for key, value in cache)
    if not result:
        raise ValueError("cache must contain at least one layer")
    return result


def legacy_to_dynamic_cache(layers: Sequence[CachePair], config: Any | None = None) -> Any:
    """Create a Transformers ``DynamicCache`` without loading a model."""
    try:
        from transformers import DynamicCache  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - optional runtime dependency.
        raise RuntimeError("transformers is required for DynamicCache conversion") from exc
    legacy = tuple((key, value) for key, value in layers)
    if not legacy:
        raise ValueError("layers must contain at least one K/V pair")
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(  # pyright: ignore[reportArgumentType]
            legacy  # pyright: ignore[reportArgumentType]
        )
    cache = DynamicCache(config=config) if config is not None else DynamicCache()
    for layer_index, (key, value) in enumerate(legacy):
        cache.update(key, value, layer_index)
    return cache


class DenseLatentAdapter(nn.Module):
    """Paper-faithful directed content-cache adapter with batched MLPs.

    All master parameters are float32.  Under CUDA autocast the batched matrix
    multiplications use the selected lower precision while gradients accumulate
    into those float32 parameters.  Chunking only bounds intermediate
    activations; each target layer/group still owns independent K/V weights.
    """

    def __init__(
        self,
        geometry: DenseLatentGeometry,
        *,
        layer_chunk_size: int | None = None,
        group_chunk_size: int | None = None,
        gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.geometry = geometry
        self.layer_chunk_size = self._validate_chunk(
            layer_chunk_size, geometry.target_layers, "layer_chunk_size"
        )
        self.group_chunk_size = self._validate_chunk(
            group_chunk_size, geometry.target_kv_groups, "group_chunk_size"
        )
        shape1 = (
            geometry.target_layers,
            geometry.target_kv_groups,
            geometry.hidden_dim,
            geometry.source_head_dim,
        )
        shape2 = (
            geometry.target_layers,
            geometry.target_kv_groups,
            geometry.target_head_dim,
            geometry.hidden_dim,
        )
        bias1 = shape1[:2] + (geometry.hidden_dim,)
        bias2 = shape2[:2] + (geometry.target_head_dim,)
        self.key_w1 = nn.Parameter(torch.empty(shape1, dtype=torch.float32))
        self.key_b1 = nn.Parameter(torch.empty(bias1, dtype=torch.float32))
        self.key_w2 = nn.Parameter(torch.empty(shape2, dtype=torch.float32))
        self.key_b2 = nn.Parameter(torch.empty(bias2, dtype=torch.float32))
        self.value_w1 = nn.Parameter(torch.empty(shape1, dtype=torch.float32))
        self.value_b1 = nn.Parameter(torch.empty(bias1, dtype=torch.float32))
        self.value_w2 = nn.Parameter(torch.empty(shape2, dtype=torch.float32))
        self.value_b2 = nn.Parameter(torch.empty(bias2, dtype=torch.float32))
        self.gate_logits = nn.Parameter(
            torch.full(
                (geometry.target_layers, geometry.target_kv_groups),
                float(gate_init),
                dtype=torch.float32,
            )
        )
        self.reset_parameters()

    @staticmethod
    def _validate_chunk(value: int | None, maximum: int, name: str) -> int:
        if value is None:
            return maximum
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return min(value, maximum)

    @property
    def gates(self) -> Tensor:
        """Bounded shared K/V gates shaped ``[target_layers, target_groups]``."""
        return self.gate_logits.sigmoid()

    def reset_parameters(self) -> None:
        """Apply default ``nn.Linear`` initialization to every independent MLP."""
        with torch.no_grad():
            for w1, b1, w2, b2 in (
                (self.key_w1, self.key_b1, self.key_w2, self.key_b2),
                (self.value_w1, self.value_b1, self.value_w2, self.value_b2),
            ):
                for layer in range(self.geometry.target_layers):
                    for group in range(self.geometry.target_kv_groups):
                        nn.init.kaiming_uniform_(w1[layer, group], a=math.sqrt(5))
                        bound1 = 1 / math.sqrt(self.geometry.source_head_dim)
                        nn.init.uniform_(b1[layer, group], -bound1, bound1)
                        nn.init.kaiming_uniform_(w2[layer, group], a=math.sqrt(5))
                        bound2 = 1 / math.sqrt(self.geometry.hidden_dim)
                        nn.init.uniform_(b2[layer, group], -bound2, bound2)

    def _validate_cache(self, source_content_cache: Sequence[CachePair]) -> tuple[int, int]:
        geometry = self.geometry
        if len(source_content_cache) != geometry.source_layers:
            raise ValueError(
                f"expected {geometry.source_layers} source layers; got {len(source_content_cache)}"
            )
        batch = sequence = -1
        for layer, pair in enumerate(source_content_cache):
            if len(pair) != 2:
                raise ValueError(f"source layer {layer} must be a (key, value) pair")
            for name, tensor in zip(("key", "value"), pair):
                if tensor.ndim != 4:
                    raise ValueError(f"source {name} layer {layer} must be [B,G,S,D]")
                if tensor.shape[1] != geometry.source_kv_groups:
                    raise ValueError(f"source {name} layer {layer} has wrong group count")
                if tensor.shape[-1] != geometry.source_head_dim:
                    raise ValueError(f"source {name} layer {layer} has wrong head dimension")
                if batch < 0:
                    batch, sequence = tensor.shape[0], tensor.shape[2]
                if tensor.shape[0] != batch or tensor.shape[2] != sequence:
                    raise ValueError("all source cache tensors must share batch and sequence sizes")
                if not tensor.is_floating_point():
                    raise TypeError("source cache tensors must be floating point")
        return batch, sequence

    @staticmethod
    def _transform(
        inputs: Tensor,
        w1: Tensor,
        b1: Tensor,
        w2: Tensor,
        b2: Tensor,
    ) -> Tensor:
        """Transform ``[slots,B,S,Ds]`` with bmm across independent slots."""
        slots, batch, sequence, source_dim = inputs.shape
        flattened = inputs.reshape(slots, batch * sequence, source_dim)
        hidden = torch.bmm(flattened, w1.transpose(1, 2))
        hidden = F.gelu(hidden + b1[:, None, :])
        output = torch.bmm(hidden, w2.transpose(1, 2)) + b2[:, None, :]
        return output.reshape(slots, batch, sequence, w2.shape[1])

    def forward(self, source_content_cache: Sequence[CachePair]) -> LegacyCache:
        """Map source content pairs ``[B,Gs,S,Ds]`` to receiver content pairs."""
        batch, sequence = self._validate_cache(source_content_cache)
        geometry = self.geometry
        source_keys = torch.stack([pair[0] for pair in source_content_cache])
        source_values = torch.stack([pair[1] for pair in source_content_cache])
        # Content-space adapter outputs are FP32 by contract.  In production,
        # de-RoPE keys arrive as FP32 while native values may remain BF16; the
        # FP32 biases and shared gate can promote either MLP result to FP32.
        # A source-dtype destination would make chunk assignment fail for the
        # mixed BF16-value path before content_to_cache performs its final,
        # differentiable cast to the receiver dtype.
        output_keys = torch.empty(
            batch,
            geometry.target_layers,
            geometry.target_kv_groups,
            sequence,
            geometry.target_head_dim,
            device=source_keys.device,
            dtype=torch.float32,
        )
        output_values = torch.empty_like(output_keys)
        mapped_layers = layer_map(geometry.source_layers, geometry.target_layers)

        for layer_start in range(0, geometry.target_layers, self.layer_chunk_size):
            layer_stop = min(layer_start + self.layer_chunk_size, geometry.target_layers)
            for group_start in range(0, geometry.target_kv_groups, self.group_chunk_size):
                group_stop = min(group_start + self.group_chunk_size, geometry.target_kv_groups)
                layer_count = layer_stop - layer_start
                group_count = group_stop - group_start
                flat_layers = torch.arange(
                    layer_start, layer_stop, device=source_keys.device
                ).repeat_interleave(group_count)
                flat_groups = torch.arange(
                    group_start, group_stop, device=source_keys.device
                ).repeat(layer_count)
                source_layers = torch.tensor(
                    mapped_layers[layer_start:layer_stop], device=source_keys.device
                ).repeat_interleave(group_count)
                source_groups = flat_groups.remainder(geometry.source_kv_groups)
                key_inputs = source_keys[source_layers, :, source_groups]
                value_inputs = source_values[source_layers, :, source_groups]
                index = (flat_layers, flat_groups)
                key = self._transform(
                    key_inputs,
                    self.key_w1[index],
                    self.key_b1[index],
                    self.key_w2[index],
                    self.key_b2[index],
                )
                value = self._transform(
                    value_inputs,
                    self.value_w1[index],
                    self.value_b1[index],
                    self.value_w2[index],
                    self.value_b2[index],
                )
                gate = self.gates[index][:, None, None, None]
                key = key * gate
                value = value * gate
                output_keys[:, flat_layers, flat_groups] = key.transpose(0, 1)
                output_values[:, flat_layers, flat_groups] = value.transpose(0, 1)

        return tuple(
            (output_keys[:, layer], output_values[:, layer])
            for layer in range(geometry.target_layers)
        )
