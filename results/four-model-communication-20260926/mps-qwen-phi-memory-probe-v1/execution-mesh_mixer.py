"""Strictly causal residual mixer prototype for position-aware cache adapters."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .mesh_adapter import PositionAwareAdapter
    from .mesh_rendering import AlignmentPlan
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_adapter import PositionAwareAdapter
    from mesh_rendering import AlignmentPlan


MIXER_CONFIG = {
    "schema_version": "mesh-causal-mixer/v1",
    "blocks": 2,
    "kernel_size": 5,
    "dilations": [1, 4],
    "bottleneck_width": 64,
    "normalization": "rmsnorm",
    "activation": "swiglu",
    "causal": True,
    "residual": True,
    "receptive_field": 21,
    "migration": "v2-to-v3-zero-mixer",
}


class _LayerRMSNorm(nn.Module):
    def __init__(self, layers: int, rank: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(layers, rank))
        self.epsilon = epsilon

    def forward(self, value: Tensor) -> Tensor:
        normalized = value * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + self.epsilon)
        return normalized.to(dtype=value.dtype) * self.weight[:, None, :]


class _CausalMixerBlock(nn.Module):
    def __init__(
        self,
        layers: int,
        rank: int,
        *,
        kernel_size: int,
        dilation: int,
        bottleneck: int,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.rank = rank
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.norm = _LayerRMSNorm(layers, rank)
        self.depthwise_weight = nn.Parameter(
            torch.randn(layers, rank, kernel_size) / math.sqrt(kernel_size)
        )
        self.depthwise_bias = nn.Parameter(torch.zeros(layers, rank))
        self.input_projection = nn.Parameter(
            torch.randn(layers, rank, 2 * bottleneck) / math.sqrt(rank)
        )
        self.input_bias = nn.Parameter(torch.zeros(layers, 1, 2 * bottleneck))
        # This is the v2 -> v3 identity gate. Earlier mixer parameters may be
        # random because their complete residual branch initially projects to zero.
        self.output_projection = nn.Parameter(torch.zeros(layers, bottleneck, rank))
        self.output_bias = nn.Parameter(torch.zeros(layers, 1, rank))

    def forward(self, value: Tensor) -> Tensor:
        normalized = self.norm(value)
        tokens = int(value.shape[1])
        channels = normalized.permute(0, 2, 1).reshape(1, self.layers * self.rank, tokens)
        left_padding = self.dilation * (self.kernel_size - 1)
        mixed = F.conv1d(
            F.pad(channels, (left_padding, 0)),
            self.depthwise_weight.reshape(self.layers * self.rank, 1, self.kernel_size),
            self.depthwise_bias.reshape(-1),
            dilation=self.dilation,
            groups=self.layers * self.rank,
        )
        mixed = mixed.reshape(self.layers, self.rank, tokens).permute(0, 2, 1)
        projected = torch.einsum("ltr,lrb->ltb", mixed, self.input_projection)
        projected = projected + self.input_bias
        gate, content = projected.chunk(2, dim=-1)
        hidden = F.silu(gate) * content
        residual = torch.einsum("ltb,lbr->ltr", hidden, self.output_projection)
        return value + residual + self.output_bias


class CausalMixerAdapter(PositionAwareAdapter):
    """Position-aware v2 plus two zero-initialized causal residual blocks."""

    def __init__(
        self,
        source_layers: int,
        source_width: int,
        target_layers: int,
        target_width: int,
        rank: int = 256,
        residual_rank: int = 64,
    ) -> None:
        super().__init__(
            source_layers,
            source_width,
            target_layers,
            target_width,
            rank,
            residual_rank,
        )
        self.mixer_config = {
            **MIXER_CONFIG,
            "dilations": list(MIXER_CONFIG["dilations"]),
        }
        self.mixer_blocks = nn.ModuleList(
            _CausalMixerBlock(
                target_layers,
                rank,
                kernel_size=int(MIXER_CONFIG["kernel_size"]),
                dilation=dilation,
                bottleneck=int(MIXER_CONFIG["bottleneck_width"]),
            )
            for dilation in MIXER_CONFIG["dilations"]
        )

    def mix(self, latent: Tensor) -> Tensor:
        for block in self.mixer_blocks:
            latent = block(latent)
        return latent

    def forward(self, source: Tensor, plan: AlignmentPlan | None = None) -> Tensor:
        if plan is None:
            raise ValueError("causal mixer adapter requires an alignment plan")
        aligned = self.align_latent(self.encode(source), plan)
        return self.decode(self.mix(aligned))

    def mixer_parameters(self) -> Iterable[nn.Parameter]:
        return self.mixer_blocks.parameters()


def mixer_parameters(adapter: CausalMixerAdapter) -> Iterable[nn.Parameter]:
    """Return only v3 mixer parameters for staged base-weight freezing."""

    if not isinstance(adapter, CausalMixerAdapter):
        raise TypeError("mixer_parameters requires a CausalMixerAdapter")
    return adapter.mixer_parameters()


def upgrade_mixer(adapter: PositionAwareAdapter) -> CausalMixerAdapter:
    """Copy position-aware v2 into exactly equivalent zero-residual mixer v3."""

    if isinstance(adapter, CausalMixerAdapter):
        raise TypeError("adapter is already a causal mixer")
    upgraded = CausalMixerAdapter(**adapter.dimensions).to(
        device=adapter.encoder.device, dtype=adapter.encoder.dtype
    )
    incompatible = upgraded.load_state_dict(adapter.state_dict(), strict=False)
    if incompatible.unexpected_keys or any(
        not name.startswith("mixer_blocks.") for name in incompatible.missing_keys
    ):
        raise RuntimeError("position-aware v2 state is incompatible with mixer v3")
    return upgraded


__all__ = [
    "CausalMixerAdapter",
    "MIXER_CONFIG",
    "mixer_parameters",
    "upgrade_mixer",
]
