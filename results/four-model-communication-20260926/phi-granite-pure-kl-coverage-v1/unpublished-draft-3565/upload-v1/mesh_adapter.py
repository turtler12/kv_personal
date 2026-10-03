"""Factorized, direction-specific cache communication adapters.

These are research candidates. A checkpoint is not a quality certificate.
Source and receiver model parameters are never included in this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .mesh_rendering import (
        POSITION_FEATURE_SCHEMA,
        POSITION_FEATURE_WIDTH,
        AlignmentPlan,
    )
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH, AlignmentPlan


class DirectedAdapter(nn.Module):
    """Normalized source cache -> learned latent -> receiver content cache."""

    selected: Tensor
    x_mean: Tensor
    x_scale: Tensor
    y_mean: Tensor
    y_scale: Tensor

    def __init__(
        self,
        source_layers: int,
        source_width: int,
        target_layers: int,
        target_width: int,
        rank: int = 256,
        residual_rank: int = 64,
    ) -> None:
        super().__init__()
        if min(source_layers, source_width, target_layers, target_width, rank, residual_rank) <= 0:
            raise ValueError("adapter dimensions must be positive")
        self.dimensions = {
            "source_layers": source_layers,
            "source_width": source_width,
            "target_layers": target_layers,
            "target_width": target_width,
            "rank": rank,
            "residual_rank": residual_rank,
        }
        selected = [round(i * (source_layers - 1) / max(1, target_layers - 1))
                    for i in range(target_layers)]
        self.register_buffer("selected", torch.tensor(selected, dtype=torch.long))
        width = source_width * 2
        self.register_buffer("x_mean", torch.zeros(target_layers, 1, width))
        self.register_buffer("x_scale", torch.ones(target_layers, 1, width))
        self.register_buffer("y_mean", torch.zeros(target_layers, 1, target_width))
        self.register_buffer("y_scale", torch.ones(target_layers, 1, target_width))
        self.encoder = nn.Parameter(torch.randn(target_layers, width, rank) / width**0.5)
        self.decoder = nn.Parameter(torch.zeros(target_layers, rank, target_width))
        self.bias = nn.Parameter(torch.zeros(target_layers, 1, target_width))
        self.residual_down = nn.Parameter(torch.randn(target_layers, rank, residual_rank) / rank**0.5)
        self.residual_up = nn.Parameter(torch.zeros(target_layers, residual_rank, target_width))

    def features(self, source: Tensor) -> Tensor:
        if source.ndim != 3 or source.shape[0] != self.dimensions["source_layers"]:
            raise ValueError("source must have [source_layers,tokens,source_width] shape")
        if source.shape[-1] != self.dimensions["source_width"]:
            raise ValueError("source content width mismatch")
        return torch.cat((source[self.selected], source[:1].expand(len(self.selected), -1, -1)), -1)

    def encode(self, source: Tensor) -> Tensor:
        features = (self.features(source).float() - self.x_mean) / self.x_scale
        return torch.bmm(features, self.encoder)

    def decode(self, latent: Tensor) -> Tensor:
        if latent.ndim != 3 or latent.shape[0] != len(self.selected):
            raise ValueError("latent must have [target_layers,tokens,rank] shape")
        if latent.shape[-1] != self.dimensions["rank"]:
            raise ValueError("latent rank mismatch")
        output = torch.bmm(latent, self.decoder)
        output.add_(self.bias)
        residual = F.silu(torch.bmm(latent, self.residual_down))
        output.add_(torch.bmm(residual, self.residual_up))
        return output.mul_(self.y_scale).add_(self.y_mean)

    def decode_layers(self, latent: Tensor) -> tuple[Tensor, ...]:
        """Decode independent receiver layers without a full-layer output tensor."""

        if latent.ndim != 3 or latent.shape[0] != len(self.selected):
            raise ValueError("latent must have [target_layers,tokens,rank] shape")
        if latent.shape[-1] != self.dimensions["rank"]:
            raise ValueError("latent rank mismatch")
        decoded: list[Tensor] = []
        for index, layer in enumerate(latent.unbind(0)):
            output = layer @ self.decoder[index]
            output.add_(self.bias[index])
            residual = F.silu(layer @ self.residual_down[index])
            output.add_(residual @ self.residual_up[index])
            decoded.append(
                output.mul_(self.y_scale[index]).add_(self.y_mean[index])
            )
        return tuple(decoded)

    def forward(self, source: Tensor) -> Tensor:
        return self.decode(self.encode(source))

    @torch.no_grad()
    def initialize(
        self,
        captures: Sequence[dict[str, Tensor]],
        *,
        ridge: float = 0.01,
        maximum_tokens: int = 16384,
    ) -> list[dict[str, Any]]:
        """Fit the small latent-space ridge problem without a dense input map.

        Captures are training-only aligned source/target content tensors. Fixed
        evenly-spaced subsampling bounds temporary memory per receiver layer.
        """
        if not captures or ridge <= 0 or maximum_tokens < 2:
            raise ValueError("initialization requires captures, positive ridge and >=2 tokens")
        device = self.encoder.device
        reports = []
        for target_layer, source_layer in enumerate(self.selected.tolist()):
            xs, ys = [], []
            per_document = max(1, maximum_tokens // len(captures))
            for capture in captures:
                source, target = capture["source"], capture["target"]
                if source.shape[1] != target.shape[1]:
                    raise ValueError("training capture must already use target token positions")
                indices = torch.linspace(0, source.shape[1] - 1,
                                         min(per_document, source.shape[1])).long()
                xs.append(torch.cat((source[source_layer, indices], source[0, indices]), -1))
                ys.append(target[target_layer, indices])
            x, y = torch.cat(xs).to(device).float(), torch.cat(ys).to(device).float()
            if x.shape[0] < 2:
                raise ValueError("at least two initialization rows required")
            xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            xscale = x.std(0, keepdim=True).clamp_min(0.01)
            yscale = y.std(0, keepdim=True).clamp_min(0.01)
            x, y = (x - xm) / xscale, (y - ym) / yscale
            latent = x @ self.encoder[target_layer]
            gram = latent.T @ latent
            gram.diagonal().add_(ridge * x.shape[0])
            rhs = latent.T @ y
            solve_device = torch.device("cpu") if device.type == "mps" else device
            coefficient = torch.linalg.solve(gram.to(solve_device).double(),
                                             rhs.to(solve_device).double()).float().to(device)
            if not torch.isfinite(coefficient).all():
                raise FloatingPointError("nonfinite latent ridge initialization")
            self.decoder[target_layer].copy_(coefficient)
            self.x_mean[target_layer].copy_(xm)
            self.x_scale[target_layer].copy_(xscale)
            self.y_mean[target_layer].copy_(ym)
            self.y_scale[target_layer].copy_(yscale)
            reports.append({"layer": target_layer, "rows": x.shape[0],
                            "normalized_mse": (latent @ coefficient - y).square().mean().item()})
        return reports


class PositionAwareAdapter(DirectedAdapter):
    """Directed adapter with sparse geometry-conditioned latent alignment."""

    position_feature_schema = POSITION_FEATURE_SCHEMA
    position_feature_width = POSITION_FEATURE_WIDTH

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
        film_shape = (target_layers, POSITION_FEATURE_WIDTH, rank)
        bias_shape = (target_layers, 1, rank)
        self.film_scale_weight = nn.Parameter(torch.zeros(film_shape))
        self.film_scale_bias = nn.Parameter(torch.zeros(bias_shape))
        self.film_shift_weight = nn.Parameter(torch.zeros(film_shape))
        self.film_shift_bias = nn.Parameter(torch.zeros(bias_shape))

    def align_latent(self, latent: Tensor, plan: AlignmentPlan) -> Tensor:
        """Apply sparse row-stochastic alignment with per-edge FiLM geometry."""

        if latent.ndim != 3 or latent.shape[0] != self.dimensions["target_layers"]:
            raise ValueError("latent must have [target_layers,source_tokens,rank] shape")
        if latent.shape[1] != plan.source_tokens or latent.shape[2] != self.dimensions["rank"]:
            raise ValueError("alignment plan/source latent dimensions differ")
        if plan.edge_geometry.shape[-1] != POSITION_FEATURE_WIDTH:
            raise ValueError("alignment geometry width differs from the frozen schema")
        plan = plan.to(latent.device)
        if (
            plan.target_index.numel() == 0
            or int(plan.target_index.min()) < 0
            or int(plan.target_index.max()) >= plan.target_tokens
            or int(plan.source_index.min()) < 0
            or int(plan.source_index.max()) >= plan.source_tokens
        ):
            raise ValueError("alignment plan contains invalid sparse indices")
        if not torch.isfinite(plan.weight).all() or not torch.isfinite(plan.edge_geometry).all():
            raise ValueError("alignment plan contains non-finite values")
        row_mass = torch.zeros(plan.target_tokens, device=latent.device, dtype=torch.float32)
        row_mass.scatter_add_(0, plan.target_index, plan.weight)
        if not torch.allclose(row_mass, torch.ones_like(row_mass), rtol=1e-5, atol=1e-6):
            raise ValueError("alignment weights must be row-stochastic")

        geometry = plan.edge_geometry.to(dtype=latent.dtype)
        scale = torch.einsum("eg,lgr->ler", geometry, self.film_scale_weight)
        scale = scale + self.film_scale_bias
        shift = torch.einsum("eg,lgr->ler", geometry, self.film_shift_weight)
        shift = shift + self.film_shift_bias
        messages = latent[:, plan.source_index, :]
        messages = messages * (1.0 + 0.1 * torch.tanh(scale)) + shift
        messages = messages * plan.weight.to(dtype=latent.dtype)[None, :, None]
        aligned = latent.new_zeros(
            (self.dimensions["target_layers"], plan.target_tokens, self.dimensions["rank"])
        )
        indices = plan.target_index[None, :, None].expand_as(messages)
        aligned.scatter_add_(1, indices, messages)
        return aligned

    def forward(self, source: Tensor, plan: AlignmentPlan | None = None) -> Tensor:
        if plan is None:
            raise ValueError("position-aware adapter requires an alignment plan")
        return self.decode(self.align_latent(self.encode(source), plan))


def upgrade_position_aware(adapter: DirectedAdapter) -> PositionAwareAdapter:
    """Copy a learned v1 adapter into zero-geometry position-aware v2."""

    if isinstance(adapter, PositionAwareAdapter):
        raise TypeError("adapter is already position-aware")
    upgraded = PositionAwareAdapter(**adapter.dimensions).to(
        device=adapter.encoder.device, dtype=adapter.encoder.dtype
    )
    incompatible = upgraded.load_state_dict(adapter.state_dict(), strict=False)
    expected = {
        "film_scale_weight",
        "film_scale_bias",
        "film_shift_weight",
        "film_shift_bias",
    }
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise RuntimeError("v1 adapter state is incompatible with position-aware v2")
    return upgraded


def upgrade_adapter(adapter: DirectedAdapter) -> PositionAwareAdapter:
    """Public checkpoint-upgrade API used by campaign and transport integration."""

    return upgrade_position_aware(adapter)


def map_content(adapter: DirectedAdapter, source: Tensor, plan: AlignmentPlan) -> Tensor:
    """Map raw source positions through either the v1 or position-aware v2 path."""

    if isinstance(adapter, PositionAwareAdapter):
        return adapter(source, plan)
    dense = plan.to(source.device).to_dense().to(dtype=source.dtype)
    aligned = torch.einsum("ts,lsw->ltw", dense, source)
    return adapter(aligned)


def map_content_layers(
    adapter: DirectedAdapter, source: Tensor, plan: AlignmentPlan
) -> tuple[Tensor, ...]:
    """Map content into independent decoded layers for receiver backpropagation."""

    if type(adapter) is PositionAwareAdapter:
        latent = adapter.align_latent(adapter.encode(source), plan)
    elif type(adapter) is DirectedAdapter:
        dense = plan.to(source.device).to_dense().to(dtype=source.dtype)
        aligned = torch.einsum("ts,lsw->ltw", dense, source)
        latent = adapter.encode(aligned)
    else:
        raise TypeError("layerwise mapping supports linear and position adapters")
    return adapter.decode_layers(latent)


def parameter_count(adapter: nn.Module) -> int:
    return sum(parameter.numel() for parameter in adapter.parameters())
