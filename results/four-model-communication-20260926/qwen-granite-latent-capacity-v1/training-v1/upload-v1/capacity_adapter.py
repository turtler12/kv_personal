"""Function-preserving independent rank-64 capacity adapter."""

from __future__ import annotations

from typing import Any, cast, TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from research.router.research.real_kv_transfer.mesh_adapter import (
        PositionAwareAdapter,
        map_content,
        map_content_layers,
    )
    from research.router.research.real_kv_transfer.mesh_rendering import (
        AlignmentPlan,
        POSITION_FEATURE_WIDTH,
    )
else:
    try:
        from mesh_adapter import PositionAwareAdapter, map_content, map_content_layers
        from mesh_rendering import AlignmentPlan, POSITION_FEATURE_WIDTH
    except ImportError:  # pragma: no cover - repository-local fallback
        from research.router.research.real_kv_transfer.mesh_adapter import (
            PositionAwareAdapter,
            map_content,
            map_content_layers,
        )
        from research.router.research.real_kv_transfer.mesh_rendering import (
            AlignmentPlan,
            POSITION_FEATURE_WIDTH,
        )

CAPACITY_RANK = 64
CAPACITY_SEED = 2026100309


class _ExactZeroResidual(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, base: Tensor, branch: Tensor, decoder: Tensor
    ) -> Tensor:
        del ctx
        if torch.count_nonzero(decoder.detach()).item() == 0:
            return base.clone(memory_format=torch.preserve_format)
        return base + branch

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> tuple[Tensor, Tensor, None]:  # type: ignore[override]
        del ctx
        return gradient, gradient, None


def exact_zero_residual(base: Tensor, branch: Tensor, decoder: Tensor) -> Tensor:
    if base.shape != branch.shape:
        raise ValueError("base and capacity residual shapes differ")
    if not torch.isfinite(base).all() or not torch.isfinite(branch).all():
        raise FloatingPointError("base and capacity residuals must be finite")
    return cast(Tensor, _ExactZeroResidual.apply(base, branch, decoder))


class CapacityPositionAwareAdapter(PositionAwareAdapter):
    """Position-aware adapter with an independently encoded rank-64 branch."""

    capacity_encoder: nn.Parameter
    capacity_decoder: nn.Parameter

    def __init__(
        self,
        source_layers: int,
        source_width: int,
        target_layers: int,
        target_width: int,
        rank: int = 256,
        residual_rank: int = 64,
    ) -> None:
        cpu_rng = torch.random.get_rng_state()
        try:
            super().__init__(
                source_layers,
                source_width,
                target_layers,
                target_width,
                rank,
                residual_rank,
            )
        finally:
            torch.random.set_rng_state(cpu_rng)
        width = source_width * 2
        generator = torch.Generator(device="cpu")
        generator.manual_seed(CAPACITY_SEED)
        capacity_encoder = torch.randn(
            (target_layers, width, CAPACITY_RANK),
            dtype=torch.float32,
            device="cpu",
            generator=generator,
        ) * (1.0 / width**0.5)
        self.capacity_encoder = nn.Parameter(capacity_encoder)
        self.capacity_decoder = nn.Parameter(
            torch.zeros(
                (target_layers, CAPACITY_RANK, target_width),
                dtype=torch.float32,
                device="cpu",
            )
        )

    def normalized_features(self, source: Tensor) -> Tensor:
        return (self.features(source).float() - self.x_mean) / self.x_scale

    def encode_paths(self, source: Tensor) -> tuple[Tensor, Tensor]:
        features = self.normalized_features(source)
        if not torch.isfinite(features).all():
            raise FloatingPointError("normalized source features must be finite")
        return (
            torch.bmm(features, self.encoder),
            torch.bmm(features, self.capacity_encoder),
        )

    def align_capacity(self, latent: Tensor, plan: AlignmentPlan) -> Tensor:
        if (
            latent.ndim != 3
            or latent.shape[0] != self.dimensions["target_layers"]
            or latent.shape[2] != CAPACITY_RANK
        ):
            raise ValueError(
                "capacity latent must have [target_layers,source_tokens,64] shape"
            )
        if latent.shape[1] != plan.source_tokens:
            raise ValueError("alignment plan/source capacity latent dimensions differ")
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
        if (
            not torch.isfinite(plan.weight).all()
            or not torch.isfinite(plan.edge_geometry).all()
        ):
            raise ValueError("alignment plan contains non-finite values")
        row_mass = torch.zeros(
            plan.target_tokens, device=latent.device, dtype=torch.float32
        )
        row_mass.scatter_add_(0, plan.target_index, plan.weight)
        if not torch.allclose(
            row_mass, torch.ones_like(row_mass), rtol=1e-5, atol=1e-6
        ):
            raise ValueError("alignment weights must be row-stochastic")
        messages = latent[:, plan.source_index, :]
        messages = messages * plan.weight.to(dtype=latent.dtype)[None, :, None]
        aligned = latent.new_zeros(
            (self.dimensions["target_layers"], plan.target_tokens, CAPACITY_RANK)
        )
        indices = plan.target_index[None, :, None].expand_as(messages)
        aligned.scatter_add_(1, indices, messages)
        return aligned

    def _decode_normalized(self, latent: Tensor) -> Tensor:
        output = torch.bmm(latent, self.decoder)
        output.add_(self.bias)
        residual = F.silu(torch.bmm(latent, self.residual_down))
        output.add_(torch.bmm(residual, self.residual_up))
        return output

    def forward(self, source: Tensor, plan: AlignmentPlan | None = None) -> Tensor:
        if plan is None:
            raise ValueError("capacity adapter requires an alignment plan")
        latent, capacity_source = self.encode_paths(source)
        normalized_base = self._decode_normalized(self.align_latent(latent, plan))
        capacity_aligned = self.align_capacity(capacity_source, plan)
        capacity_output = torch.bmm(capacity_aligned, self.capacity_decoder)
        normalized = exact_zero_residual(
            normalized_base, capacity_output, self.capacity_decoder
        )
        return normalized.mul_(self.y_scale).add_(self.y_mean)

    def forward_layers(self, source: Tensor, plan: AlignmentPlan) -> tuple[Tensor, ...]:
        latent, capacity_source = self.encode_paths(source)
        aligned = self.align_latent(latent, plan)
        capacity_aligned = self.align_capacity(capacity_source, plan)
        decoded: list[Tensor] = []
        for index, layer in enumerate(aligned.unbind(0)):
            normalized_base = layer @ self.decoder[index]
            normalized_base.add_(self.bias[index])
            residual = F.silu(layer @ self.residual_down[index])
            normalized_base.add_(residual @ self.residual_up[index])
            capacity_output = capacity_aligned[index] @ self.capacity_decoder[index]
            normalized = exact_zero_residual(
                normalized_base, capacity_output, self.capacity_decoder[index]
            )
            decoded.append(
                normalized.mul_(self.y_scale[index]).add_(self.y_mean[index])
            )
        return tuple(decoded)


def upgrade_capacity_adapter(
    adapter: PositionAwareAdapter,
) -> CapacityPositionAwareAdapter:
    if type(adapter) is not PositionAwareAdapter:
        raise TypeError("capacity upgrade requires the exact accepted position adapter")
    if adapter.encoder.dtype != torch.float32:
        raise TypeError("accepted position adapter must use float32 parameters")
    upgraded = CapacityPositionAwareAdapter(**adapter.dimensions).to(
        device=adapter.encoder.device, dtype=adapter.encoder.dtype
    )
    incompatible = upgraded.load_state_dict(adapter.state_dict(), strict=False)
    if set(incompatible.missing_keys) != {"capacity_encoder", "capacity_decoder"}:
        raise RuntimeError("capacity upgrade did not add exactly two trainable tensors")
    if incompatible.unexpected_keys:
        raise RuntimeError("accepted position adapter state changed")
    upgraded.train(adapter.training)
    return upgraded


def map_capacity_content(
    adapter: PositionAwareAdapter,
    source: Tensor,
    plan: AlignmentPlan,
) -> Tensor:
    if type(adapter) is CapacityPositionAwareAdapter:
        return adapter(source, plan)
    if type(adapter) is PositionAwareAdapter:
        return map_content(adapter, source, plan)
    raise TypeError("content mapping requires an exact position or capacity adapter")


def map_capacity_content_layers(
    adapter: PositionAwareAdapter,
    source: Tensor,
    plan: AlignmentPlan,
) -> tuple[Tensor, ...]:
    if type(adapter) is CapacityPositionAwareAdapter:
        return adapter.forward_layers(source, plan)
    if type(adapter) is PositionAwareAdapter:
        return map_content_layers(adapter, source, plan)
    raise TypeError("layerwise mapping requires an exact position or capacity adapter")
