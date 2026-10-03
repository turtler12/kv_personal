"""CPU-reviewable source-layer routing prototype.

This module does not load checkpoints or models.  It isolates the proposed
routing boundary immediately before the frozen adapter's normalization and
encoder.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class ProjectedSimplexRouter(nn.Module):
    """Per-target-layer convex routing over source layers.

    The trainable rows start at the frozen adapter's one-hot source selection.
    Forward evaluation uses a zero-compatible residual form, so initialization
    returns the selected source tensor exactly.  Call :meth:`project_` after
    every optimizer step to maintain the simplex constraint.
    """

    selected: Tensor
    initial_routes: Tensor
    route_weights: nn.Parameter

    def __init__(self, source_layers: int, selected: Tensor) -> None:
        super().__init__()
        if source_layers < 2:
            raise ValueError("source_layers must be at least two")
        if selected.ndim != 1 or selected.dtype != torch.long or selected.numel() == 0:
            raise ValueError("selected must be a nonempty one-dimensional torch.long tensor")
        if int(selected.min()) < 0 or int(selected.max()) >= source_layers:
            raise ValueError("selected contains an out-of-range source layer")
        one_hot = torch.nn.functional.one_hot(selected, source_layers).to(torch.float32)
        self.register_buffer("selected", selected.detach().clone())
        self.register_buffer("initial_routes", one_hot)
        self.route_weights = nn.Parameter(one_hot.clone())

    @property
    def source_layers(self) -> int:
        return int(self.route_weights.shape[1])

    @property
    def target_layers(self) -> int:
        return int(self.route_weights.shape[0])

    def _validate_source_shape(self, source: Tensor) -> None:
        if source.ndim != 3 or source.shape[0] != self.source_layers:
            raise ValueError("source must have [source_layers,tokens,width] shape")
        if not source.is_floating_point():
            raise ValueError("source must be floating point")
        if source.device != self.route_weights.device:
            raise ValueError("source and routing parameters must share a device")
        if self.route_weights.dtype != torch.float32:
            raise ValueError("routing parameters must remain float32")

    def _validate_simplex(self) -> None:
        weights = self.route_weights
        if not torch.isfinite(weights).all():
            raise ValueError("routing parameters must be finite")
        if bool((weights < -1e-7).any()):
            raise ValueError("routing parameters left the nonnegative simplex")
        if not torch.allclose(
            weights.sum(1), torch.ones(self.target_layers, device=weights.device), atol=1e-6, rtol=0
        ):
            raise ValueError("routing rows must sum to one; project after each optimizer step")

    def validate_boundary(self, source: Tensor) -> None:
        """Perform synchronized finite/invariant checks once at a load boundary."""

        self._validate_source_shape(source)
        if not torch.isfinite(source).all():
            raise ValueError("source must be finite")
        self._validate_simplex()

    def validate_state(self) -> None:
        """Validate finite FP32 simplex state at a checkpoint or step boundary."""

        self._validate_simplex()

    def routed_source(self, source: Tensor) -> Tensor:
        """Return [target_layers,tokens,width] routed source content."""

        # Captures and routing state are finite-checked at load/post-step
        # boundaries.  Avoid synchronizing the accelerator on every forward.
        self._validate_source_shape(source)
        selected = source[self.selected]
        delta = self.route_weights - self.initial_routes
        residual = torch.einsum("ls,stw->ltw", delta.to(source.dtype), source)
        return selected + residual

    def features(self, source: Tensor) -> Tensor:
        """Match ``DirectedAdapter.features`` with the routed donor first."""

        routed = self.routed_source(source)
        anchor = source[:1].expand(self.target_layers, -1, -1)
        return torch.cat((routed, anchor), dim=-1)

    @torch.no_grad()
    def project_(self) -> None:
        """Euclidean-project every routing row onto the probability simplex."""

        values = self.route_weights
        if values.ndim != 2 or not torch.isfinite(values).all():
            raise ValueError("cannot project nonfinite routing parameters")
        ordered, _ = torch.sort(values, dim=1, descending=True)
        cumulative = ordered.cumsum(1) - 1.0
        indices = torch.arange(1, values.shape[1] + 1, device=values.device, dtype=values.dtype)
        positive = ordered - cumulative / indices > 0
        rho = positive.sum(1).sub(1)
        theta = cumulative.gather(1, rho[:, None]).squeeze(1) / (rho.to(values.dtype) + 1.0)
        values.copy_(torch.clamp(values - theta[:, None], min=0.0))
        self._validate_simplex()


def from_adapter(adapter: Any) -> ProjectedSimplexRouter:
    """Construct the router from the frozen adapter's public dimensions/buffer."""

    dimensions = getattr(adapter, "dimensions", None)
    selected = getattr(adapter, "selected", None)
    if not isinstance(dimensions, dict) or not isinstance(selected, Tensor):
        raise TypeError("adapter must expose dimensions and selected")
    source_layers = dimensions.get("source_layers")
    target_layers = dimensions.get("target_layers")
    if not isinstance(source_layers, int) or target_layers != selected.numel():
        raise ValueError("adapter routing dimensions are inconsistent")
    router = ProjectedSimplexRouter(source_layers, selected)
    return router.to(device=selected.device)


def encode_with_router(adapter: Any, router: ProjectedSimplexRouter, source: Tensor) -> Tensor:
    """Apply the frozen normalization and encoder to routed features."""

    if router.target_layers != int(adapter.dimensions["target_layers"]):
        raise ValueError("router and adapter target-layer counts differ")
    if router.source_layers != int(adapter.dimensions["source_layers"]):
        raise ValueError("router and adapter source-layer counts differ")
    features = (router.features(source).float() - adapter.x_mean) / adapter.x_scale
    return torch.bmm(features, adapter.encoder)


def projected_optimizer_step(
    optimizer: torch.optim.Optimizer, router: ProjectedSimplexRouter
) -> None:
    """Perform one optimizer step and restore the routing simplex invariant."""

    optimizer.step()
    router.project_()


__all__ = [
    "ProjectedSimplexRouter",
    "encode_with_router",
    "from_adapter",
    "projected_optimizer_step",
]
