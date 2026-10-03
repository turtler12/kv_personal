"""Additive routed view of the frozen position-aware adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn

try:
    from .routing import ProjectedSimplexRouter, encode_with_router
except ImportError:  # pragma: no cover - standalone bound loading
    from routing import ProjectedSimplexRouter, encode_with_router


class RoutingAdapterError(RuntimeError):
    """The routed adapter boundary differs from the frozen parent."""


class RoutedPositionAdapter(nn.Module):
    """Compose a frozen-compatible adapter with projected layer routing."""

    def __init__(self, base: nn.Module, router: ProjectedSimplexRouter) -> None:
        super().__init__()
        dimensions = getattr(base, "dimensions", None)
        if (
            not isinstance(dimensions, dict)
            or dimensions.get("source_layers") != router.source_layers
            or dimensions.get("target_layers") != router.target_layers
            or not callable(getattr(base, "align_latent", None))
            or not callable(getattr(base, "decode", None))
        ):
            raise RoutingAdapterError("base is not the matching position-aware adapter")
        if next(base.parameters()).device != router.route_weights.device:
            raise RoutingAdapterError("base and router must share a device")
        self.base = base
        self.router = router

    @property
    def dimensions(self) -> dict[str, int]:
        return cast(dict[str, int], cast(Any, self.base).dimensions)

    @property
    def selected(self) -> Tensor:
        return cast(Tensor, cast(Any, self.base).selected)

    @property
    def y_scale(self) -> Tensor:
        return cast(Tensor, cast(Any, self.base).y_scale)

    def encode(self, source: Tensor) -> Tensor:
        return encode_with_router(self.base, self.router, source)

    def forward(self, source: Tensor, plan: Any) -> Tensor:
        base = cast(Any, self.base)
        return cast(Tensor, base.decode(base.align_latent(self.encode(source), plan)))

    def map_content_layers(self, source: Tensor, plan: Any) -> tuple[Tensor, ...]:
        base = cast(Any, self.base)
        latent = base.align_latent(self.encode(source), plan)
        return cast(tuple[Tensor, ...], base.decode_layers(latent))

    def project_router_(self) -> None:
        self.router.project_()


def exact_initial_parity(
    base: Any,
    routed: RoutedPositionAdapter,
    examples: Sequence[tuple[Tensor, Any]],
) -> dict[str, Any]:
    """Prove bit-exact parent/routed content before the first update."""

    if not examples:
        raise RoutingAdapterError("initial parity requires at least one example")
    if not torch.equal(routed.router.route_weights, routed.router.initial_routes):
        raise RoutingAdapterError("routing parameters are not at the parent one-hot state")
    checked = 0
    with torch.no_grad():
        for source, plan in examples:
            parent = base(source, plan)
            candidate = routed(source, plan)
            if not torch.equal(parent, candidate):
                raise RoutingAdapterError("routed initialization changed parent content")
            checked += 1
    return {
        "examples": checked,
        "exact": True,
        "route_parameters": routed.router.route_weights.numel(),
        "route_state": "selected-layer-one-hot",
    }


def route_audit(router: ProjectedSimplexRouter) -> dict[str, Any]:
    """Return small auditable simplex and movement statistics."""

    weights = router.route_weights.detach().float()
    initial = router.initial_routes.detach().float()
    if not torch.isfinite(weights).all():
        raise RoutingAdapterError("routing weights became nonfinite")
    layers = []
    for layer in range(router.target_layers):
        row = weights[layer]
        delta = row - initial[layer]
        positive = row[row > 0]
        layers.append({
            "target_layer": layer,
            "initial_source_layer": int(router.selected[layer]),
            "argmax_source_layer": int(row.argmax()),
            "selected_source_mass": float(row[router.selected[layer]]),
            "nonzero_source_layers": int(torch.count_nonzero(row)),
            "l1_change": float(delta.abs().sum()),
            "entropy_nats": float(-(positive * positive.log()).sum()),
        })
    return {
        "rows": int(weights.shape[0]),
        "columns": int(weights.shape[1]),
        "parameters": int(weights.numel()),
        "minimum": float(weights.min()),
        "maximum": float(weights.max()),
        "maximum_row_sum_error": float((weights.sum(1) - 1).abs().max()),
        "changed_coefficients": int(torch.count_nonzero(weights != initial)),
        "maximum_abs_change": float((weights - initial).abs().max()),
        "layers": layers,
    }


__all__ = [
    "RoutedPositionAdapter",
    "RoutingAdapterError",
    "exact_initial_parity",
    "route_audit",
]
