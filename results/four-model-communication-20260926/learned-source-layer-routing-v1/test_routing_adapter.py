from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from torch import nn


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


routing = load("routing", HERE / "routing.py")
adapter_api = load("routing_adapter", HERE / "routing_adapter.py")


class Base(nn.Module):
    selected: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.dimensions = {"source_layers": 4, "target_layers": 2, "rank": 2}
        self.register_buffer("selected", torch.tensor([0, 3], dtype=torch.long))
        self.register_buffer("x_mean", torch.zeros(2, 1, 4))
        self.register_buffer("x_scale", torch.ones(2, 1, 4))
        self.register_buffer("y_scale", torch.ones(2, 1, 2))
        self.encoder = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 16)

    def features(self, source: torch.Tensor) -> torch.Tensor:
        selected = self.get_buffer("selected")
        assert selected is not None
        return torch.cat((source[selected], source[:1].expand(2, -1, -1)), -1)

    def encode(self, source: torch.Tensor) -> torch.Tensor:
        return torch.bmm(self.features(source), self.encoder)

    def align_latent(self, latent: torch.Tensor, _plan: object) -> torch.Tensor:
        return latent

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent

    def decode_layers(self, latent: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(latent.unbind())

    def forward(self, source: torch.Tensor, plan: object) -> torch.Tensor:
        return self.decode(self.align_latent(self.encode(source), plan))


def test_routed_adapter_is_exact_at_initialization_and_auditable() -> None:
    base = Base()
    router = routing.ProjectedSimplexRouter(4, base.selected)
    candidate = adapter_api.RoutedPositionAdapter(base, router)
    source = torch.arange(4 * 3 * 2, dtype=torch.float32).reshape(4, 3, 2)

    proof = adapter_api.exact_initial_parity(base, candidate, [(source, object())])
    audit = adapter_api.route_audit(router)
    assert proof == {
        "examples": 1,
        "exact": True,
        "route_parameters": 8,
        "route_state": "selected-layer-one-hot",
    }
    assert audit["changed_coefficients"] == 0
    assert audit["layers"][1]["initial_source_layer"] == 3
    assert audit["layers"][1]["selected_source_mass"] == 1.0
    assert candidate.map_content_layers(source, object())[0].shape == (3, 2)


def test_parity_rejects_changed_route() -> None:
    base = Base()
    router = routing.ProjectedSimplexRouter(4, base.selected)
    candidate = adapter_api.RoutedPositionAdapter(base, router)
    with torch.no_grad():
        router.route_weights[0] = torch.tensor([0.5, 0.5, 0.0, 0.0])
    with pytest.raises(adapter_api.RoutingAdapterError, match="one-hot"):
        adapter_api.exact_initial_parity(
            base, candidate, [(torch.ones(4, 1, 2), object())]
        )


def test_adapter_dimension_or_device_mismatch_rejected() -> None:
    base = Base()
    with pytest.raises(adapter_api.RoutingAdapterError):
        adapter_api.RoutedPositionAdapter(
            base, routing.ProjectedSimplexRouter(5, base.selected)
        )


def test_actual_frozen_position_adapter_has_exact_routed_parity() -> None:
    frozen = HERE.parent / "mps-qwen-phi-train-multiquery-v1-memory4"
    rendering = load("mesh_rendering", frozen / "execution-mesh_rendering.py")
    mesh_adapter = load("frozen_mesh_adapter", frozen / "execution-mesh_adapter.py")
    base = mesh_adapter.PositionAwareAdapter(4, 3, 2, 4, rank=2, residual_rank=1)
    with torch.no_grad():
        base.decoder.normal_()
        base.residual_up.normal_()
    router = routing.ProjectedSimplexRouter(4, base.selected)
    candidate = adapter_api.RoutedPositionAdapter(base, router)
    source = torch.randn(4, 3, 3)
    plan = rendering.AlignmentPlan(
        torch.arange(3),
        torch.arange(3),
        torch.ones(3),
        torch.zeros(3, rendering.POSITION_FEATURE_WIDTH),
        3,
        3,
    )

    proof = adapter_api.exact_initial_parity(base, candidate, [(source, plan)])
    assert proof["exact"] is True
    assert torch.equal(base(source, plan), candidate(source, plan))
