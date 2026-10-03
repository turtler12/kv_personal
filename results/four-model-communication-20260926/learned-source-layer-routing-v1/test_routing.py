from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("learned_source_layer_routing", HERE / "routing.py")
assert SPEC is not None and SPEC.loader is not None
routing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(routing)


def toy_adapter(selected: torch.Tensor, width: int = 3, rank: int = 2) -> SimpleNamespace:
    layers = selected.numel()
    return SimpleNamespace(
        dimensions={
            "source_layers": 4,
            "source_width": width,
            "target_layers": layers,
            "rank": rank,
        },
        selected=selected,
        x_mean=torch.zeros(layers, 1, width * 2),
        x_scale=torch.ones(layers, 1, width * 2),
        encoder=torch.arange(layers * width * 2 * rank, dtype=torch.float32).reshape(
            layers, width * 2, rank
        ),
    )


def test_exact_parent_features_and_encoder_output_at_initialization() -> None:
    selected = torch.tensor([0, 2, 3], dtype=torch.long)
    adapter = toy_adapter(selected)
    router = routing.from_adapter(adapter)
    source = torch.arange(4 * 5 * 3, dtype=torch.float32).reshape(4, 5, 3)
    parent_features = torch.cat((source[selected], source[:1].expand(3, -1, -1)), -1)
    parent_encoded = torch.bmm(parent_features, adapter.encoder)

    assert torch.equal(router.features(source), parent_features)
    assert torch.equal(routing.encode_with_router(adapter, router, source), parent_encoded)
    assert router.route_weights.numel() == 12


def test_every_route_weight_has_gradient_at_exact_one_hot_initialization() -> None:
    router = routing.ProjectedSimplexRouter(4, torch.tensor([0, 2], dtype=torch.long))
    source = torch.arange(1, 4 * 2 * 3 + 1, dtype=torch.float32).reshape(4, 2, 3)
    coefficients = torch.tensor([1.0, -0.25])[:, None, None]
    loss = (router.routed_source(source) * coefficients).sum()
    loss.backward()

    assert router.route_weights.grad is not None
    assert torch.count_nonzero(router.route_weights.grad).item() == 8
    assert torch.unique(router.route_weights.grad[0]).numel() == 4


def test_projection_restores_simplex_and_changes_route() -> None:
    router = routing.ProjectedSimplexRouter(4, torch.tensor([1, 3], dtype=torch.long))
    with torch.no_grad():
        router.route_weights.copy_(torch.tensor([[0.2, 0.6, 0.4, -0.1], [2.0, 0.0, 1.0, 0.0]]))
    router.project_()

    assert torch.all(router.route_weights >= 0)
    assert torch.allclose(router.route_weights.sum(1), torch.ones(2), atol=1e-6, rtol=0)
    assert not torch.equal(router.route_weights, router.initial_routes)


def test_optimizer_step_projects_and_keeps_forward_valid() -> None:
    router = routing.ProjectedSimplexRouter(3, torch.tensor([0], dtype=torch.long))
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    source = torch.tensor([[[3.0]], [[1.0]], [[2.0]]])
    router.routed_source(source).sum().backward()
    routing.projected_optimizer_step(optimizer, router)

    assert torch.allclose(router.route_weights.sum(1), torch.ones(1), atol=1e-6, rtol=0)
    assert torch.isfinite(router.routed_source(source)).all()


@pytest.mark.parametrize(
    "selected",
    [torch.tensor([], dtype=torch.long), torch.tensor([True]), torch.tensor([4], dtype=torch.long)],
)
def test_invalid_selection_rejected(selected: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        routing.ProjectedSimplexRouter(4, selected)


def test_invalid_source_and_unprojected_parameters_rejected() -> None:
    router = routing.ProjectedSimplexRouter(3, torch.tensor([0], dtype=torch.long))
    with pytest.raises(ValueError):
        router.routed_source(torch.zeros(2, 1, 1))
    with pytest.raises(ValueError):
        router.validate_boundary(torch.tensor([[[float("nan")]], [[0.0]], [[1.0]]]))
    with torch.no_grad():
        router.route_weights[0, 0] = 0.8
    with pytest.raises(ValueError, match="sum to one"):
        router.validate_boundary(torch.zeros(3, 1, 1))


def test_projected_step_can_leave_vertex_and_decrease_feasible_objective() -> None:
    router = routing.ProjectedSimplexRouter(3, torch.tensor([0], dtype=torch.long))
    source = torch.tensor([[[4.0]], [[1.0]], [[2.0]]])
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    before = float(router.routed_source(source).sum().detach())
    router.routed_source(source).sum().backward()
    routing.projected_optimizer_step(optimizer, router)
    after = float(router.routed_source(source).sum().detach())

    assert after < before
    assert router.route_weights[0, 0] < 1
    assert torch.allclose(router.route_weights.sum(1), torch.ones(1))


def test_unfavorable_constrained_direction_can_remain_at_vertex() -> None:
    router = routing.ProjectedSimplexRouter(3, torch.tensor([0], dtype=torch.long))
    source = torch.tensor([[[1.0]], [[3.0]], [[2.0]]])
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    router.routed_source(source).sum().backward()
    routing.projected_optimizer_step(optimizer, router)

    assert torch.equal(router.route_weights, router.initial_routes)
