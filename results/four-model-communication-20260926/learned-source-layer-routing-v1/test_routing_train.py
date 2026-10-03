from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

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
training = load("routing_train", HERE / "routing_train.py")


class Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dimensions = {"source_layers": 3, "target_layers": 1, "rank": 1}
        self.register_buffer("selected", torch.tensor([0], dtype=torch.long))
        self.register_buffer("x_mean", torch.zeros(1, 1, 2))
        self.register_buffer("x_scale", torch.ones(1, 1, 2))
        self.register_buffer("y_scale", torch.ones(1, 1, 1))
        self.encoder = nn.Parameter(torch.ones(1, 2, 1))

    def align_latent(self, latent: torch.Tensor, _plan: object) -> torch.Tensor:
        return latent

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent


@dataclass
class Variant:
    source: torch.Tensor


@dataclass
class Pair:
    case_id: str
    category: str
    original: Variant
    counterfactual: Variant


def pairs() -> list[Pair]:
    result = []
    categories = training.CATEGORIES
    for index in range(32):
        source = torch.tensor([[[4.0]], [[1.0]], [[2.0]]]) + index / 100
        result.append(Pair(
            f"case-{index:02d}", categories[index // 8], Variant(source), Variant(source + 0.1)
        ))
    return result


class PairTrain:
    @staticmethod
    def _variant_backward(
        _torch, _runtime, adapter, matching, _crossed, *, ranking_coefficient, purpose_prefix
    ):
        assert ranking_coefficient == 1.0 and purpose_prefix
        value = adapter.router.routed_source(matching.source).sum()
        value = value + 0.01 * adapter.base.encoder.sum()
        value.backward()
        scalar = float(value.detach())
        return {
            "loss": scalar,
            "ce": scalar,
            "kl": 0.0,
            "mse": 0.0,
            "ranking": 0.0,
            "own_nll": scalar,
            "crossed_nll": scalar + 1.0,
            "margin": 1.0,
        }


def candidate():
    base = Base()
    return adapter_api.RoutedPositionAdapter(
        base, routing.ProjectedSimplexRouter(3, base.selected)
    )


@pytest.mark.parametrize("arm", ["fixed", "routed"])
def test_exact_schedule_and_optimizer_contract(arm: str) -> None:
    inventory = pairs()
    schedule = [pair.case_id for pair in inventory] * 4
    adapter = candidate()
    result = training.run_routing_arm(
        torch, PairTrain, SimpleNamespace(), adapter, inventory, schedule, arm=arm
    )

    assert result["updates"] == 128
    assert result["mapped_forward_count"] == 512
    assert result["teacher_forward_count"] == 256
    assert len(result["records"]) == 128
    if arm == "fixed":
        assert result["route_changed_coefficients"] == 0
        assert all(row["route_grad_nonzero"] == 0 for row in result["records"])
    else:
        assert result["route_changed_coefficients"] > 0
        assert all(row["route_grad_nonzero"] == 3 for row in result["records"])
        assert all(row["route_grad_nonzero_rows"] == 1 for row in result["records"])
        assert all(row["route_projected"] for row in result["records"])
        assert all(row["router_pre_clip_grad_norm"] > 0 for row in result["records"])
    assert all(row["base_pre_clip_grad_norm"] > 0 for row in result["records"])


def test_optimizer_groups_and_zero_grad_router_invariance() -> None:
    adapter = candidate()
    base = list(adapter.base.parameters())
    router_parameters = list(adapter.router.parameters())
    optimizer = training.build_optimizer(torch, base, router_parameters, "routed")
    before = adapter.router.route_weights.detach().clone()
    for parameter in router_parameters:
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    adapter.project_router_()

    assert torch.equal(adapter.router.route_weights, before)
    assert optimizer.param_groups[0]["lr"] == 3e-5
    assert optimizer.param_groups[0]["weight_decay"] == 0.01
    assert optimizer.param_groups[1]["lr"] == 0.003
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_invalid_schedule_and_zero_route_gradient_fail_closed() -> None:
    inventory = pairs()
    with pytest.raises(training.RoutingTrainingError, match="exactly four"):
        training.validate_schedule(inventory, [pair.case_id for pair in inventory] * 3)

    class NoRouteGradient(PairTrain):
        @staticmethod
        def _variant_backward(
            _torch, _runtime, adapter, matching, _crossed, **_kwargs
        ):
            value = adapter.base.encoder.sum()
            value.backward()
            return {"loss": 1.0}

    with pytest.raises(training.RoutingTrainingError, match="routing gradient"):
        training.run_routing_arm(
            torch,
            NoRouteGradient,
            SimpleNamespace(),
            candidate(),
            inventory,
            [pair.case_id for pair in inventory] * 4,
            arm="routed",
        )


def test_category_balance_is_required() -> None:
    inventory = pairs()
    inventory[-1].category = "comparison"
    with pytest.raises(training.RoutingTrainingError, match="eight cases"):
        training.validate_schedule(inventory, [pair.case_id for pair in inventory] * 4)


def test_streaming_loader_never_keeps_two_pairs_open() -> None:
    inventory = pairs()
    indexed = {pair.case_id: pair for pair in inventory}
    state = {"open": 0, "maximum": 0, "loads": 0}

    class Context:
        def __init__(self, case_id: str) -> None:
            self.case_id = case_id

        def __enter__(self):
            state["open"] += 1
            state["loads"] += 1
            state["maximum"] = max(state["maximum"], state["open"])
            return indexed[self.case_id]

        def __exit__(self, *_args):
            state["open"] -= 1

    result = training.run_routing_arm(
        torch,
        PairTrain,
        SimpleNamespace(),
        candidate(),
        inventory,
        [pair.case_id for pair in inventory] * 4,
        arm="fixed",
        pair_loader=Context,
    )

    assert result["updates"] == 128
    assert state == {"open": 0, "maximum": 1, "loads": 128}
