"""Fixed coefficients and graph contribution, without model or cache input."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


def _load():
    path = Path(__file__).with_name("objective_switch.py")
    spec = importlib.util.spec_from_file_location("cache_supervision_objective", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OBJECTIVE = _load()


@pytest.mark.parametrize(
    ("label", "weight"),
    [("pure_kl_control", 0.0), ("kl_cache_0p02_treatment", 0.02)],
)
def test_fixed_specification_and_independent_return(label, weight):
    expected = {
        "label": label,
        "ce_weight": 0.0,
        "kl_weight": 1.0,
        "normalized_prefix_cache_mse_weight": weight,
        "weight_sweep": False,
    }
    assert OBJECTIVE.specification(label) == expected
    changed = OBJECTIVE.specification(label)
    changed["normalized_prefix_cache_mse_weight"] = 1.0
    assert OBJECTIVE.specification(label) == expected


@pytest.mark.parametrize("label", ["pure_kl", "kl_cache", "", "kl_cache_0p1"])
def test_unregistered_objectives_are_rejected(label):
    with pytest.raises(ValueError, match="unknown objective"):
        OBJECTIVE.combine(label, 1.0, 2.0, 3.0)


@pytest.mark.parametrize(
    ("label", "weight"),
    [("pure_kl_control", 0.0), ("kl_cache_0p02_treatment", 0.02)],
)
def test_value_and_gradient_contribution(label, weight):
    ce = torch.tensor(7.0, device="cpu", requires_grad=True)
    kl = torch.tensor(0.3, device="cpu", requires_grad=True)
    mse = torch.tensor(2.0, device="cpu", requires_grad=True)
    loss = OBJECTIVE.combine(label, ce, kl, mse)
    assert torch.equal(loss, 0.0 * ce + kl + weight * mse)
    loss.backward()
    assert ce.grad is not None and ce.grad.item() == 0.0
    assert kl.grad is not None and kl.grad.item() == 1.0
    assert mse.grad is not None and mse.grad.item() == pytest.approx(weight)


def test_mse_changes_shared_parameter_gradient_without_ce():
    parameter = torch.tensor(2.0, device="cpu", requires_grad=True)
    ce, kl, mse = parameter * 99.0, parameter.square(), (parameter - 5).square()
    control = OBJECTIVE.combine(OBJECTIVE.CONTROL, ce, kl, mse)
    treatment = OBJECTIVE.combine(OBJECTIVE.TREATMENT, ce, kl, mse)
    control_gradient = torch.autograd.grad(control, parameter, retain_graph=True)[0]
    treatment_gradient = torch.autograd.grad(treatment, parameter)[0]
    assert control_gradient.item() == 4.0
    assert treatment_gradient.item() == pytest.approx(4.0 + 0.02 * -6.0)
