from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("objective_switch_tested", HERE / "objective_switch.py")
assert SPEC is not None and SPEC.loader is not None
objective = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(objective)


def test_only_ce_differs_between_the_two_predeclared_objectives() -> None:
    ce = torch.tensor(2.0, requires_grad=True)
    kl = torch.tensor(3.0, requires_grad=True)
    mse = torch.tensor(5.0, requires_grad=True)
    unchanged = objective.combine("unchanged_objective", ce, kl, mse)
    ablated = objective.combine("kl_cache_ablation", ce, kl, mse)
    assert unchanged.item() == pytest.approx(5.1)
    assert ablated.item() == pytest.approx(3.1)
    assert (unchanged - ablated).item() == pytest.approx(ce.item())
    assert objective.specification("unchanged_objective")["ce_coefficient"] == 1.0
    assert objective.specification("kl_cache_ablation")["ce_coefficient"] == 0.0


def test_no_unplanned_objective_or_weight_is_accepted() -> None:
    with pytest.raises(objective.ObjectiveSwitchError):
        objective.combine("ce_only", 1.0, 2.0, 3.0)
