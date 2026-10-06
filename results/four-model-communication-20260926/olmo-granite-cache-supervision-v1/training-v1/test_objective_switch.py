from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest

import objective_switch as subject


def test_fixed_kl_plus_cache_mse_arithmetic() -> None:
    assert subject.specification("kl_cache") == {
        "label": "kl_cache",
        "ce_weight": 0.0,
        "kl_weight": 1.0,
        "normalized_prefix_cache_mse_weight": 0.02,
        "weight_sweep": False,
    }
    assert subject.combine("kl_cache", 13.0, 2.0, 5.0) == pytest.approx(2.1)


def test_rejects_other_objectives() -> None:
    for label in ("pure_kl", "ce_kl_cache", "kl_cache_1p0"):
        with pytest.raises(ValueError, match="unknown objective"):
            subject.specification(label)


def test_accepted_train_core_graph_uses_exact_point_zero_two_weight() -> None:
    import torch

    core_path = (
        Path(__file__).resolve().parents[2]
        / "phi-granite-selected-layer-comparison-v1/train_core.py"
    )
    assert hashlib.sha256(core_path.read_bytes()).hexdigest() == (
        "5ada9e9ed4572b8655744e6e355ad74b2806ebc7129631ea638e4a9c6a264e3a"
    )
    sys.modules["objective_switch"] = subject
    spec = importlib.util.spec_from_file_location("accepted_train_core", core_path)
    assert spec and spec.loader
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    predicted = torch.tensor(
        [[[1.0, -1.0], [2.0, -2.0]], [[0.5, -0.5], [1.5, -1.5]]],
        requires_grad=True,
    )
    target = torch.zeros_like(predicted)
    scale = torch.ones((2, 1, 2))
    mse = core._normalized_cache_mse(predicted, target, scale, torch)
    kl = predicted.new_tensor(0.75, requires_grad=True)
    loss = subject.combine("kl_cache", predicted.new_tensor(99.0), kl, mse)
    assert loss.item() == pytest.approx(0.75 + 0.02 * mse.item())
    loss.backward()
    assert kl.grad is not None and kl.grad.item() == pytest.approx(1.0)
    expected = 0.02 * 2.0 * predicted.detach() / predicted.numel()
    assert predicted.grad is not None
    assert torch.allclose(predicted.grad, expected)
