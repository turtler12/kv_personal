from __future__ import annotations

import importlib.util
from pathlib import Path
import random

import pytest
import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "verify_residual_two_pass_v1_under_test", HERE / "verify_residual_two_pass_v1.py"
)
assert spec and spec.loader
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)


def state() -> dict[str, torch.Tensor]:
    return {
        "selected": torch.tensor([[0, 1]]),
        "x_mean": torch.zeros(1, 2),
        "x_scale": torch.ones(1, 2),
        "y_mean": torch.zeros(1, 2),
        "y_scale": torch.ones(1, 2),
        "weight": torch.ones(1, 2, 2),
        "bias": torch.zeros(1, 1, 2),
        "down": torch.ones(1, 2, 1),
        "up": torch.zeros(1, 1, 2),
    }


def training_row(step: int, total: int, case_id: str) -> dict:
    return {
        "stage": "training", "step": step, "total": total, "case_id": case_id,
        "questions": 16, "supervised_tokens": 32,
        "loss": 0.1, "ce": 0.1, "mse": 0.1, "gradient_norm": 0.1,
    }


def ordered_events(seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    cases = [{"id": f"case-{index}"} for index in range(512)]
    rng = random.Random(seed + 100)
    ids: list[str] = []
    for _ in range(2):
        order = list(range(512))
        rng.shuffle(order)
        ids.extend(cases[index]["id"] for index in reversed(order))
    candidate = [training_row(index + 1, 1024, case_id) for index, case_id in enumerate(ids)]
    parent = [training_row(index + 1, 512, case_id) for index, case_id in enumerate(ids[:512])]
    return candidate, parent, cases


def test_checkpoint_comparison_requires_frozen_state_and_changed_residual() -> None:
    reference = state()
    trained = {name: value.clone() for name, value in reference.items()}
    trained["down"].add_(1)
    trained["up"].add_(1)

    report = proof.compare_checkpoint(reference, trained, step=128)
    assert report["changed_residual_parameters"] == ["down", "up"]
    trained["weight"].add_(1)
    with pytest.raises(AssertionError, match="frozen state changed"):
        proof.compare_checkpoint(reference, trained, step=128)


def test_training_order_proves_parent_prefix_and_two_deterministic_visits() -> None:
    candidate, parent, cases = ordered_events(23)
    report = proof.verify_training_order(candidate, parent, cases, 23)
    assert report["first_pass_matches_v10"] is True
    assert report["visits_per_case"] == 2
    candidate[512]["case_id"] = candidate[0]["case_id"]
    with pytest.raises(AssertionError):
        proof.verify_training_order(candidate, parent, cases, 23)
