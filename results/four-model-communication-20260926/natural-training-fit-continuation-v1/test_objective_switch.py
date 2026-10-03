from __future__ import annotations

import objective_switch as objective
import pytest


@pytest.mark.parametrize("label,coefficients", [
    ("ce_kl_cache", (1.0, 1.0, 0.02)),
    ("kl_cache", (0.0, 1.0, 0.02)),
    ("pure_kl", (0.0, 1.0, 0.0)),
])
def test_exact_objective_coefficients_and_arithmetic(label: str, coefficients: tuple[float, ...]) -> None:
    spec = objective.specification(label)
    assert (spec["ce_coefficient"], spec["kl_native_to_mapped_coefficient"],
            spec["normalized_prefix_cache_mse_coefficient"]) == coefficients
    assert objective.combine(label, 10.0, 2.0, 5.0) == pytest.approx(
        coefficients[0] * 10 + coefficients[1] * 2 + coefficients[2] * 5)


def test_unknown_objective_fails_closed() -> None:
    with pytest.raises(objective.ObjectiveSwitchError):
        objective.specification("adaptive")
