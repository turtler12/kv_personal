from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location("cache_error_metrics", HERE / "metrics.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


METRICS = load()


def inputs() -> tuple[torch.Tensor, ...]:
    target = torch.full((36, 2, 2048), 3.0)
    prediction = target + 2
    mean = torch.ones((36, 1, 2048))
    scale = torch.full((36, 1, 2048), 2.0)
    return prediction, target, mean, scale


def regions() -> dict[str, list[int]]:
    return {"all": [0, 1], "queried_fact": [0], "matched_nonfact": [1]}


def test_known_loss_compatible_statistics_and_zero_energy() -> None:
    prediction, target, mean, scale = inputs()
    rows = METRICS.profile_cache(prediction, target, mean, scale, regions())
    assert len(rows) == 36 * 3 * 2
    fact_k = next(row for row in rows if
                  (row["layer"], row["region"], row["component"]) == (0, "queried_fact", "K"))
    assert fact_k["n"] == 1024
    assert fact_k["raw_sse"] == 4096
    assert fact_k["raw_rmse"] == 2
    assert fact_k["raw_signed_mean"] == 2
    assert fact_k["standardized_sse"] == 1024
    assert fact_k["standardized_rmse"] == 1
    assert fact_k["target_centered_standardized_energy"] == 1024
    assert fact_k["standardized_residual_energy_ratio"] == 1

    zero_energy = METRICS.profile_cache(target, target, target[:, :1], scale, regions())[0]
    assert zero_energy["standardized_sse"] == 0
    assert zero_energy["standardized_residual_energy_ratio"] is None


def test_scale_changes_only_standardized_statistics() -> None:
    prediction, target, mean, scale = inputs()
    scale[:, :, 1024:] = 4
    rows = METRICS.profile_cache(prediction, target, mean, scale, regions())
    k = next(row for row in rows if row["layer"] == 0 and row["region"] == "all"
             and row["component"] == "K")
    v = next(row for row in rows if row["layer"] == 0 and row["region"] == "all"
             and row["component"] == "V")
    assert k["raw_mse"] == v["raw_mse"] == 4
    assert k["standardized_mse"] == 1
    assert v["standardized_mse"] == 0.25


def test_aggregate_pools_sufficient_statistics_instead_of_ratios() -> None:
    rows = [
        {"n": 1, "raw_sse": 1.0, "raw_sae": 1.0, "raw_signed_sum": 1.0,
         "standardized_sse": 1.0, "standardized_sae": 1.0,
         "standardized_signed_sum": 1.0, "target_centered_standardized_energy": 1.0,
         "standardized_residual_energy_ratio": 999.0},
        {"n": 3, "raw_sse": 27.0, "raw_sae": 9.0, "raw_signed_sum": -9.0,
         "standardized_sse": 12.0, "standardized_sae": 6.0,
         "standardized_signed_sum": -6.0, "target_centered_standardized_energy": 25.0,
         "standardized_residual_energy_ratio": 999.0},
    ]
    result = METRICS.aggregate(rows)
    assert result["n"] == 4
    assert result["raw_mse"] == 7
    assert result["raw_signed_mean"] == -2
    assert result["standardized_mse"] == 13 / 4
    assert result["standardized_residual_energy_ratio"] == 0.5


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("prediction", torch.zeros(35, 2, 2048), "prediction"),
        ("target", torch.zeros(36, 3, 2048), "target"),
        ("mean", torch.zeros(36, 2048), "y_mean"),
        ("scale", torch.ones(36, 2, 2048), "y_scale"),
        ("prediction", torch.zeros(36, 2, 2048, dtype=torch.int64), "floating CPU"),
        ("target", torch.full((36, 2, 2048), float("nan")), "finite"),
        ("scale", torch.zeros(36, 1, 2048), "strictly positive"),
    ],
)
def test_invalid_tensor_inputs(field: str, replacement: torch.Tensor, message: str) -> None:
    prediction, target, mean, scale = inputs()
    values = {"prediction": prediction, "target": target, "mean": mean, "scale": scale}
    values[field] = replacement
    with pytest.raises(ValueError, match=message):
        METRICS.profile_cache(values["prediction"], values["target"], values["mean"],
                              values["scale"], regions())


def test_non_cpu_tensor_rejected_without_accessing_contents() -> None:
    _, target, mean, scale = inputs()
    with pytest.raises(ValueError, match="floating CPU"):
        METRICS.profile_cache(torch.empty((36, 2, 2048), device="meta"), target,
                              mean, scale, regions())


@pytest.mark.parametrize(
    "bad",
    [
        {"queried_fact": [0], "all": [0, 1], "matched_nonfact": [1]},
        {"all": [0], "queried_fact": [0], "matched_nonfact": [1]},
        {"all": [0, 1], "queried_fact": [0, 0], "matched_nonfact": [1, 0]},
        {"all": [0, 1], "queried_fact": [0], "matched_nonfact": [0]},
        {"all": [0, 1], "queried_fact": [True], "matched_nonfact": [1]},
        {"all": [0, 1], "queried_fact": [2], "matched_nonfact": [1]},
        {"all": [0, 1], "queried_fact": [], "matched_nonfact": []},
    ],
)
def test_invalid_regions_fail_closed(bad: dict[str, list[int]]) -> None:
    with pytest.raises(ValueError, match="region|regions|all|fact"):
        METRICS.profile_cache(*inputs(), bad)


def test_aggregate_rejects_nonfinite_or_negative_unsigned_statistics() -> None:
    base = {"n": 1, "raw_sse": 1.0, "raw_sae": 1.0, "raw_signed_sum": -1.0,
            "standardized_sse": 1.0, "standardized_sae": 1.0,
            "standardized_signed_sum": -1.0,
            "target_centered_standardized_energy": 1.0}
    assert math.isfinite(float(METRICS.aggregate([base])["raw_rmse"]))
    with pytest.raises(ValueError, match="raw_sse"):
        METRICS.aggregate([{**base, "raw_sse": -1.0}])
    with pytest.raises(ValueError, match="standardized_sae"):
        METRICS.aggregate([{**base, "standardized_sae": float("nan")}])


def test_finite_inputs_that_overflow_reductions_fail_closed() -> None:
    prediction = torch.full((36, 2, 2048), 1e308, dtype=torch.float64)
    target = torch.zeros_like(prediction)
    mean = torch.zeros((36, 1, 2048), dtype=torch.float64)
    scale = torch.ones_like(mean)
    one_row = {"all": [0, 1], "queried_fact": [0], "matched_nonfact": [1]}
    with pytest.raises(FloatingPointError, match="nonfinite"):
        METRICS.profile_cache(prediction, target, mean, scale, one_row)
