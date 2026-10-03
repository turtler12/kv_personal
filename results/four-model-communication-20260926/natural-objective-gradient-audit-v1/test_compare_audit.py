from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("audit_compare", HERE / "compare_audit.py")
assert SPEC is not None and SPEC.loader is not None
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def _row(index: int, analytic_kl: float, cosine: float | None = 0.0) -> dict[str, Any]:
    return {
        "case_id": f"case-{index}",
        "prefix_bucket": compare.BUCKETS[index // 16],
        "gradient_audit": {
            "objective_target_analysis": {
                "case_mean_analytic_kl_native_to_equal_weight_mixture": analytic_kl,
            },
            "pairwise": {"ce_kl": {"total": {"cosine": cosine}}},
        },
    }


def _rows(short: float = 0.03, long: float = 0.03) -> list[dict[str, Any]]:
    return [_row(index, short if index < 16 else long) for index in range(32)]


def test_classifies_equal_weight_output_target_mismatch() -> None:
    result = compare.classify(_rows(0.021, 0.05))
    assert result["classification"] == "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH"
    assert result["both_bucket_means_strictly_above_gate"] is True
    assert result["bucket_mean_analytic_kl_native_to_equal_weight_mixture"] == {
        "approximately-256": pytest.approx(0.021),
        "approximately-512": pytest.approx(0.05),
    }
    assert result["quality_certified"] is False
    assert result["route_qualified"] is False
    assert result["promotion_allowed"] is False


@pytest.mark.parametrize("short,long", [(0.02, 0.03), (0.019, 0.03), (0.03, 0.02)])
def test_classification_gate_is_strict_in_both_buckets(short: float, long: float) -> None:
    result = compare.classify(_rows(short, long))
    assert result["classification"] == "OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT"
    assert result["both_bucket_means_strictly_above_gate"] is False


def test_gradient_cosines_are_descriptive_and_allow_dead_parameter_path() -> None:
    rows = _rows()
    for row in rows:
        row["gradient_audit"]["pairwise"]["ce_kl"]["total"]["cosine"] = None
    result = compare.classify(rows)
    assert result["classification"] == "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH"
    assert result["descriptive_parameter_ce_kl_cosine_defined_cases"] == 0
    assert result["descriptive_parameter_ce_kl_median_cosine"] is None


def test_classification_requires_exact_balanced_inventory() -> None:
    with pytest.raises(compare.ComparisonError, match="balanced"):
        compare.classify(_rows()[:-1])


def test_pair_validator_accepts_explicit_undefined_zero_norm() -> None:
    compare._validate_pair({
        "dot_product": 0.0,
        "left_norm_squared": 0.0,
        "right_norm_squared": 1.0,
        "cosine_defined": False,
        "cosine": None,
    }, required_defined=False)


def test_pair_validator_rejects_null_cosine_without_flag() -> None:
    with pytest.raises(compare.ComparisonError, match="cosine arithmetic"):
        compare._validate_pair({
            "dot_product": 0.0,
            "left_norm_squared": 0.0,
            "right_norm_squared": 1.0,
            "cosine_defined": True,
            "cosine": None,
        }, required_defined=False)
