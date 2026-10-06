from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("selected_layer_comparator_test", HERE / "compare_selected_layers.py")
assert spec and spec.loader
subject = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = subject
spec.loader.exec_module(subject)


def rows(*, candidate_kl: float = 0.01, candidate_nll: float = 0.01,
         improved: int = 32, control_wins: int = 32, parity: bool = True,
         large_nll: int = 0) -> dict[str, list[dict[str, Any]]]:
    result = {name: [] for name in subject.CANDIDATES}
    for index in range(64):
        bucket = subject.BUCKETS[index // 32]
        local = index % 32
        old_kl = candidate_kl + (0.11 if local < improved else -0.01)
        old_nll = 0.0
        new_nll = 0.11 if local < large_nll else candidate_nll
        for label, kl, nll in (
            ("normalized_depth", old_kl, old_nll),
            ("primary_monotone", candidate_kl, new_nll),
        ):
            control_value = 1.0 if local < control_wins else 0.0
            result[label].append({
                "case_id": f"case-{index:02d}", "bucket": bucket,
                "parity": {"passed": parity},
                "arms": {
                    "native_cached": {"kl": 0.0, "nll_delta": 0.0},
                    "mapped_correct_source": {"kl": kl, "nll_delta": nll},
                    **{control: {"kl": control_value, "nll_delta": control_value} for control in subject.CONTROLS},
                },
            })
    return result


def test_absolute_evidence_requires_all_predeclared_gates() -> None:
    summary = subject.summarize(rows())
    assert summary["classification"] == "PRIMARY_MONOTONE_ABSOLUTE_EVIDENCE_SUPPORTED"
    assert summary["all_relative_gates_passed"] is True
    assert summary["absolute_evidence_conjunction_passed"] is True
    assert all(bucket["paired_kl_improvements"] == 32 for bucket in summary["buckets"].values())


def test_relative_evidence_does_not_promote_absolute_miss() -> None:
    summary = subject.summarize(rows(candidate_kl=0.03, candidate_nll=0.03))
    assert summary["classification"] == "PRIMARY_MONOTONE_RELATIVE_EVIDENCE_ONLY"
    assert summary["all_relative_gates_passed"] is True
    assert summary["absolute_evidence_conjunction_passed"] is False
    assert summary["promotion_allowed"] is False


@pytest.mark.parametrize(
    "kwargs,gate",
    [
        ({"improved": 23}, "paired_kl_improvements"),
        ({"control_wins": 30}, "beats_all_source_controls"),
        ({"large_nll": 4}, "large_nll_degradations"),
        ({"parity": False}, "native_parity"),
    ],
)
def test_any_bucket_gate_failure_blocks_hypothesis(kwargs: dict[str, Any], gate: str) -> None:
    summary = subject.summarize(rows(**kwargs))
    assert summary["classification"] == "PRIMARY_MONOTONE_MAPPING_HYPOTHESIS_NOT_SUPPORTED"
    assert any(not bucket["relative_gates"][gate] for bucket in summary["buckets"].values())


def test_candidate_order_and_finite_values_are_fail_closed() -> None:
    values = rows()
    values["primary_monotone"].reverse()
    with pytest.raises(subject.ComparisonError, match="order"):
        subject.summarize(values)
    values = rows()
    values["primary_monotone"][0]["arms"]["mapped_correct_source"]["kl"] = float("nan")
    with pytest.raises(subject.ComparisonError, match="nonfinite"):
        subject.summarize(values)
