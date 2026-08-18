from __future__ import annotations

from pathlib import Path

import pytest

from router.research.real_kv_transfer.functional_acceptance import (
    AcceptanceThresholds,
    build_acceptance_report,
)
from router.research.real_kv_transfer.functional_benchmark import (
    RESULT_SCHEMA,
    evaluate,
    paired_bootstrap_interval,
    read_jsonl,
)

CASES_PATH = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "kv_transfer_functional_v1"
    / "cases.jsonl"
)


def _correct_response(case: dict[str, object]) -> str:
    scorer = case["scorer"]
    assert isinstance(scorer, dict)
    if scorer["type"] == "exact":
        return str(scorer["expected"])
    groups = scorer["groups"]
    assert isinstance(groups, list)
    return "; ".join(str(group[0]) for group in groups)


def _results(
    *, degraded_candidate_cases: int = 0, omit_candidate_case: bool = False
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, case in enumerate(read_jsonl(CASES_PATH)):
        correct = _correct_response(case)
        arms = (
            ("target_native", correct, [1, 2, 3]),
            ("direct", "unknown", [9, 9, 9]),
            (
                "mapped",
                "unknown" if index < degraded_candidate_cases else correct,
                [8, 8, 8] if index < degraded_candidate_cases else [1, 2, 3],
            ),
            ("no_context", "unknown", [9, 9, 9]),
        )
        for variant, response, tokens in arms:
            if omit_candidate_case and index == 0 and variant == "mapped":
                continue
            rows.append(
                {
                    "schema_version": RESULT_SCHEMA,
                    "case_id": case["id"],
                    "variant": variant,
                    "response": response,
                    "first_token_id": tokens[0],
                    "continuation_token_ids": tokens,
                    "generation_truncated": False,
                }
            )
    return rows


def test_paired_bootstrap_interval_preserves_zero_delta_pairs() -> None:
    assert paired_bootstrap_interval([1.0, 0.5, 0.0], [1.0, 0.5, 0.0]) == [0.0, 0.0]


def test_paired_bootstrap_interval_validates_inputs() -> None:
    with pytest.raises(ValueError, match="same number"):
        paired_bootstrap_interval([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="confidence"):
        paired_bootstrap_interval([1.0], [1.0], confidence=1.0)


def test_acceptance_gate_passes_native_equivalent_candidate() -> None:
    report = evaluate(read_jsonl(CASES_PATH), _results())

    acceptance = build_acceptance_report(report)

    assert acceptance["outcome"] == "pass_smoke"
    assert acceptance["passed"] is True
    assert all(check["passed"] for check in acceptance["checks"])


def test_acceptance_gate_rejects_candidate_outside_noninferiority_margin() -> None:
    report = evaluate(read_jsonl(CASES_PATH), _results(degraded_candidate_cases=12))

    acceptance = build_acceptance_report(
        report,
        thresholds=AcceptanceThresholds(
            min_first_token_agreement=0.0,
            min_continuation_token_agreement=0.0,
        ),
    )

    assert acceptance["outcome"] == "reject"
    failed = {check["name"] for check in acceptance["checks"] if not check["passed"]}
    assert "paired_task_noninferiority" in failed
    assert "floor_normalized_task_retention" in failed


def test_acceptance_gate_marks_incomplete_experiment_invalid() -> None:
    report = evaluate(read_jsonl(CASES_PATH), _results(omit_candidate_case=True))

    acceptance = build_acceptance_report(report)

    assert acceptance["outcome"] == "invalid_experiment"
    failed = {check["name"] for check in acceptance["checks"] if not check["passed"]}
    assert "complete_paired_arms" in failed
