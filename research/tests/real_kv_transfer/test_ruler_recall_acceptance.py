from __future__ import annotations

from typing import Any

from router.research.real_kv_transfer import ruler_recall
from router.research.real_kv_transfer.ruler_recall_acceptance import (
    RulerAcceptanceThresholds,
    build_ruler_acceptance_report,
)

PREFIX_HASH = "a" * 64
PROBE_HASH = "b" * 64


def _official_rows(count: int = 4) -> list[dict[str, object]]:
    rows = []
    for index in range(count):
        answer = f"{1_234_567 + index:07d}"
        rows.append(
            {
                "input": f"Essay before. The magic value is {answer}.\nWhat is the magic value?",
                "outputs": [answer],
                "answer_prefix": " Answer:",
                "length": 4096,
                "token_position_answer": 128,
            }
        )
    return rows


def _cases(count: int = 4) -> list[dict[str, Any]]:
    return ruler_recall.import_ruler_rows(
        _official_rows(count),
        task="niah_single_2",
        context_length=4096,
        source="synthetic-unit-test",
    )


def _result(
    case: dict[str, Any],
    variant: str,
    response: str,
    *,
    truncated: bool = False,
) -> dict[str, object]:
    return {
        "schema_version": ruler_recall.RESULT_SCHEMA,
        "case_id": case["id"],
        "variant": variant,
        "response": response,
        "generation_truncated": truncated,
        "prefix_token_sha256": PREFIX_HASH,
        "probe_token_sha256": PROBE_HASH,
        "needle_normalized_positions": [0.25],
        "kl32": 0.01,
        "first_token_kl": 0.01,
        "first_token_top1_agreement": 1.0,
        "continuation_token_agreement": 1.0,
    }


def _evaluated(
    *,
    degraded_candidate_cases: int = 0,
    hallucinate: bool = False,
    truncate_candidate: bool = False,
    omit_candidate_kl: bool = False,
) -> dict[str, Any]:
    cases = _cases()
    results: list[dict[str, object]] = []
    for index, case in enumerate(cases):
        answer = str(case["expected_answer_atoms"][0])
        for variant in ruler_recall.REQUIRED_VARIANTS:
            response = answer if variant in {"target_native", "mapped"} else "unknown"
            if variant == "mapped" and index < degraded_candidate_cases:
                response = "7654321"
            if variant == "mapped" and hallucinate:
                response = f"{answer} and 7654321"
            row = _result(
                case,
                variant,
                response,
                truncated=truncate_candidate and variant == "mapped" and index == 0,
            )
            if omit_candidate_kl and variant == "mapped" and index == 0:
                del row["kl32"]
            results.append(row)
    return ruler_recall.evaluate(cases, results)


def _thresholds() -> RulerAcceptanceThresholds:
    return RulerAcceptanceThresholds(
        min_samples_per_task_context_cell=4,
        expected_tasks=("niah_single_2",),
        expected_context_lengths=(4096,),
    )


def test_ruler_acceptance_passes_native_equivalent_candidate() -> None:
    verdict = build_ruler_acceptance_report(_evaluated(), thresholds=_thresholds())

    assert verdict["outcome"] == "pass_ruler_pilot"
    assert verdict["passed"] is True
    assert all(check["passed"] for check in verdict["checks"])


def test_ruler_acceptance_reports_direct_baseline() -> None:
    verdict = build_ruler_acceptance_report(
        _evaluated(), candidate_variant="direct", thresholds=_thresholds()
    )

    assert verdict["candidate_variant"] == "direct"
    assert verdict["outcome"] == "reject"
    assert verdict["passed"] is False


def test_ruler_acceptance_rejects_paired_recall_regression() -> None:
    verdict = build_ruler_acceptance_report(
        _evaluated(degraded_candidate_cases=2), thresholds=_thresholds()
    )

    assert verdict["outcome"] == "reject"
    failed = {check["name"] for check in verdict["checks"] if not check["passed"]}
    assert "aggregate_f1_noninferiority" in failed
    assert "critical_task_context_noninferiority" in failed
    assert "floor_normalized_f1_retention" in failed


def test_ruler_acceptance_rejects_hallucinated_answer_atoms() -> None:
    verdict = build_ruler_acceptance_report(
        _evaluated(hallucinate=True), thresholds=_thresholds()
    )

    assert verdict["outcome"] == "reject"
    failed = {check["name"] for check in verdict["checks"] if not check["passed"]}
    assert "hallucinated_atoms_per_example_delta" in failed


def test_ruler_acceptance_marks_truncation_invalid() -> None:
    verdict = build_ruler_acceptance_report(
        _evaluated(truncate_candidate=True), thresholds=_thresholds()
    )

    assert verdict["outcome"] == "invalid_experiment"
    failed = {check["name"] for check in verdict["checks"] if not check["passed"]}
    assert "candidate_truncation_rate" in failed


def test_ruler_acceptance_requires_same_item_fidelity_coverage() -> None:
    verdict = build_ruler_acceptance_report(
        _evaluated(omit_candidate_kl=True), thresholds=_thresholds()
    )

    assert verdict["outcome"] == "invalid_experiment"
    failed = {check["name"] for check in verdict["checks"] if not check["passed"]}
    assert "complete_same_item_fidelity_metrics" in failed


def test_ruler_acceptance_requires_every_frozen_task_context_cell() -> None:
    thresholds = RulerAcceptanceThresholds(
        min_samples_per_task_context_cell=4,
        expected_tasks=("niah_single_2",),
        expected_context_lengths=(4096, 8192),
    )

    verdict = build_ruler_acceptance_report(_evaluated(), thresholds=thresholds)

    assert verdict["outcome"] == "invalid_experiment"
    check = next(
        check
        for check in verdict["checks"]
        if check["name"] == "task_context_cell_sample_sizes"
    )
    assert check["passed"] is False
    assert check["observed"]["missing_cells"] == [("niah_single_2", 8192)]


def test_ruler_acceptance_rejects_unknown_evaluation_schema() -> None:
    report = _evaluated()
    report["schema_version"] = "unknown"

    verdict = build_ruler_acceptance_report(report, thresholds=_thresholds())

    assert verdict["outcome"] == "invalid_experiment"
    failed = {check["name"] for check in verdict["checks"] if not check["passed"]}
    assert "evaluation_schema" in failed
