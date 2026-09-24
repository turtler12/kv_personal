from __future__ import annotations

import pytest

from subprompt_routing.report import build_report, render_markdown


def _row(
    case_id: str,
    arm: str,
    *,
    repeat: int = 0,
    quality: float = 1.0,
    total_ms: float = 100.0,
    accepted: bool = True,
    correct: bool = True,
    checker_pass: bool = True,
    truncated: bool = False,
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "arm": arm,
        "repeat": repeat,
        "quality": quality,
        "total_ms": total_ms,
        "ttft_ms": total_ms / 4,
        "generated_tokens": 10,
        "estimated_flops": 1_000.0,
        "peak_memory_bytes": 2_000,
        "accepted": accepted,
        "fallback_count": 0,
        "truncated": truncated,
        "answers": [
            {
                "correct": correct,
                "checker_pass": checker_pass,
                "text": "answer",
            }
        ],
    }


def test_arm_aggregation_retains_failures_truncations_and_false_accepts() -> None:
    rows = [
        _row("a", "mapped", quality=1.0, total_ms=10.0),
        _row(
            "b",
            "mapped",
            quality=0.0,
            total_ms=30.0,
            correct=False,
            checker_pass=True,
            truncated=True,
        ),
    ]

    arm = build_report(rows)["arms"]["mapped"]

    assert arm["accuracy"] == 0.5
    assert arm["p50_total_ms"] == 20.0
    assert arm["p95_total_ms"] == pytest.approx(29.0)
    assert arm["accepted_correct_rate"] == 0.5
    assert arm["false_accept_count"] == 1
    assert arm["unresolved_invalid_count"] == 1
    assert arm["truncation_count"] == 1
    assert arm["mean_generated_tokens"] == 10.0
    assert arm["mean_estimated_flops"] == 1_000.0
    assert arm["mean_peak_memory_bytes"] == 2_000.0


def test_paired_metrics_average_repeats_within_case() -> None:
    rows = [
        _row("a", "native_cached", quality=1.0, total_ms=100.0),
        _row("a", "mapped", quality=0.0, total_ms=50.0),
        _row("b", "native_cached", quality=0.0, total_ms=200.0),
    ]
    for repeat in range(9):
        rows.append(
            _row(
                "b",
                "mapped",
                repeat=repeat,
                quality=1.0,
                total_ms=100.0,
            )
        )

    comparison = build_report(rows)["comparisons"]["mapped_vs_native_cached"]

    assert comparison["paired_case_count"] == 2
    assert comparison["quality_delta"]["mean"] == 0.0
    assert comparison["mean_paired_speedup_ratio"] == 2.0
    assert comparison["status"] == "inconclusive"


def test_checker_reference_failures_are_separate_from_worker_truncations() -> None:
    row = _row("a", "mapped", accepted=False, checker_pass=False)
    row.update(checker_reference_truncated=True, checker_reference_format_incomplete=True,
               checker_evidence_call_count=2)
    arm = build_report([row])["arms"]["mapped"]
    assert arm["truncation_count"] == 0
    assert arm["checker_reference_truncation_count"] == 1
    assert arm["checker_reference_format_incomplete_count"] == 1
    assert arm["checker_evidence_call_count"] == 2


def test_mapped_candidate_passes_predeclared_mvp_gates() -> None:
    rows: list[dict[str, object]] = []
    for index in range(40):
        case_id = f"case-{index:02d}"
        for repeat in range(2):
            rows.extend(
                [
                    _row(
                        case_id,
                        "native_cached",
                        repeat=repeat,
                        quality=0.9,
                        total_ms=100.0,
                    ),
                    _row(
                        case_id,
                        "mapped",
                        repeat=repeat,
                        quality=0.9,
                        total_ms=80.0,
                    ),
                    _row(
                        case_id,
                        "no_context",
                        repeat=repeat,
                        quality=0.0,
                        total_ms=20.0,
                        accepted=False,
                        correct=False,
                        checker_pass=False,
                    ),
                ]
            )

    report = build_report(rows)
    comparison = report["comparisons"]["mapped_vs_native_cached"]

    assert report["status"] == "pass"
    assert report["production_ready"] is False
    assert comparison["status"] == "pass"
    assert comparison["p50_speedup_ratio"] == 1.25
    assert comparison["p95_speedup_ratio"] == 1.25
    assert comparison["quality_delta"]["ci95"] == [0.0, 0.0]
    assert all(gate["passed"] for gate in comparison["gates"].values())


def test_unresolved_candidate_result_fails_complete_mvp() -> None:
    rows: list[dict[str, object]] = []
    for index in range(40):
        case_id = f"case-{index:02d}"
        rows.extend(
            [
                _row(case_id, "native_cached", quality=0.9, total_ms=100.0),
                _row(
                    case_id,
                    "mapped",
                    quality=0.9,
                    total_ms=80.0,
                    accepted=index != 0,
                    checker_pass=index != 0,
                ),
            ]
        )

    comparison = build_report(rows)["comparisons"]["mapped_vs_native_cached"]

    assert comparison["status"] == "fail"
    assert comparison["unresolved_invalid_count"] == 1
    assert not comparison["gates"]["zero_unresolved_invalid"]["passed"]


def test_no_context_partial_coverage_is_inconclusive() -> None:
    rows: list[dict[str, object]] = []
    for index in range(40):
        case_id = f"case-{index:02d}"
        rows.extend(
            [
                _row(case_id, "native_cached", quality=1.0, total_ms=100.0),
                _row(case_id, "adaptive", quality=1.0, total_ms=80.0),
            ]
        )
        if index < 20:
            rows.append(
                _row(
                    case_id,
                    "no_context",
                    quality=0.0,
                    total_ms=20.0,
                    accepted=False,
                    correct=False,
                    checker_pass=False,
                )
            )

    comparison = build_report(rows)["comparisons"]["adaptive_vs_native_cached"]

    assert comparison["status"] == "inconclusive"
    assert not comparison["gates"]["no_context_floor"]["coverage_complete"]


def test_validation_rejects_duplicates_and_renderer_disclaims_production() -> None:
    row = _row("a", "mapped")
    with pytest.raises(ValueError, match="duplicate benchmark row"):
        build_report([row, dict(row)])

    report = build_report([row])
    rendered = render_markdown(report)
    assert "INCONCLUSIVE" in rendered
    assert "not production approval" in rendered


def test_renderer_labels_closed_choice_scope_without_free_generation_claim() -> None:
    report = build_report([_row("a", "mapped")])
    report["benchmark_scope"] = {
        "task_modes": ["closed_choice"],
        "categories": ["lookup"],
        "suite": "ledger",
        "device": "mps",
        "transfer": "direct_approximate",
        "choice_count": [8],
    }

    rendered = render_markdown(report)

    assert rendered.startswith("# Subprompt Routing Closed-Choice Benchmark Report")
    assert "Categories: **lookup**" in rendered
    assert "Device: **mps**" in rendered
    assert "Transfer mode: **direct_approximate**" in rendered
    assert "not free-text generation evidence" in rendered
