"""CPU-only tests for Qwen3 KV-transfer verdict gates."""

from __future__ import annotations

from router.research.real_kv_transfer.evaluate import EvaluationResult, VariantEvaluation
from router.research.real_kv_transfer.latency import LatencyBenchmarkResult, PhaseTimingSummary
from router.research.real_kv_transfer.report import ImplementationEvidence, build_verdict_report


def _summary(phase: str, value_ms: float) -> PhaseTimingSummary:
    return PhaseTimingSummary.from_samples(phase, [value_ms, value_ms, value_ms], warmups=1)


def _latency(
    *,
    transfer_ms: float = 200.0,
    baseline_ms: float = 500.0,
    skipped: bool = False,
) -> LatencyBenchmarkResult:
    return LatencyBenchmarkResult(
        prefix_length=8192,
        mapper=_summary("mapper", 120.0),
        boundary=_summary("boundary", 80.0),
        transfer=_summary("transfer", transfer_ms),
        baseline_prefill=_summary("baseline_prefill", baseline_ms),
        metadata={"status": "not run because the quality gate failed"} if skipped else None,
    )


def _evaluation(*, top1: float = 0.82, mapped_ppl: float = 12.0) -> EvaluationResult:
    return EvaluationResult(
        oracle=VariantEvaluation(name="oracle", prefix_perplexity=10.0),
        reinjection=VariantEvaluation(name="reinjection", prefix_perplexity=10.0),
        direct=VariantEvaluation(
            name="direct",
            prefix_perplexity=15.0,
            next_token_kl_from_oracle=0.20,
            attention_output_cosine=0.70,
        ),
        mapped=VariantEvaluation(
            name="mapped",
            prefix_perplexity=mapped_ppl,
            next_token_kl_from_oracle=0.10,
            next_token_top1_agreement=top1,
            attention_output_cosine=0.90,
        ),
        mean_floor_normalized_task_retention=0.83,
    )


def _implementation() -> ImplementationEvidence:
    return ImplementationEvidence(
        existing_controls_passed=True,
        compatibility_passed=True,
        target_cache_reinjection_passed=True,
        negative_controls_detected=True,
        finite_held_out_r2=True,
        mapper_serialization_deterministic=True,
    )


def test_report_checks_every_success_threshold_and_passes() -> None:
    report = build_verdict_report(
        evaluation=_evaluation(),
        latency=_latency(),
        implementation=_implementation(),
    )

    assert report.outcome == "pass"
    assert report.passed
    check_names = {check.name for check in report.checks}
    assert {
        "mapped_perplexity_ratio",
        "mapped_top1_agreement",
        "mapped_beats_direct_kl",
        "mapped_beats_direct_perplexity",
        "mapped_beats_direct_attention_cosine",
        "mean_floor_normalized_retention",
        "transfer_p50_ms_at_8k",
        "transfer_p95_ms_at_8k",
        "speedup_p50_at_8k",
        "speedup_p95_at_8k",
    }.issubset(check_names)
    assert "Qwen3 KV-transfer POC verdict: pass" in report.to_markdown()


def test_report_returns_quality_failure_before_latency_when_quality_gate_fails() -> None:
    report = build_verdict_report(
        evaluation=_evaluation(top1=0.79),
        latency=_latency(transfer_ms=450.0, baseline_ms=600.0),
        implementation=_implementation(),
    )

    assert report.outcome == "quality_failure"
    failed = {check.name for check in report.checks if not check.passed}
    assert "mapped_top1_agreement" in failed
    assert "transfer_p95_ms_at_8k" in failed


def test_report_renders_deliberately_skipped_latency_without_numeric_sentinels() -> None:
    report = build_verdict_report(
        evaluation=_evaluation(top1=0.61),
        latency=_latency(transfer_ms=1.0e12, baseline_ms=1.0e12, skipped=True),
        implementation=_implementation(),
    )

    assert report.outcome == "quality_failure"
    latency_checks = report.checks_by_category("latency")
    assert latency_checks
    assert all(check.observed == "skipped" and not check.passed for check in latency_checks)
    assert all("quality gate failed" in check.details for check in latency_checks)
    markdown = report.to_markdown()
    assert "SKIPPED" in markdown
    assert "1000000000000.0" not in markdown


def test_report_returns_implementation_failure_first() -> None:
    implementation = ImplementationEvidence(
        existing_controls_passed=True,
        compatibility_passed=False,
        target_cache_reinjection_passed=True,
        negative_controls_detected=True,
        finite_held_out_r2=True,
        mapper_serialization_deterministic=True,
    )

    report = build_verdict_report(
        evaluation=_evaluation(top1=0.79),
        latency=_latency(transfer_ms=450.0, baseline_ms=600.0),
        implementation=implementation,
    )

    assert report.outcome == "implementation_failure"
    assert any(check.name == "compatibility_passed" and not check.passed for check in report.checks)


def test_missing_quality_metric_is_a_strict_failure() -> None:
    evaluation = EvaluationResult(
        oracle=VariantEvaluation(name="oracle", prefix_perplexity=10.0),
        reinjection=VariantEvaluation(name="reinjection"),
        direct=VariantEvaluation(
            name="direct",
            prefix_perplexity=15.0,
            next_token_kl_from_oracle=0.2,
            attention_output_cosine=0.7,
        ),
        mapped=VariantEvaluation(
            name="mapped",
            next_token_kl_from_oracle=0.1,
            next_token_top1_agreement=0.9,
            attention_output_cosine=0.9,
        ),
        mean_floor_normalized_task_retention=0.9,
    )

    report = build_verdict_report(
        evaluation=evaluation,
        latency=_latency(),
        implementation=_implementation(),
    )

    assert report.outcome == "quality_failure"
    assert any(
        check.name == "mapped_perplexity_ratio" and check.observed is None
        for check in report.checks
    )
