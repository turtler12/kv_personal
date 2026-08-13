"""Gate and verdict reporting for the Qwen3 KV-transfer proof of concept."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal, TypeAlias

from router.research.real_kv_transfer.evaluate import EvaluationResult
from router.research.real_kv_transfer.latency import LatencyBenchmarkResult, select_prefix_result

Outcome: TypeAlias = Literal["pass", "implementation_failure", "quality_failure", "latency_failure"]
Category: TypeAlias = Literal["implementation", "quality", "latency"]


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    """Quality thresholds stated in the POC plan."""

    mapped_perplexity_ratio_max: float = 1.25
    mapped_top1_agreement_min: float = 0.80
    mean_floor_normalized_retention_min: float = 0.80


@dataclass(frozen=True, slots=True)
class LatencyThresholds:
    """8K latency thresholds stated in the POC plan."""

    prefix_length: int = 8_192
    transfer_p50_max_ms: float = 250.0
    transfer_p95_max_ms: float = 400.0
    speedup_p50_min: float = 2.0
    speedup_p95_min: float = 2.0


@dataclass(frozen=True, slots=True)
class PlanThresholds:
    """All pass/fail thresholds from the POC success criteria."""

    quality: QualityThresholds = field(default_factory=QualityThresholds)
    latency: LatencyThresholds = field(default_factory=LatencyThresholds)


@dataclass(frozen=True, slots=True)
class ImplementationEvidence:
    """Implementation gates that must pass before quality or latency can pass."""

    existing_controls_passed: bool
    compatibility_passed: bool
    target_cache_reinjection_passed: bool
    negative_controls_detected: bool
    finite_held_out_r2: bool
    mapper_serialization_deterministic: bool

    @classmethod
    def from_mapping(cls, values: Mapping[str, bool]) -> ImplementationEvidence:
        required = cls.__dataclass_fields__.keys()
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"implementation evidence missing keys: {', '.join(missing)}")
        return cls(**{key: bool(values[key]) for key in required})

    def to_checks(self) -> tuple[tuple[str, bool], ...]:
        return tuple((key, bool(value)) for key, value in asdict(self).items())


@dataclass(frozen=True, slots=True)
class GateCheck:
    """One strict gate check with observed value and threshold text."""

    category: Category
    name: str
    passed: bool
    observed: float | bool | Literal["skipped"] | None
    threshold: str
    details: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VerdictReport:
    """One-page POC verdict data."""

    outcome: Outcome
    checks: tuple[GateCheck, ...]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"

    def checks_by_category(self, category: Category) -> tuple[GateCheck, ...]:
        return tuple(check for check in self.checks if check.category == category)

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
        }

    def to_markdown(self) -> str:
        lines = [f"# Qwen3 KV-transfer POC verdict: {self.outcome}", ""]
        lines.append("| Category | Gate | Observed | Threshold | Result |")
        lines.append("|---|---|---:|---|---|")
        for check in self.checks:
            observed = "missing" if check.observed is None else str(check.observed)
            if check.observed == "skipped":
                result = "SKIPPED"
            else:
                result = "PASS" if check.passed else "FAIL"
            lines.append(
                f"| {check.category} | {check.name} | {observed} | {check.threshold} | {result} |"
            )
        return "\n".join(lines)


def build_verdict_report(
    *,
    evaluation: EvaluationResult,
    latency: LatencyBenchmarkResult | Sequence[LatencyBenchmarkResult],
    implementation: ImplementationEvidence | Mapping[str, bool],
    thresholds: PlanThresholds | None = None,
) -> VerdictReport:
    """Strictly check every plan threshold and produce the final outcome."""

    limits = thresholds or PlanThresholds()
    implementation_evidence = (
        implementation
        if isinstance(implementation, ImplementationEvidence)
        else ImplementationEvidence.from_mapping(implementation)
    )
    latency_cell = select_prefix_result(latency, prefix_length=limits.latency.prefix_length)

    checks: list[GateCheck] = []
    checks.extend(_implementation_checks(implementation_evidence))
    checks.extend(_quality_checks(evaluation, limits.quality))
    checks.extend(_latency_checks(latency_cell, limits.latency))

    if any(not check.passed for check in checks if check.category == "implementation"):
        outcome: Outcome = "implementation_failure"
    elif any(not check.passed for check in checks if check.category == "quality"):
        outcome = "quality_failure"
    elif any(not check.passed for check in checks if check.category == "latency"):
        outcome = "latency_failure"
    else:
        outcome = "pass"
    return VerdictReport(outcome=outcome, checks=tuple(checks))


def _implementation_checks(evidence: ImplementationEvidence) -> list[GateCheck]:
    return [
        GateCheck(
            category="implementation",
            name=name,
            passed=passed,
            observed=passed,
            threshold="must be true",
        )
        for name, passed in evidence.to_checks()
    ]


def _quality_checks(evaluation: EvaluationResult, thresholds: QualityThresholds) -> list[GateCheck]:
    checks: list[GateCheck] = []
    ratio = _safe_ratio(evaluation.mapped.prefix_perplexity, evaluation.oracle.prefix_perplexity)
    checks.append(
        _numeric_check(
            category="quality",
            name="mapped_perplexity_ratio",
            observed=ratio,
            threshold=f"<= {thresholds.mapped_perplexity_ratio_max}",
            passed=ratio is not None and ratio <= thresholds.mapped_perplexity_ratio_max,
        )
    )
    mapped_top1 = evaluation.mapped.next_token_top1_agreement
    checks.append(
        _numeric_check(
            category="quality",
            name="mapped_top1_agreement",
            observed=mapped_top1,
            threshold=f">= {thresholds.mapped_top1_agreement_min}",
            passed=mapped_top1 is not None and mapped_top1 >= thresholds.mapped_top1_agreement_min,
        )
    )
    checks.append(
        _numeric_check(
            category="quality",
            name="mapped_beats_direct_kl",
            observed=_improvement_delta(
                direct=evaluation.direct.next_token_kl_from_oracle,
                mapped=evaluation.mapped.next_token_kl_from_oracle,
                higher_is_better=False,
            ),
            threshold="> 0 lower-is-better improvement",
            passed=_beats_direct(
                direct=evaluation.direct.next_token_kl_from_oracle,
                mapped=evaluation.mapped.next_token_kl_from_oracle,
                higher_is_better=False,
            ),
            details="direct KL minus mapped KL",
        )
    )
    checks.append(
        _numeric_check(
            category="quality",
            name="mapped_beats_direct_perplexity",
            observed=_improvement_delta(
                direct=evaluation.direct.prefix_perplexity,
                mapped=evaluation.mapped.prefix_perplexity,
                higher_is_better=False,
            ),
            threshold="> 0 lower-is-better improvement",
            passed=_beats_direct(
                direct=evaluation.direct.prefix_perplexity,
                mapped=evaluation.mapped.prefix_perplexity,
                higher_is_better=False,
            ),
            details="direct perplexity minus mapped perplexity",
        )
    )
    checks.append(
        _numeric_check(
            category="quality",
            name="mapped_beats_direct_attention_cosine",
            observed=_improvement_delta(
                direct=evaluation.direct.attention_output_cosine,
                mapped=evaluation.mapped.attention_output_cosine,
                higher_is_better=True,
            ),
            threshold="> 0 higher-is-better improvement",
            passed=_beats_direct(
                direct=evaluation.direct.attention_output_cosine,
                mapped=evaluation.mapped.attention_output_cosine,
                higher_is_better=True,
            ),
            details="mapped cosine minus direct cosine",
        )
    )
    retention = evaluation.mean_floor_normalized_task_retention
    checks.append(
        _numeric_check(
            category="quality",
            name="mean_floor_normalized_retention",
            observed=retention,
            threshold=f">= {thresholds.mean_floor_normalized_retention_min}",
            passed=retention is not None
            and retention >= thresholds.mean_floor_normalized_retention_min,
        )
    )
    return checks


def _latency_checks(
    result: LatencyBenchmarkResult, thresholds: LatencyThresholds
) -> list[GateCheck]:
    metadata = result.metadata or {}
    status = metadata.get("status")
    if isinstance(status, str) and status:
        return [
            GateCheck(
                category="latency",
                name=name,
                passed=False,
                observed="skipped",
                threshold=threshold,
                details=status,
            )
            for name, threshold in (
                ("transfer_p50_ms_at_8k", f"<= {thresholds.transfer_p50_max_ms} ms"),
                ("transfer_p95_ms_at_8k", f"<= {thresholds.transfer_p95_max_ms} ms"),
                ("speedup_p50_at_8k", f">= {thresholds.speedup_p50_min}x"),
                ("speedup_p95_at_8k", f">= {thresholds.speedup_p95_min}x"),
            )
        ]
    return [
        _numeric_check(
            category="latency",
            name="transfer_p50_ms_at_8k",
            observed=result.transfer.p50_ms,
            threshold=f"<= {thresholds.transfer_p50_max_ms} ms",
            passed=result.transfer.p50_ms <= thresholds.transfer_p50_max_ms,
        ),
        _numeric_check(
            category="latency",
            name="transfer_p95_ms_at_8k",
            observed=result.transfer.p95_ms,
            threshold=f"<= {thresholds.transfer_p95_max_ms} ms",
            passed=result.transfer.p95_ms <= thresholds.transfer_p95_max_ms,
        ),
        _numeric_check(
            category="latency",
            name="speedup_p50_at_8k",
            observed=result.speedup_p50,
            threshold=f">= {thresholds.speedup_p50_min}x",
            passed=result.speedup_p50 >= thresholds.speedup_p50_min,
        ),
        _numeric_check(
            category="latency",
            name="speedup_p95_at_8k",
            observed=result.speedup_p95,
            threshold=f">= {thresholds.speedup_p95_min}x",
            passed=result.speedup_p95 >= thresholds.speedup_p95_min,
        ),
    ]


def _numeric_check(
    *,
    category: Category,
    name: str,
    observed: float | None,
    threshold: str,
    passed: bool,
    details: str = "",
) -> GateCheck:
    sane = observed is not None and math.isfinite(observed)
    return GateCheck(
        category=category,
        name=name,
        passed=bool(passed and sane),
        observed=None if observed is None else float(observed),
        threshold=threshold,
        details=details,
    )


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return None
    return float(numerator / denominator)


def _beats_direct(*, direct: float | None, mapped: float | None, higher_is_better: bool) -> bool:
    delta = _improvement_delta(direct=direct, mapped=mapped, higher_is_better=higher_is_better)
    return delta is not None and delta > 0.0


def _improvement_delta(
    *, direct: float | None, mapped: float | None, higher_is_better: bool
) -> float | None:
    if direct is None or mapped is None:
        return None
    if not math.isfinite(direct) or not math.isfinite(mapped):
        return None
    return float(mapped - direct if higher_is_better else direct - mapped)
