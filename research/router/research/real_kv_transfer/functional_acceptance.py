"""Strict, model-agnostic promotion gate for the functional KV-transfer suite.

This is a smoke gate, not a production benchmark. It rejects incomplete or
uninformative experiments before applying paired non-inferiority and behavioral
fidelity checks to one candidate mapping variant.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .functional_benchmark import evaluate, read_jsonl

ACCEPTANCE_SCHEMA = "kv-transfer-functional-acceptance/v1"
Category = Literal["validity", "quality", "fidelity"]


@dataclass(frozen=True, slots=True)
class AcceptanceThresholds:
    """Conservative defaults for the 40-case functional smoke suite."""

    min_case_count: int = 40
    min_native_mean_score: float = 0.80
    max_no_context_mean_score: float = 0.25
    task_noninferiority_margin: float = 0.10
    min_floor_normalized_retention: float = 0.80
    max_category_score_loss: float = 0.20
    min_direct_score_delta: float = 0.0
    min_first_token_agreement: float = 0.80
    min_continuation_token_agreement: float = 0.80
    max_native_truncation_rate: float = 0.05
    max_candidate_truncation_rate: float = 0.05

    def __post_init__(self) -> None:
        if self.min_case_count <= 0:
            raise ValueError("min_case_count must be positive")
        probability_fields = (
            "min_native_mean_score",
            "max_no_context_mean_score",
            "task_noninferiority_margin",
            "min_floor_normalized_retention",
            "max_category_score_loss",
            "min_first_token_agreement",
            "min_continuation_token_agreement",
            "max_native_truncation_rate",
            "max_candidate_truncation_rate",
        )
        for name in probability_fields:
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        if not math.isfinite(self.min_direct_score_delta):
            raise ValueError("min_direct_score_delta must be finite")


@dataclass(frozen=True, slots=True)
class AcceptanceCheck:
    category: Category
    name: str
    passed: bool
    observed: Any
    threshold: str
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(
    category: Category,
    name: str,
    observed: Any,
    threshold: str,
    passed: bool,
    details: str = "",
) -> AcceptanceCheck:
    return AcceptanceCheck(
        category=category,
        name=name,
        passed=bool(passed),
        observed=observed,
        threshold=threshold,
        details=details,
    )


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def build_acceptance_report(
    report: Mapping[str, Any],
    *,
    candidate_variant: str = "mapped",
    thresholds: AcceptanceThresholds | None = None,
) -> dict[str, Any]:
    """Apply strict validity, quality, and fidelity gates to an evaluated run."""

    limits = thresholds or AcceptanceThresholds()
    if not candidate_variant or candidate_variant in {
        "target_native",
        "direct",
        "no_context",
    }:
        raise ValueError("candidate_variant must name a distinct candidate arm")
    task_quality = report.get("task_quality")
    retention_by_variant = report.get("task_quality_retention")
    fidelity_by_variant = report.get("native_cache_fidelity")
    missing_by_variant = report.get("missing_required_results")
    if not all(
        isinstance(value, Mapping)
        for value in (
            task_quality,
            retention_by_variant,
            fidelity_by_variant,
            missing_by_variant,
        )
    ):
        raise ValueError("input is not a functional benchmark report")
    assert isinstance(task_quality, Mapping)
    assert isinstance(retention_by_variant, Mapping)
    assert isinstance(fidelity_by_variant, Mapping)
    assert isinstance(missing_by_variant, Mapping)

    required_variants = ("target_native", "direct", "no_context", candidate_variant)
    quality_missing = [name for name in required_variants if name not in task_quality]
    retention = retention_by_variant.get(candidate_variant)
    fidelity = fidelity_by_variant.get(candidate_variant)
    if (
        quality_missing
        or not isinstance(retention, Mapping)
        or not isinstance(fidelity, Mapping)
    ):
        missing = sorted(
            set(
                quality_missing
                + ([candidate_variant] if retention is None or fidelity is None else [])
            )
        )
        raise ValueError(
            f"candidate report data missing for variants: {', '.join(missing)}"
        )

    def overall(variant: str) -> Mapping[str, Any]:
        value = task_quality[variant]
        if not isinstance(value, Mapping) or not isinstance(
            value.get("overall"), Mapping
        ):
            raise ValueError(f"task quality summary missing for {variant}")
        return value["overall"]

    native = overall("target_native")
    direct = overall("direct")
    no_context = overall("no_context")
    candidate = overall(candidate_variant)
    retention_overall = retention.get("overall")
    if not isinstance(retention_overall, Mapping):
        raise ValueError(f"retention summary missing for {candidate_variant}")

    checks: list[AcceptanceCheck] = []
    case_count = report.get("case_count")
    checks.append(
        _check(
            "validity",
            "held_out_case_count",
            case_count,
            f">= {limits.min_case_count}",
            isinstance(case_count, int) and case_count >= limits.min_case_count,
        )
    )
    missing_counts: dict[str, int | None] = {}
    for variant in required_variants:
        missing = missing_by_variant.get(variant)
        if variant == candidate_variant and missing is None:
            # Non-default candidates are not part of REQUIRED_VARIANTS in the scorer.
            candidate_n = candidate.get("n")
            missing_count = (
                max(0, int(case_count) - int(candidate_n))
                if isinstance(case_count, int) and isinstance(candidate_n, int)
                else None
            )
        else:
            missing_count = len(missing) if isinstance(missing, list) else None
        missing_counts[variant] = missing_count
    checks.append(
        _check(
            "validity",
            "complete_paired_arms",
            missing_counts,
            "0 missing cases in every required arm",
            all(value == 0 for value in missing_counts.values()),
        )
    )

    native_score = _number(native.get("mean_score"))
    no_context_score = _number(no_context.get("mean_score"))
    checks.extend(
        (
            _check(
                "validity",
                "native_suite_suitability",
                native_score,
                f">= {limits.min_native_mean_score}",
                native_score is not None
                and native_score >= limits.min_native_mean_score,
                "The destination model must solve the benchmark before cache preservation is interpretable.",
            ),
            _check(
                "validity",
                "context_is_necessary",
                no_context_score,
                f"<= {limits.max_no_context_mean_score}",
                no_context_score is not None
                and no_context_score <= limits.max_no_context_mean_score,
                "A high no-context score means the suite is not testing transferred memory.",
            ),
        )
    )
    native_truncation = _number(native.get("generation_truncation_rate"))
    candidate_truncation = _number(candidate.get("generation_truncation_rate"))
    first_token = fidelity.get("native_first_token_agreement")
    first_token_n = first_token.get("n") if isinstance(first_token, Mapping) else None
    continuation_n = fidelity.get("native_continuation_token_agreement_n")
    complete_metric_coverage = (
        isinstance(case_count, int)
        and native.get("generation_truncation_n") == case_count
        and candidate.get("generation_truncation_n") == case_count
        and first_token_n == case_count
        and continuation_n == case_count
    )
    checks.append(
        _check(
            "validity",
            "complete_fidelity_observations",
            {
                "native_truncation": native.get("generation_truncation_n"),
                "candidate_truncation": candidate.get("generation_truncation_n"),
                "first_token": first_token_n,
                "continuation": continuation_n,
            },
            "one observation per held-out case for every fidelity metric",
            complete_metric_coverage,
        )
    )
    checks.append(
        _check(
            "validity",
            "native_generation_truncation",
            native_truncation,
            f"<= {limits.max_native_truncation_rate}",
            native_truncation is not None
            and native_truncation <= limits.max_native_truncation_rate,
        )
    )

    paired_ci = retention_overall.get("absolute_delta_paired_bootstrap_95")
    lower_bound = (
        _number(paired_ci[0])
        if isinstance(paired_ci, list) and len(paired_ci) == 2
        else None
    )
    checks.append(
        _check(
            "quality",
            "paired_task_noninferiority",
            {"delta": retention_overall.get("absolute_delta"), "ci95": paired_ci},
            f"95% lower bound >= -{limits.task_noninferiority_margin}",
            lower_bound is not None
            and lower_bound >= -limits.task_noninferiority_margin,
            "The paired interval resamples prompt-level candidate-minus-native score deltas.",
        )
    )
    by_category = retention.get("by_category")
    category_deltas = (
        {
            str(category): _number(summary.get("absolute_delta"))
            for category, summary in by_category.items()
            if isinstance(summary, Mapping)
        }
        if isinstance(by_category, Mapping)
        else {}
    )
    worst_category_delta = (
        min(value for value in category_deltas.values() if value is not None)
        if category_deltas
        and all(value is not None for value in category_deltas.values())
        else None
    )
    checks.append(
        _check(
            "quality",
            "worst_category_score_loss",
            {"worst_delta": worst_category_delta, "by_category": category_deltas},
            f">= -{limits.max_category_score_loss}",
            worst_category_delta is not None
            and worst_category_delta >= -limits.max_category_score_loss,
            "An acceptable aggregate must not hide collapse in one capability slice.",
        )
    )
    floor_retention = _number(retention_overall.get("floor_normalized_retention"))
    checks.append(
        _check(
            "quality",
            "floor_normalized_task_retention",
            floor_retention,
            f">= {limits.min_floor_normalized_retention}",
            floor_retention is not None
            and floor_retention >= limits.min_floor_normalized_retention,
        )
    )
    candidate_score = _number(candidate.get("mean_score"))
    direct_score = _number(direct.get("mean_score"))
    direct_delta = (
        candidate_score - direct_score
        if candidate_score is not None and direct_score is not None
        else None
    )
    checks.append(
        _check(
            "quality",
            "not_worse_than_direct_transfer",
            direct_delta,
            f">= {limits.min_direct_score_delta}",
            direct_delta is not None and direct_delta >= limits.min_direct_score_delta,
            "Mapping should not be worse than injecting the source cache unchanged.",
        )
    )

    first_token_rate = (
        _number(first_token.get("rate")) if isinstance(first_token, Mapping) else None
    )
    continuation_rate = _number(
        fidelity.get("native_continuation_token_agreement_mean")
    )
    checks.extend(
        (
            _check(
                "fidelity",
                "native_first_token_agreement",
                first_token_rate,
                f">= {limits.min_first_token_agreement}",
                first_token_rate is not None
                and first_token_rate >= limits.min_first_token_agreement,
            ),
            _check(
                "fidelity",
                "native_continuation_token_agreement",
                continuation_rate,
                f">= {limits.min_continuation_token_agreement}",
                continuation_rate is not None
                and continuation_rate >= limits.min_continuation_token_agreement,
            ),
            _check(
                "fidelity",
                "candidate_generation_truncation",
                candidate_truncation,
                f"<= {limits.max_candidate_truncation_rate}",
                candidate_truncation is not None
                and candidate_truncation <= limits.max_candidate_truncation_rate,
            ),
        )
    )

    failed_categories = {check.category for check in checks if not check.passed}
    if "validity" in failed_categories:
        outcome = "invalid_experiment"
    elif failed_categories:
        outcome = "reject"
    else:
        outcome = "pass_smoke"
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "outcome": outcome,
        "passed": outcome == "pass_smoke",
        "scope": "functional_smoke_only",
        "candidate_variant": candidate_variant,
        "thresholds": asdict(limits),
        "checks": [check.to_dict() for check in checks],
        "next_stage": (
            "Run the frozen RULER recall pilot and a held-out downstream pilot before production promotion."
        ),
    }


def _write_json(payload: Mapping[str, Any], output: str) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output == "-":
        print(text, end="")
    else:
        Path(output).write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--candidate", default="mapped")
    parser.add_argument("--output", default="-")
    parser.add_argument("--noninferiority-margin", type=float, default=0.10)
    parser.add_argument("--min-floor-retention", type=float, default=0.80)
    parser.add_argument("--min-first-token-agreement", type=float, default=0.80)
    parser.add_argument("--min-continuation-agreement", type=float, default=0.80)
    args = parser.parse_args(argv)

    cases = read_jsonl(args.cases)
    results = read_jsonl(args.results)
    scored = evaluate(cases, results)
    thresholds = AcceptanceThresholds(
        task_noninferiority_margin=args.noninferiority_margin,
        min_floor_normalized_retention=args.min_floor_retention,
        min_first_token_agreement=args.min_first_token_agreement,
        min_continuation_token_agreement=args.min_continuation_agreement,
    )
    acceptance = build_acceptance_report(
        scored,
        candidate_variant=args.candidate,
        thresholds=thresholds,
    )
    _write_json(acceptance, args.output)
    return 0 if acceptance["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
