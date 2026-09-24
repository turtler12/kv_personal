"""Deterministic aggregation for the subprompt-routing MVP benchmark.

The report deliberately treats cases, rather than timing repetitions, as the
independent experimental units.  Repetitions are averaged within a case before
paired quality intervals or latency speedups are computed.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from typing import Any


BASELINE_ARM = "native_cached"
CANDIDATE_ARMS = ("mapped", "adaptive")
MINIMUM_CASES = 40
MINIMUM_ACCURACY = 0.80
MINIMUM_QUALITY_DELTA = -0.05
MINIMUM_P50_SPEEDUP = 1.10
MINIMUM_P95_SPEEDUP = 1.00
MAXIMUM_NO_CONTEXT_ACCURACY = 0.20
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260923

_REQUIRED_FIELDS = {
    "case_id",
    "arm",
    "repeat",
    "quality",
    "total_ms",
    "ttft_ms",
    "generated_tokens",
    "estimated_flops",
    "peak_memory_bytes",
    "accepted",
    "fallback_count",
    "truncated",
    "answers",
}


def build_report(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate and aggregate benchmark rows into a JSON-serializable report.

    ``status`` is an MVP experiment status.  It is never a production-readiness
    determination.  A candidate is inconclusive when there are fewer than forty
    paired cases or another required observation is missing; otherwise any
    failed predeclared gate makes it fail.
    """

    validated = [_validate_row(row, index) for index, row in enumerate(rows)]
    _reject_duplicate_rows(validated)

    rows_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in validated:
        rows_by_arm[row["arm"]].append(row)

    case_means_by_arm = {
        arm: _case_means(arm_rows) for arm, arm_rows in rows_by_arm.items()
    }
    arm_reports = {
        arm: _aggregate_arm(rows_by_arm[arm], case_means_by_arm[arm])
        for arm in sorted(rows_by_arm)
    }

    comparisons: dict[str, dict[str, Any]] = {}
    for offset, candidate in enumerate(CANDIDATE_ARMS):
        name = f"{candidate}_vs_{BASELINE_ARM}"
        comparisons[name] = _build_comparison(
            baseline_arm=BASELINE_ARM,
            candidate_arm=candidate,
            rows_by_arm=rows_by_arm,
            case_means_by_arm=case_means_by_arm,
            seed=BOOTSTRAP_SEED + offset,
        )

    evaluated_statuses = [
        comparison["status"]
        for comparison in comparisons.values()
        if comparison["candidate_present"]
    ]
    if "pass" in evaluated_statuses:
        status = "pass"
    elif "fail" in evaluated_statuses:
        status = "fail"
    else:
        status = "inconclusive"

    return {
        "schema_version": "subprompt-routing-report/v1",
        "status": status,
        "qualification": "mvp_experiment_only",
        "production_ready": False,
        "row_count": len(validated),
        "unique_case_count": len({row["case_id"] for row in validated}),
        "arms": arm_reports,
        "comparisons": comparisons,
        "bootstrap": {
            "unit": "case",
            "confidence": 0.95,
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
        },
        "gate_definition": {
            "minimum_paired_cases": MINIMUM_CASES,
            "minimum_native_accuracy": MINIMUM_ACCURACY,
            "minimum_candidate_accuracy": MINIMUM_ACCURACY,
            "minimum_quality_delta_ci95_lower": MINIMUM_QUALITY_DELTA,
            "minimum_p50_speedup_ratio": MINIMUM_P50_SPEEDUP,
            "minimum_p95_speedup_ratio": MINIMUM_P95_SPEEDUP,
            "maximum_no_context_accuracy": MAXIMUM_NO_CONTEXT_ACCURACY,
            "maximum_unresolved_invalid_rows": 0,
        },
        "caveat": (
            "Passing these predeclared gates qualifies only this bounded MVP "
            "experiment; it is not production approval."
        ),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown account of :func:`build_report` output."""

    scope = report.get("benchmark_scope")
    closed_choice_only = bool(
        isinstance(scope, Mapping) and scope.get("task_modes") == ["closed_choice"]
    )
    title = (
        "# Subprompt Routing Closed-Choice Benchmark Report"
        if closed_choice_only
        else "# Subprompt Routing MVP Benchmark Report"
    )
    lines = [
        title,
        "",
        f"Status: **{str(report.get('status', 'inconclusive')).upper()}**",
        "",
    ]
    if isinstance(scope, Mapping):
        modes = ", ".join(str(value) for value in scope.get("task_modes", [])) or "unspecified"
        categories = ", ".join(str(value) for value in scope.get("categories", [])) or "unspecified"
        lines.extend(
            [
                "## Frozen benchmark scope",
                "",
                f"- Task mode: **{modes}**",
                f"- Categories: **{categories}**",
                f"- Suite: **{scope.get('suite') or 'unspecified'}**",
                f"- Device: **{scope.get('device') or 'unspecified'}**",
                f"- Transfer mode: **{scope.get('transfer') or 'unspecified'}**",
                f"- Checker mode: **{scope.get('checker_mode') or 'unspecified'}**",
            ]
        )
        choice_count = scope.get("choice_count")
        if choice_count:
            lines.append(
                "- Options per task: **"
                + ", ".join(str(value) for value in choice_count)
                + "**"
            )
        if closed_choice_only:
            lines.append(
                "- Interpretation: constrained single-label classification; "
                "this is not free-text generation evidence."
            )
        lines.append("")
    lines.extend(
        [
            str(
            report.get(
                "caveat",
                "This is an MVP experiment report and is not production approval.",
            )
            ),
            "",
            "## Arm aggregates",
            "",
        ]
    )
    arms = report.get("arms", {})
    if not isinstance(arms, Mapping) or not arms:
        lines.append("No benchmark rows were provided.")
    else:
        for arm, values in arms.items():
            if not isinstance(values, Mapping):
                continue
            lines.extend(
                [
                    f"### {arm}",
                    "",
                    f"- Cases: {values.get('unique_case_count', 0)}",
                    f"- Accuracy: {_format_number(values.get('accuracy'))}",
                    f"- Total latency p50 / p95: "
                    f"{_format_number(values.get('p50_total_ms'))} ms / "
                    f"{_format_number(values.get('p95_total_ms'))} ms",
                    f"- Accepted-answer correctness: "
                    f"{_format_number(values.get('accepted_correct_rate'))}",
                    f"- False accepts: {values.get('false_accept_count', 0)}",
                    f"- Unresolved invalid rows: "
                    f"{values.get('unresolved_invalid_count', 0)}",
                    f"- Retained truncations: {values.get('truncation_count', 0)}",
                    f"- Truncated independent checker references: "
                    f"{values.get('checker_reference_truncation_count', 'unavailable')}",
                    f"- Invalid independent checker reference formats: "
                    f"{values.get('checker_reference_format_incomplete_count', 'unavailable')}",
                    "",
                ]
            )

    lines.extend(["## Candidate comparisons", ""])
    comparisons = report.get("comparisons", {})
    if isinstance(comparisons, Mapping):
        for name, values in comparisons.items():
            if not isinstance(values, Mapping):
                continue
            quality = values.get("quality_delta", {})
            ci = quality.get("ci95") if isinstance(quality, Mapping) else None
            ci_text = "unavailable"
            if isinstance(ci, Sequence) and len(ci) == 2:
                ci_text = f"[{_format_number(ci[0])}, {_format_number(ci[1])}]"
            lines.extend(
                [
                    f"### {name}",
                    "",
                    f"- Status: **{str(values.get('status', 'inconclusive')).upper()}**",
                    f"- Paired cases: {values.get('paired_case_count', 0)}",
                    f"- Mean quality delta: "
                    f"{_format_number(quality.get('mean') if isinstance(quality, Mapping) else None)}",
                    f"- Quality delta 95% case-bootstrap interval: {ci_text}",
                    f"- p50 / p95 speedup: "
                    f"{_format_number(values.get('p50_speedup_ratio'))}x / "
                    f"{_format_number(values.get('p95_speedup_ratio'))}x",
                    f"- Mean paired-case speedup: "
                    f"{_format_number(values.get('mean_paired_speedup_ratio'))}x",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def render_report_markdown(report: Mapping[str, Any]) -> str:
    """Backward-readable name for callers that prefer an explicit renderer verb."""

    return render_markdown(report)


def _validate_row(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"row {index}: expected an object")
    missing = sorted(_REQUIRED_FIELDS - set(row))
    if missing:
        raise ValueError(f"row {index}: missing required fields: {', '.join(missing)}")

    case_id = _nonempty_string(row["case_id"], f"row {index}.case_id")
    arm = _nonempty_string(row["arm"], f"row {index}.arm")
    repeat = _integer(row["repeat"], f"row {index}.repeat", minimum=0)
    quality = _finite_number(row["quality"], f"row {index}.quality", minimum=0.0)
    if quality > 1.0:
        raise ValueError(f"row {index}.quality: must be at most 1")
    total_ms = _finite_number(row["total_ms"], f"row {index}.total_ms", minimum=0.0)
    ttft_ms = _finite_number(row["ttft_ms"], f"row {index}.ttft_ms", minimum=0.0)
    generated_tokens = _integer(
        row["generated_tokens"], f"row {index}.generated_tokens", minimum=0
    )
    estimated_flops = _finite_number(
        row["estimated_flops"], f"row {index}.estimated_flops", minimum=0.0
    )
    peak_memory_bytes = _finite_number(
        row["peak_memory_bytes"], f"row {index}.peak_memory_bytes", minimum=0.0
    )
    accepted = _boolean(row["accepted"], f"row {index}.accepted")
    fallback_count = _integer(
        row["fallback_count"], f"row {index}.fallback_count", minimum=0
    )
    truncated = _boolean(row["truncated"], f"row {index}.truncated")
    reference_metrics = {}
    for field in ("checker_reference_truncated", "checker_reference_format_incomplete"):
        if field in row:
            reference_metrics[field] = _boolean(row[field], f"row {index}.{field}")
    if "checker_evidence_call_count" in row:
        reference_metrics["checker_evidence_call_count"] = _integer(
            row["checker_evidence_call_count"], f"row {index}.checker_evidence_call_count", minimum=0)

    raw_answers = row["answers"]
    if not isinstance(raw_answers, list):
        raise ValueError(f"row {index}.answers: expected a list")
    answers: list[dict[str, Any]] = []
    for answer_index, answer in enumerate(raw_answers):
        if not isinstance(answer, Mapping):
            raise ValueError(
                f"row {index}.answers[{answer_index}]: expected an object"
            )
        for field in ("correct", "checker_pass", "text"):
            if field not in answer:
                raise ValueError(
                    f"row {index}.answers[{answer_index}]: missing {field}"
                )
        answers.append(
            {
                "correct": _boolean(
                    answer["correct"],
                    f"row {index}.answers[{answer_index}].correct",
                ),
                "checker_pass": _boolean(
                    answer["checker_pass"],
                    f"row {index}.answers[{answer_index}].checker_pass",
                ),
                "text": _string(
                    answer["text"], f"row {index}.answers[{answer_index}].text"
                ),
            }
        )

    return {
        "case_id": case_id,
        "arm": arm,
        "repeat": repeat,
        "quality": quality,
        "total_ms": total_ms,
        "ttft_ms": ttft_ms,
        "generated_tokens": generated_tokens,
        "estimated_flops": estimated_flops,
        "peak_memory_bytes": peak_memory_bytes,
        "accepted": accepted,
        "fallback_count": fallback_count,
        "truncated": truncated,
        "answers": answers,
        **reference_metrics,
    }


def _reject_duplicate_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    seen: set[tuple[str, str, int]] = set()
    for row in rows:
        identity = (str(row["case_id"]), str(row["arm"]), int(row["repeat"]))
        if identity in seen:
            raise ValueError(
                "duplicate benchmark row for "
                f"case_id={identity[0]!r}, arm={identity[1]!r}, repeat={identity[2]}"
            )
        seen.add(identity)


def _case_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(row)
    result: dict[str, dict[str, float]] = {}
    for case_id, case_rows in grouped.items():
        result[case_id] = {
            "quality": statistics.fmean(float(row["quality"]) for row in case_rows),
            "total_ms": statistics.fmean(float(row["total_ms"]) for row in case_rows),
            "ttft_ms": statistics.fmean(float(row["ttft_ms"]) for row in case_rows),
            "generated_tokens": statistics.fmean(
                float(row["generated_tokens"]) for row in case_rows
            ),
            "estimated_flops": statistics.fmean(
                float(row["estimated_flops"]) for row in case_rows
            ),
            "peak_memory_bytes": statistics.fmean(
                float(row["peak_memory_bytes"]) for row in case_rows
            ),
            "accepted": statistics.fmean(
                float(bool(row["accepted"])) for row in case_rows
            ),
        }
    return result


def _aggregate_arm(
    rows: Sequence[Mapping[str, Any]], case_means: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    total_ms = [values["total_ms"] for values in case_means.values()]
    ttft_ms = [values["ttft_ms"] for values in case_means.values()]
    accepted_answers = [
        answer
        for row in rows
        for answer in row["answers"]
        if answer["checker_pass"]
    ]
    correct_accepted = sum(bool(answer["correct"]) for answer in accepted_answers)
    false_accepts = sum(not bool(answer["correct"]) for answer in accepted_answers)
    unresolved_rows = [row for row in rows if not _row_resolved_valid(row)]

    p50_total = _percentile(total_ms, 0.50)
    p95_total = _percentile(total_ms, 0.95)
    p50_ttft = _percentile(ttft_ms, 0.50)
    p95_ttft = _percentile(ttft_ms, 0.95)
    truncation_count = sum(bool(row["truncated"]) for row in rows)
    return {
        "row_count": len(rows),
        "unique_case_count": len(case_means),
        "accuracy": _mean(values["quality"] for values in case_means.values()),
        "accepted_rate": _mean(values["accepted"] for values in case_means.values()),
        "accepted_correct_rate": (
            correct_accepted / len(accepted_answers) if accepted_answers else None
        ),
        "accepted_answer_count": len(accepted_answers),
        "correct_accepted_answer_count": correct_accepted,
        "false_accept_count": false_accepts,
        "unresolved_invalid_count": len(unresolved_rows),
        "unresolved_invalid_case_count": len(
            {str(row["case_id"]) for row in unresolved_rows}
        ),
        "p50_total_ms": p50_total,
        "p95_total_ms": p95_total,
        "p50_ms": p50_total,
        "p95_ms": p95_total,
        "latency_ms": {"p50": p50_total, "p95": p95_total},
        "p50_ttft_ms": p50_ttft,
        "p95_ttft_ms": p95_ttft,
        "ttft_ms": {"p50": p50_ttft, "p95": p95_ttft},
        "mean_estimated_flops": _mean(
            values["estimated_flops"] for values in case_means.values()
        ),
        "mean_peak_memory_bytes": _mean(
            values["peak_memory_bytes"] for values in case_means.values()
        ),
        "mean_generated_tokens": _mean(
            values["generated_tokens"] for values in case_means.values()
        ),
        "fallback_count": sum(int(row["fallback_count"]) for row in rows),
        "truncation_count": truncation_count,
        "retained_truncation_count": truncation_count,
        "checker_reference_truncation_count": (
            sum(bool(row["checker_reference_truncated"]) for row in rows)
            if all("checker_reference_truncated" in row for row in rows) else None),
        "checker_reference_format_incomplete_count": (
            sum(bool(row["checker_reference_format_incomplete"]) for row in rows)
            if all("checker_reference_format_incomplete" in row for row in rows) else None),
        "checker_evidence_call_count": (
            sum(int(row["checker_evidence_call_count"]) for row in rows)
            if all("checker_evidence_call_count" in row for row in rows) else None),
    }


def _build_comparison(
    *,
    baseline_arm: str,
    candidate_arm: str,
    rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    case_means_by_arm: Mapping[str, Mapping[str, Mapping[str, float]]],
    seed: int,
) -> dict[str, Any]:
    baseline_present = baseline_arm in case_means_by_arm
    candidate_present = candidate_arm in case_means_by_arm
    baseline = case_means_by_arm.get(baseline_arm, {})
    candidate = case_means_by_arm.get(candidate_arm, {})
    paired_ids = sorted(set(baseline) & set(candidate))

    quality_deltas = [
        candidate[case_id]["quality"] - baseline[case_id]["quality"]
        for case_id in paired_ids
    ]
    native_latency = [baseline[case_id]["total_ms"] for case_id in paired_ids]
    candidate_latency = [candidate[case_id]["total_ms"] for case_id in paired_ids]
    paired_speedups = [
        speedup
        for native, attempted in zip(native_latency, candidate_latency, strict=True)
        if (speedup := _ratio(native, attempted)) is not None
    ]
    p50_speedup = _ratio(
        _percentile(native_latency, 0.50), _percentile(candidate_latency, 0.50)
    )
    p95_speedup = _ratio(
        _percentile(native_latency, 0.95), _percentile(candidate_latency, 0.95)
    )
    mean_paired_speedup = _mean(paired_speedups)

    quality_ci = _bootstrap_mean_interval(
        quality_deltas, seed=seed, resamples=BOOTSTRAP_RESAMPLES
    )
    baseline_accuracy = _mean(baseline[case_id]["quality"] for case_id in paired_ids)
    candidate_accuracy = _mean(candidate[case_id]["quality"] for case_id in paired_ids)

    candidate_rows = [
        row
        for row in rows_by_arm.get(candidate_arm, ())
        if row["case_id"] in paired_ids
    ]
    unresolved_count = sum(not _row_resolved_valid(row) for row in candidate_rows)

    no_context_present = "no_context" in case_means_by_arm
    no_context = case_means_by_arm.get("no_context", {})
    no_context_ids = [case_id for case_id in paired_ids if case_id in no_context]
    no_context_accuracy = _mean(
        no_context[case_id]["quality"] for case_id in no_context_ids
    )
    no_context_complete = not no_context_present or len(no_context_ids) == len(paired_ids)

    gates = {
        "minimum_paired_cases": _gate(len(paired_ids), MINIMUM_CASES, ">="),
        "native_accuracy": _gate(baseline_accuracy, MINIMUM_ACCURACY, ">="),
        "candidate_accuracy": _gate(candidate_accuracy, MINIMUM_ACCURACY, ">="),
        "quality_delta_ci95_lower": _gate(
            quality_ci[0] if quality_ci is not None else None,
            MINIMUM_QUALITY_DELTA,
            ">=",
        ),
        "p50_speedup_ratio": _gate(p50_speedup, MINIMUM_P50_SPEEDUP, ">="),
        "p95_speedup_ratio": _gate(p95_speedup, MINIMUM_P95_SPEEDUP, ">="),
        "no_context_floor": {
            **_gate(no_context_accuracy, MAXIMUM_NO_CONTEXT_ACCURACY, "<="),
            "required": no_context_present,
            "passed": (
                True
                if not no_context_present
                else bool(
                    no_context_complete
                    and no_context_accuracy is not None
                    and no_context_accuracy <= MAXIMUM_NO_CONTEXT_ACCURACY
                )
            ),
            "coverage_complete": no_context_complete,
            "paired_case_count": len(no_context_ids),
        },
        "zero_unresolved_invalid": _gate(unresolved_count, 0, "<="),
    }

    missing_required_data = (
        not baseline_present
        or not candidate_present
        or len(paired_ids) < MINIMUM_CASES
        or quality_ci is None
        or p50_speedup is None
        or p95_speedup is None
        or len(paired_speedups) != len(paired_ids)
        or (no_context_present and not no_context_complete)
    )
    if missing_required_data:
        status = "inconclusive"
    elif all(bool(gate["passed"]) for gate in gates.values()):
        status = "pass"
    else:
        status = "fail"

    return {
        "baseline_arm": baseline_arm,
        "candidate_arm": candidate_arm,
        "baseline_present": baseline_present,
        "candidate_present": candidate_present,
        "status": status,
        "paired_case_count": len(paired_ids),
        "unpaired_baseline_case_count": len(set(baseline) - set(candidate)),
        "unpaired_candidate_case_count": len(set(candidate) - set(baseline)),
        "native_accuracy": baseline_accuracy,
        "candidate_accuracy": candidate_accuracy,
        "quality_delta": {
            "mean": _mean(quality_deltas),
            "ci95": list(quality_ci) if quality_ci is not None else None,
            "bootstrap_unit": "case",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": seed,
        },
        "p50_speedup_ratio": p50_speedup,
        "p95_speedup_ratio": p95_speedup,
        "mean_paired_speedup_ratio": mean_paired_speedup,
        "mean_paired_total_ms_delta": _mean(
            attempted - native
            for native, attempted in zip(native_latency, candidate_latency, strict=True)
        ),
        "unresolved_invalid_count": unresolved_count,
        "no_context_accuracy": no_context_accuracy,
        "gates": gates,
    }


def _row_resolved_valid(row: Mapping[str, Any]) -> bool:
    answers = row["answers"]
    if not row["accepted"] or not answers:
        return False
    final = answers[-1]
    if not (final["correct"] and final["checker_pass"]):
        return False
    return not any(answer["checker_pass"] and not answer["correct"] for answer in answers)


def _bootstrap_mean_interval(
    values: Sequence[float], *, seed: int, resamples: int
) -> tuple[float, float] | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = random.Random(seed)
    size = len(values)
    sampled_means = [
        statistics.fmean(values[rng.randrange(size)] for _ in range(size))
        for _ in range(resamples)
    ]
    sampled_means.sort()
    lower = _percentile(sampled_means, 0.025)
    upper = _percentile(sampled_means, 0.975)
    assert lower is not None and upper is not None
    return lower, upper


def _gate(value: int | float | None, threshold: int | float, operator: str) -> dict[str, Any]:
    if operator == ">=":
        passed = value is not None and value >= threshold
    elif operator == "<=":
        passed = value is not None and value <= threshold
    else:  # pragma: no cover - internal programming error
        raise ValueError(f"unsupported gate operator: {operator}")
    return {
        "value": value,
        "operator": operator,
        "threshold": threshold,
        "passed": bool(passed),
    }


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else None


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    if denominator == 0.0:
        return None
    return numerator / denominator


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected a non-empty string")
    return value


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected a string")
    return value


def _integer(value: Any, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field}: expected an integer >= {minimum}")
    return value


def _finite_number(value: Any, field: str, *, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field}: expected a finite number")
    converted = float(value)
    if not math.isfinite(converted) or converted < minimum:
        raise ValueError(f"{field}: expected a finite number >= {minimum}")
    return converted


def _boolean(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field}: expected a boolean")
    return value


def _format_number(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, Real):
        return f"{float(value):.4g}"
    return str(value)
