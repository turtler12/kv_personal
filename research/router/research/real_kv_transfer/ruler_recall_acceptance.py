"""Strict acceptance verdict for the frozen long-context RULER recall stage.

The evaluator in :mod:`ruler_recall` computes descriptive scores. This module
turns those scores into a fail-closed staged verdict using paired prompt-level
non-inferiority, validity controls, critical task-by-length slices, hallucination,
and truncation gates.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .functional_benchmark import paired_bootstrap_interval
from .ruler_recall import EVAL_SCHEMA, atomic_write_json, evaluate, read_jsonl

ACCEPTANCE_SCHEMA = "kv-transfer-ruler-recall-acceptance/v1"
Category = Literal["validity", "recall", "fidelity"]


@dataclass(frozen=True, slots=True)
class RulerAcceptanceThresholds:
    """Pre-registered pilot thresholds. Change them before reading test results."""

    min_samples_per_task_context_cell: int = 50
    expected_tasks: tuple[str, ...] = (
        "niah_single_2",
        "niah_multikey_1",
        "niah_multivalue",
        "niah_multiquery",
    )
    expected_context_lengths: tuple[int, ...] = (4096, 8192, 16384)
    min_native_f1: float = 0.80
    max_no_context_f1: float = 0.10
    max_shuffled_cache_f1: float = 0.20
    aggregate_noninferiority_margin: float = 0.05
    critical_cell_noninferiority_margin: float = 0.10
    min_floor_normalized_retention: float = 0.90
    min_direct_f1_delta: float = 0.0
    max_truncation_rate: float = 0.01
    max_hallucinated_atoms_per_example_delta: float = 0.01
    require_fidelity_metrics: bool = True

    def __post_init__(self) -> None:
        if self.min_samples_per_task_context_cell <= 0:
            raise ValueError("min_samples_per_task_context_cell must be positive")
        if not self.expected_tasks or any(not task for task in self.expected_tasks):
            raise ValueError("expected_tasks must contain non-empty task names")
        if not self.expected_context_lengths or any(
            length <= 0 for length in self.expected_context_lengths
        ):
            raise ValueError("expected_context_lengths must contain positive lengths")
        bounded = (
            "min_native_f1",
            "max_no_context_f1",
            "max_shuffled_cache_f1",
            "aggregate_noninferiority_margin",
            "critical_cell_noninferiority_margin",
            "min_floor_normalized_retention",
            "max_truncation_rate",
        )
        for name in bounded:
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        for name in (
            "min_direct_f1_delta",
            "max_hallucinated_atoms_per_example_delta",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")


@dataclass(frozen=True, slots=True)
class RulerAcceptanceCheck:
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
) -> RulerAcceptanceCheck:
    return RulerAcceptanceCheck(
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


def _rows_by_variant(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    aggregates = report.get("aggregates")
    rows = aggregates.get("variant") if isinstance(aggregates, Mapping) else None
    if not isinstance(rows, list):
        raise ValueError("RULER report is missing variant aggregates")
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("variant"), str):
            output[str(row["variant"])] = row
    return output


def _native_relative_by_variant(
    report: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    rows = report.get("native_relative")
    if not isinstance(rows, list):
        raise ValueError("RULER report is missing native-relative summaries")
    return {
        str(row["variant"]): row
        for row in rows
        if isinstance(row, Mapping) and isinstance(row.get("variant"), str)
    }


def _critical_cell_summaries(
    per_example: Sequence[Mapping[str, Any]], candidate_variant: str
) -> list[dict[str, Any]]:
    native_by_case = {
        str(row["case_id"]): row
        for row in per_example
        if row.get("variant") == "target_native"
    }
    grouped: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for row in per_example:
        if row.get("variant") != candidate_variant:
            continue
        native = native_by_case.get(str(row.get("case_id")))
        if native is None:
            continue
        task = row.get("task")
        context_length = row.get("context_length")
        candidate_f1 = _number(row.get("f1"))
        native_f1 = _number(native.get("f1"))
        if (
            isinstance(task, str)
            and isinstance(context_length, int)
            and candidate_f1 is not None
            and native_f1 is not None
        ):
            grouped[(task, context_length)].append((candidate_f1, native_f1))

    summaries: list[dict[str, Any]] = []
    for (task, context_length), pairs in sorted(grouped.items()):
        candidate = [pair[0] for pair in pairs]
        native = [pair[1] for pair in pairs]
        summaries.append(
            {
                "task": task,
                "context_length": context_length,
                "n": len(pairs),
                "candidate_f1": sum(candidate) / len(candidate),
                "native_f1": sum(native) / len(native),
                "delta": sum(left - right for left, right in pairs) / len(pairs),
                "paired_delta_bootstrap_95ci": paired_bootstrap_interval(
                    candidate, native
                ),
            }
        )
    return summaries


def build_ruler_acceptance_report(
    report: Mapping[str, Any],
    *,
    candidate_variant: str = "mapped",
    thresholds: RulerAcceptanceThresholds | None = None,
) -> dict[str, Any]:
    """Build a fail-closed RULER pilot verdict from an evaluation report."""

    if not candidate_variant or candidate_variant in {
        "target_native",
        "direct",
        "no_context",
        "shuffled_cache",
    }:
        raise ValueError("candidate_variant must name a distinct candidate arm")
    limits = thresholds or RulerAcceptanceThresholds()
    variants = _rows_by_variant(report)
    relative = _native_relative_by_variant(report)
    per_example_raw = report.get("per_example")
    validity = report.get("validity")
    if not isinstance(per_example_raw, list) or not isinstance(validity, Mapping):
        raise ValueError("input is not a RULER evaluation report")
    per_example = [row for row in per_example_raw if isinstance(row, Mapping)]

    required = (
        "target_native",
        "direct",
        "no_context",
        "shuffled_cache",
        candidate_variant,
    )
    missing_variants = [variant for variant in required if variant not in variants]
    if missing_variants:
        raise ValueError(
            f"RULER report is missing variants: {', '.join(missing_variants)}"
        )
    candidate_relative = relative.get(candidate_variant)
    if not isinstance(candidate_relative, Mapping):
        raise ValueError(
            f"RULER report is missing native-relative data for {candidate_variant}"
        )

    checks: list[RulerAcceptanceCheck] = []
    checks.append(
        _check(
            "validity",
            "evaluation_schema",
            report.get("schema_version"),
            EVAL_SCHEMA,
            report.get("schema_version") == EVAL_SCHEMA,
        )
    )
    missing_rows = validity.get("missing_required_rows")
    token_hash_mismatches = validity.get("token_hash_mismatches")
    checks.extend(
        (
            _check(
                "validity",
                "complete_required_arms",
                missing_rows,
                "no missing required rows",
                isinstance(missing_rows, list) and not missing_rows,
            ),
            _check(
                "validity",
                "canonical_token_hashes",
                token_hash_mismatches,
                "0 mismatches",
                token_hash_mismatches == 0,
            ),
        )
    )

    native = variants["target_native"]
    no_context = variants["no_context"]
    shuffled = variants["shuffled_cache"]
    candidate = variants[candidate_variant]
    direct = variants["direct"]
    native_f1 = _number(native.get("f1"))
    no_context_f1 = _number(no_context.get("f1"))
    shuffled_f1 = _number(shuffled.get("f1"))
    checks.extend(
        (
            _check(
                "validity",
                "native_recall_suitability",
                native_f1,
                f">= {limits.min_native_f1}",
                native_f1 is not None and native_f1 >= limits.min_native_f1,
            ),
            _check(
                "validity",
                "no_context_floor",
                no_context_f1,
                f"<= {limits.max_no_context_f1}",
                no_context_f1 is not None and no_context_f1 <= limits.max_no_context_f1,
            ),
            _check(
                "validity",
                "shuffled_cache_negative_control",
                shuffled_f1,
                f"<= {limits.max_shuffled_cache_f1}",
                shuffled_f1 is not None and shuffled_f1 <= limits.max_shuffled_cache_f1,
                "A high shuffled-cache score means the recall task does not isolate cache position/content.",
            ),
        )
    )

    candidate_rows = [
        row for row in per_example if row.get("variant") == candidate_variant
    ]
    native_rows = [row for row in per_example if row.get("variant") == "target_native"]
    expected_count = int(native.get("count", 0))
    checks.append(
        _check(
            "validity",
            "complete_candidate_pairs",
            {"candidate": len(candidate_rows), "native": len(native_rows)},
            f"both == {expected_count}",
            len(candidate_rows) == len(native_rows) == expected_count
            and expected_count > 0,
        )
    )

    candidate_truncation = _number(candidate.get("generation_truncation_rate"))
    native_truncation = _number(native.get("generation_truncation_rate"))
    checks.extend(
        (
            _check(
                "validity",
                "native_truncation_rate",
                native_truncation,
                f"<= {limits.max_truncation_rate}",
                native_truncation is not None
                and native_truncation <= limits.max_truncation_rate,
            ),
            _check(
                "validity",
                "candidate_truncation_rate",
                candidate_truncation,
                f"<= {limits.max_truncation_rate}",
                candidate_truncation is not None
                and candidate_truncation <= limits.max_truncation_rate,
            ),
        )
    )

    fidelity_fields = (
        "kl32",
        "first_token_kl",
        "first_token_top1_agreement",
        "continuation_token_agreement",
    )
    fidelity_coverage = {
        field: sum(_number(row.get(field)) is not None for row in candidate_rows)
        for field in fidelity_fields
    }
    checks.append(
        _check(
            "validity",
            "complete_same_item_fidelity_metrics",
            fidelity_coverage,
            f"{expected_count} observations per metric",
            (not limits.require_fidelity_metrics)
            or all(count == expected_count for count in fidelity_coverage.values()),
            "Same-item KL and behavior metrics calibrate whether diagnostics predict task failure.",
        )
    )

    aggregate_ci = candidate_relative.get("paired_f1_delta_bootstrap_95ci")
    aggregate_lower = (
        _number(aggregate_ci[0])
        if isinstance(aggregate_ci, list) and len(aggregate_ci) == 2
        else None
    )
    checks.append(
        _check(
            "recall",
            "aggregate_f1_noninferiority",
            {"delta": candidate_relative.get("native_delta"), "ci95": aggregate_ci},
            f"95% lower bound >= -{limits.aggregate_noninferiority_margin}",
            aggregate_lower is not None
            and aggregate_lower >= -limits.aggregate_noninferiority_margin,
        )
    )
    floor_retention = _number(candidate_relative.get("floor_normalized_retention"))
    checks.append(
        _check(
            "recall",
            "floor_normalized_f1_retention",
            floor_retention,
            f">= {limits.min_floor_normalized_retention}",
            floor_retention is not None
            and floor_retention >= limits.min_floor_normalized_retention,
        )
    )

    cells = _critical_cell_summaries(per_example, candidate_variant)
    observed_cell_keys = {
        (str(cell["task"]), int(cell["context_length"])) for cell in cells
    }
    expected_cell_keys = {
        (task, context_length)
        for task in limits.expected_tasks
        for context_length in limits.expected_context_lengths
    }
    missing_cells = sorted(expected_cell_keys - observed_cell_keys)
    unexpected_cells = sorted(observed_cell_keys - expected_cell_keys)
    cell_sample_sizes_pass = observed_cell_keys == expected_cell_keys and all(
        int(cell["n"]) >= limits.min_samples_per_task_context_cell for cell in cells
    )
    checks.append(
        _check(
            "validity",
            "task_context_cell_sample_sizes",
            {
                "cells": [
                    {
                        "task": cell["task"],
                        "context_length": cell["context_length"],
                        "n": cell["n"],
                    }
                    for cell in cells
                ],
                "missing_cells": missing_cells,
                "unexpected_cells": unexpected_cells,
            },
            (
                f"exactly {len(expected_cell_keys)} frozen cells and >= "
                f"{limits.min_samples_per_task_context_cell} examples per cell"
            ),
            cell_sample_sizes_pass,
        )
    )
    failing_cells = []
    for cell in cells:
        interval = cell["paired_delta_bootstrap_95ci"]
        lower = (
            _number(interval[0]) if isinstance(interval, list) and interval else None
        )
        if lower is None or lower < -limits.critical_cell_noninferiority_margin:
            failing_cells.append(cell)
    checks.append(
        _check(
            "recall",
            "critical_task_context_noninferiority",
            {"cells": cells, "failing_cells": failing_cells},
            f"every cell 95% lower bound >= -{limits.critical_cell_noninferiority_margin}",
            bool(cells) and not failing_cells,
            "Aggregate quality must not hide a long-context or task-specific collapse.",
        )
    )

    candidate_f1 = _number(candidate.get("f1"))
    direct_f1 = _number(direct.get("f1"))
    direct_delta = (
        candidate_f1 - direct_f1
        if candidate_f1 is not None and direct_f1 is not None
        else None
    )
    checks.append(
        _check(
            "recall",
            "not_worse_than_direct_transfer",
            direct_delta,
            f">= {limits.min_direct_f1_delta}",
            direct_delta is not None and direct_delta >= limits.min_direct_f1_delta,
        )
    )

    candidate_hallucinations = _number(candidate.get("hallucinated_count"))
    native_hallucinations = _number(native.get("hallucinated_count"))
    hallucination_delta = (
        (candidate_hallucinations - native_hallucinations) / expected_count
        if candidate_hallucinations is not None
        and native_hallucinations is not None
        and expected_count > 0
        else None
    )
    checks.append(
        _check(
            "recall",
            "hallucinated_atoms_per_example_delta",
            hallucination_delta,
            f"<= {limits.max_hallucinated_atoms_per_example_delta}",
            hallucination_delta is not None
            and hallucination_delta <= limits.max_hallucinated_atoms_per_example_delta,
        )
    )

    failed_categories = {check.category for check in checks if not check.passed}
    if "validity" in failed_categories:
        outcome = "invalid_experiment"
    elif failed_categories:
        outcome = "reject"
    else:
        outcome = "pass_ruler_pilot"
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "outcome": outcome,
        "passed": outcome == "pass_ruler_pilot",
        "scope": "ruler_recall_pilot",
        "candidate_variant": candidate_variant,
        "thresholds": asdict(limits),
        "checks": [check.to_dict() for check in checks],
        "next_stage": (
            "Confirm retained task-length cells with at least 200 examples each, then run a held-out downstream benchmark."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--candidate", default="mapped")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noninferiority-margin", type=float, default=0.05)
    parser.add_argument("--critical-cell-margin", type=float, default=0.10)
    parser.add_argument("--min-cell-samples", type=int, default=50)
    args = parser.parse_args(argv)

    report = evaluate(read_jsonl(args.cases), read_jsonl(args.results))
    thresholds = RulerAcceptanceThresholds(
        min_samples_per_task_context_cell=args.min_cell_samples,
        aggregate_noninferiority_margin=args.noninferiority_margin,
        critical_cell_noninferiority_margin=args.critical_cell_margin,
    )
    verdict = build_ruler_acceptance_report(
        report,
        candidate_variant=args.candidate,
        thresholds=thresholds,
    )
    atomic_write_json(args.output, verdict)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
