"""Pure, prospective gate arithmetic for the frozen selected-layer comparison.

Execution and physical acceptance are prerequisites. This module reads no artifacts and
never changes the five terminal flags.
"""
from __future__ import annotations

import math
from statistics import fmean
from typing import Any, Mapping, Sequence

CANDIDATES = ("normalized_depth", "primary_monotone")
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "within_bucket_wrong_source", "seeded_untrained")
GATES = {
    "required_native_parity_passes": 32,
    "minimum_paired_kl_improvements": 24,
    "minimum_mean_kl_gain": 0.10,
    "maximum_mean_mapped_nll_delta": 0.10,
    "minimum_cases_beating_all_controls": 31,
    "maximum_large_nll_degradations": 3,
    "large_nll_degradation_threshold": 0.10,
}
ABSOLUTE = {"maximum_mean_native_reference_kl": 0.02, "maximum_mean_mapped_nll_delta": 0.02}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class ComparisonError(ValueError):
    pass


def finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)


def validate(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    if set(rows) != set(CANDIDATES):
        raise ComparisonError("candidate inventory changed")
    order: list[str] | None = None
    for label in CANDIDATES:
        values = rows[label]
        ids = [str(row.get("case_id")) for row in values]
        if len(values) != 64 or len(set(ids)) != 64:
            raise ComparisonError("expected 64 unique frozen DEV cases")
        if order is None:
            order = ids
        elif ids != order:
            raise ComparisonError("candidate case order changed")
        if any(sum(row.get("bucket") == bucket for row in values) != 32 for bucket in BUCKETS):
            raise ComparisonError("bucket inventory changed")
        for row in values:
            parity = row.get("parity", {})
            if type(parity.get("passed")) is not bool:
                raise ComparisonError("native parity schema changed")
            for arm in ("native_cached", "mapped_correct_source", *CONTROLS):
                item = row.get("arms", {}).get(arm, {})
                kl = finite(item.get("kl"), f"{arm} KL")
                finite(item.get("nll_delta"), f"{arm} NLL")
                if kl < -1e-5:
                    raise ComparisonError("KL below frozen roundoff tolerance")


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    validate(rows)
    buckets: dict[str, Any] = {}
    relative_all = True
    absolute_all = True
    for bucket in BUCKETS:
        baseline = [row for row in rows["normalized_depth"] if row["bucket"] == bucket]
        candidate = [row for row in rows["primary_monotone"] if row["bucket"] == bucket]
        if [row["case_id"] for row in baseline] != [row["case_id"] for row in candidate]:
            raise ComparisonError("paired bucket order changed")
        kl_gain = [
            finite(old["arms"]["mapped_correct_source"]["kl"], "baseline KL")
            - finite(new["arms"]["mapped_correct_source"]["kl"], "candidate KL")
            for old, new in zip(baseline, candidate, strict=True)
        ]
        nll_degradation = [
            finite(new["arms"]["mapped_correct_source"]["nll_delta"], "candidate NLL")
            - finite(old["arms"]["mapped_correct_source"]["nll_delta"], "baseline NLL")
            for old, new in zip(baseline, candidate, strict=True)
        ]
        controls = sum(
            all(
                finite(row["arms"][control][metric], "control")
                > finite(row["arms"]["mapped_correct_source"][metric], "mapped")
                for control in CONTROLS
                for metric in ("kl", "nll_delta")
            )
            for row in candidate
        )
        metrics: dict[str, Any] = {}
        for label, values in (("normalized_depth", baseline), ("primary_monotone", candidate)):
            metrics[label] = {
                "mean_mapped_native_kl": fmean(finite(row["arms"]["mapped_correct_source"]["kl"], "KL") for row in values),
                "mean_mapped_nll_delta": fmean(finite(row["arms"]["mapped_correct_source"]["nll_delta"], "NLL") for row in values),
                "mean_native_cached_kl": fmean(finite(row["arms"]["native_cached"]["kl"], "native KL") for row in values),
                "native_parity_passes": sum(row["parity"]["passed"] is True for row in values),
            }
        relative = {
            "native_parity": all(metrics[label]["native_parity_passes"] == 32 for label in CANDIDATES),
            "paired_kl_improvements": sum(value > 0 for value in kl_gain) >= 24,
            "mean_kl_gain": fmean(kl_gain) >= 0.10,
            "mean_mapped_nll_delta": metrics["primary_monotone"]["mean_mapped_nll_delta"] <= 0.10,
            "beats_all_source_controls": controls >= 31,
            "large_nll_degradations": sum(value > 0.10 for value in nll_degradation) <= 3,
        }
        absolute = {
            "mean_native_reference_kl": metrics["primary_monotone"]["mean_mapped_native_kl"] <= 0.02,
            "mean_mapped_nll_delta": metrics["primary_monotone"]["mean_mapped_nll_delta"] <= 0.02,
        }
        relative_passed = all(relative.values())
        absolute_passed = all(absolute.values())
        relative_all &= relative_passed
        absolute_all &= absolute_passed
        buckets[bucket] = {
            "candidates": metrics,
            "mean_kl_gain": fmean(kl_gain),
            "paired_kl_improvements": sum(value > 0 for value in kl_gain),
            "mean_nll_degradation": fmean(nll_degradation),
            "large_nll_degradations": sum(value > 0.10 for value in nll_degradation),
            "cases_beating_all_controls": controls,
            "relative_gates": relative,
            "relative_gates_passed": relative_passed,
            "absolute_targets": absolute,
            "absolute_targets_passed": absolute_passed,
        }
    classification = (
        "PRIMARY_MONOTONE_ABSOLUTE_EVIDENCE_SUPPORTED"
        if relative_all and absolute_all
        else "PRIMARY_MONOTONE_RELATIVE_EVIDENCE_ONLY"
        if relative_all
        else "PRIMARY_MONOTONE_MAPPING_HYPOTHESIS_NOT_SUPPORTED"
    )
    return {
        "schema": "olmo-granite-selected-layer-comparison-gate-summary/v1",
        "baseline": "normalized_depth",
        "candidate": "primary_monotone",
        "classification": classification,
        "relative_gates": GATES,
        "absolute_targets": ABSOLUTE,
        "all_relative_gates_passed": relative_all,
        "absolute_evidence_conjunction_passed": relative_all and absolute_all,
        "buckets": buckets,
        "execution_acceptance_required": True,
        **FLAGS,
    }
