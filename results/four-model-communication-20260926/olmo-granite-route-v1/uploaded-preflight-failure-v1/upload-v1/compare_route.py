"""Pure route gate computation; execution/provenance validity is a prerequisite."""

from __future__ import annotations
import math
from statistics import fmean
from typing import Any, Mapping, Sequence

SOURCE_COMPARATOR_SHA256 = "bc8470bc77d712fc70ec6549935eeb6f99045071bf0afea4bf23b2b03d803a85"
CANDIDATES = ("initialized_start", "endpoint")
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "within_bucket_wrong_source", "seeded_untrained")
GATES = {"minimum_mean_kl_gain": .10, "minimum_paired_kl_improvements": 20,
         "maximum_mean_nll_degradation": .05, "maximum_large_nll_degradations": 8,
         "large_nll_degradation_threshold": .10, "minimum_cases_beating_all_controls": 20,
         "required_native_parity_passes": 32}
NON_QUALIFYING = {"quality_certified": False, "qualification_allowed": False,
                  "route_qualified": False, "winner_selected": False, "promotion_allowed": False}

class ComparisonError(ValueError):
    pass

def _finite(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)

def summarize_pair(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], baseline: str
) -> dict[str, Any]:
    buckets = {}
    all_pass = True
    all_kl_pass = True
    all_nll_pass = True
    for bucket in BUCKETS:
        values = {
            name: [r for r in rows[name] if r["bucket"] == bucket]
            for name in CANDIDATES
        }
        start = values[baseline]
        end = values["endpoint"]
        if (
            len(start) != 32
            or len(end) != 32
            or [r["case_id"] for r in start] != [r["case_id"] for r in end]
        ):
            raise ComparisonError("paired DEV bucket inventory changed")
        metrics = {}
        for name, items in values.items():
            metrics[name] = {
                "mean_mapped_native_kl": fmean(
                    _finite(r["arms"]["mapped_correct_source"]["kl"], "KL")
                    for r in items
                ),
                "mean_mapped_nll_delta": fmean(
                    _finite(r["arms"]["mapped_correct_source"]["nll_delta"], "NLL")
                    for r in items
                ),
                "native_parity_passes": sum(r["parity"]["passed"] for r in items),
            }
        kg = [
            a["arms"]["mapped_correct_source"]["kl"]
            - b["arms"]["mapped_correct_source"]["kl"]
            for a, b in zip(start, end, strict=True)
        ]
        nd = [
            b["arms"]["mapped_correct_source"]["nll_delta"]
            - a["arms"]["mapped_correct_source"]["nll_delta"]
            for a, b in zip(start, end, strict=True)
        ]
        controls = sum(
            all(
                _finite(r["arms"][c][m], "control")
                > r["arms"]["mapped_correct_source"][m]
                for c in CONTROLS
                for m in ("kl", "nll_delta")
            )
            for r in end
        )
        gates = {
            "mean_kl_gain": fmean(kg) >= 0.10,
            "paired_kl_improvements": sum(x > 0 for x in kg) >= 20,
            "mean_nll_preservation": fmean(nd) <= 0.05,
            "large_nll_degradations": sum(x > 0.10 for x in nd) <= 8,
            "beats_all_source_controls": controls >= 20,
            "native_parity": all(
                metrics[name]["native_parity_passes"] == 32
                for name in (baseline, "endpoint")
            ),
        }
        passed = all(gates.values())
        all_pass &= passed
        all_kl_pass &= gates["mean_kl_gain"] and gates["paired_kl_improvements"]
        all_nll_pass &= (
            gates["mean_nll_preservation"] and gates["large_nll_degradations"]
        )
        buckets[bucket] = {
            "candidates": metrics,
            "mean_kl_gain": fmean(kg),
            "paired_kl_improvements": sum(x > 0 for x in kg),
            "mean_nll_degradation": fmean(nd),
            "large_nll_degradations": sum(x > 0.10 for x in nd),
            "cases_beating_all_controls": controls,
            "gates": gates,
            "all_gates_passed": passed,
            "absolute_references_by_candidate": {
                name: {
                    "mean_kl_at_most_0_02": item["mean_mapped_native_kl"] <= 0.02,
                    "mean_nll_delta_at_most_0_02": item["mean_mapped_nll_delta"]
                    <= 0.02,
                }
                for name, item in metrics.items()
            },
            "absolute_endpoint_references": {
                "mean_kl_at_most_0_02": metrics["endpoint"][
                    "mean_mapped_native_kl"
                ]
                <= 0.02,
                "mean_nll_delta_at_most_0_02": metrics["endpoint"][
                    "mean_mapped_nll_delta"
                ]
                <= 0.02,
            },
        }
    label = (
        "OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED"
        if all_pass
        else "OLMO_GRANITE_ROUTE_HARMFUL_TRADEOFF"
        if all_kl_pass and not all_nll_pass
        else "OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED"
    )
    return {
        "classification": label,
        "buckets": buckets,
        "relative_gates": GATES,
        "absolute_references_descriptive_only": True,
        **NON_QUALIFYING,
    }

def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    if set(rows) != set(CANDIDATES):
        raise ComparisonError("candidate inventory changed")
    for candidate in CANDIDATES:
        items = rows[candidate]
        if len(items) != 64 or len({row["case_id"] for row in items}) != 64:
            raise ComparisonError("expected 64 unique DEV cases")
        for row in items:
            if row["bucket"] not in BUCKETS or type(row["parity"]["passed"]) is not bool:
                raise ComparisonError("bucket or parity schema changed")
            for arm in ("mapped_correct_source", *CONTROLS):
                kl = _finite(row["arms"][arm]["kl"], "KL")
                _finite(row["arms"][arm]["nll_delta"], "NLL")
                if kl < -1e-5:
                    raise ComparisonError("KL below frozen roundoff tolerance")
    if [r["case_id"] for r in rows["initialized_start"]] != [r["case_id"] for r in rows["endpoint"]]:
        raise ComparisonError("candidate case order changed")
    return summarize_pair(rows, "initialized_start")
