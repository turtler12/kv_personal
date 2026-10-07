"""Numerical feasibility gates for the fixed, TRAIN-only initialization screen.

The caller supplies the hash-verified normalization summary helper. Full physical
and execution-proof validation remains mandatory before accepting this screen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

REFERENCE_SHA256 = "175baa462769897cde7ad48972350c10ff9fde63dc7d17dca4f33f71548d7f62"
ARMS = (
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
)
BUCKETS = ("approximately-256", "approximately-512")
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class ScreenSummaryError(ValueError):
    """The prospective two-arm screen contract was violated."""


def _parse(rows: Sequence[Mapping[str, Any]], reference: Any):
    if isinstance(rows, (str, bytes)) or len(rows) != 32:
        raise ScreenSummaryError("exactly 32 measurement cases required")
    order, articles, parsed = [], [], {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "case_id",
            "article_sha256",
            "bucket",
            "native",
            "arms",
            *FLAGS,
        }:
            raise ScreenSummaryError("measurement row shape changed")
        reference._false_flags(row, "screen measurement")
        case_id = row["case_id"]
        article = reference._sha256(row["article_sha256"], "article")
        if not isinstance(case_id, str) or not case_id or row["bucket"] not in BUCKETS:
            raise ScreenSummaryError("measurement identity changed")
        reference._native(row["native"])
        arm_rows = row["arms"]
        if not isinstance(arm_rows, list) or len(arm_rows) != 2:
            raise ScreenSummaryError("exactly two ordered arms required")
        values = {}
        for arm, item in zip(ARMS, arm_rows, strict=True):
            if not isinstance(item, Mapping) or set(item) != {
                "arm",
                "metric_rows",
                "mapped",
                "physical_source_zero",
                "wrong_source_rerun",
                "seeded_control_rerun",
                *FLAGS,
            }:
                raise ScreenSummaryError("arm row shape changed")
            reference._false_flags(item, "screen arm")
            if (
                item["arm"] != arm
                or item["wrong_source_rerun"] is not False
                or item["seeded_control_rerun"] is not False
            ):
                raise ScreenSummaryError("arm identity or inherited controls changed")
            metrics = reference._metric_rows(item["metric_rows"])
            sse = reference._total(
                [triple[0] for triple in metrics.values()], "case SSE"
            )
            sst = reference._total(
                [triple[1] for triple in metrics.values()], "case SST"
            )
            values[arm] = {
                "metrics": metrics,
                "case_error": reference._number(sse / sst, "case cache error"),
                "mapped": reference._evidence(
                    item["mapped"], zero=False, label="mapped"
                ),
                "zero": reference._evidence(
                    item["physical_source_zero"], zero=True, label="physical zero"
                ),
            }
        domains = [values[arm][kind][2] for arm in ARMS for kind in ("mapped", "zero")]
        if any(domain != domains[0] for domain in domains[1:]):
            raise ScreenSummaryError("score domains differ across arms or controls")
        if any(
            values[ARMS[0]]["metrics"][key][1] != values[ARMS[1]]["metrics"][key][1]
            for key in values[ARMS[0]]["metrics"]
        ):
            raise ScreenSummaryError("native cache SST differs across arms")
        order.append(case_id)
        articles.append(article)
        parsed[case_id] = {
            "bucket": row["bucket"],
            "arms": values,
            "score_domain": domains[0],
        }
    if len(parsed) != 32 or len(set(articles)) != 32:
        raise ScreenSummaryError("measurement cases or articles are not unique")
    if any(
        sum(parsed[case]["bucket"] == bucket for case in order) != 16
        for bucket in BUCKETS
    ):
        raise ScreenSummaryError("exactly 16 cases per bucket required")
    return order, parsed


def _nll_gate(baseline: float, candidate: float) -> bool:
    if baseline <= 0:
        return baseline == 0 and candidate == 0
    return candidate <= 2.0 * baseline


def summarize(rows: Sequence[Mapping[str, Any]], *, reference: Any) -> dict[str, Any]:
    """Apply frozen factor-two gates; never independently authorize training."""
    order, parsed = _parse(rows, reference)
    buckets = {}
    for bucket in BUCKETS:
        cases = [case for case in order if parsed[case]["bucket"] == bucket]
        arms = {arm: reference._arm_summary(cases, parsed, arm) for arm in ARMS}
        baseline, direct = (arms[arm] for arm in ARMS)
        gates = {
            "mapped_kl_at_most_twice_baseline": direct["mapped"]["kl_mean"]
            <= 2.0 * baseline["mapped"]["kl_mean"],
            "mapped_nll_gap_at_most_twice_baseline": _nll_gate(
                baseline["mapped"]["nll_delta_mean"], direct["mapped"]["nll_delta_mean"]
            ),
            "mean_case_cache_error_at_most_twice_baseline": direct[
                "mean_case_cache_error"
            ]
            <= 2.0 * baseline["mean_case_cache_error"],
            "pooled_cache_error_at_most_twice_baseline": direct["pooled_cache_error"]
            <= 2.0 * baseline["pooled_cache_error"],
        }
        buckets[bucket] = {
            "cases": 16,
            "arms": arms,
            "numerical_gates": gates,
            "numerical_gates_passed": all(gates.values()),
            "paired_contrast": reference._paired_contrast(
                cases, parsed, arms, ARMS[0], ARMS[1]
            ),
        }
    return {
        "schema": "qwen-granite-fresh-initialization-screen-summary/v1",
        "cases": 32,
        "arm_case_rows": 64,
        "metric_rows": 5120,
        "arm_order": list(ARMS),
        "bucket_order": list(BUCKETS),
        "case_order": order,
        "buckets": buckets,
        "numerical_screen_passed": all(
            b["numerical_gates_passed"] for b in buckets.values()
        ),
        "native_parity_valid": True,
        "full_execution_and_physical_closure_validation_required": True,
        "training_authorized_by_summary": False,
        "scope": "Previously exposed TRAIN mechanism screen; no fresh held-out quality claim",
        "score_domains": {
            case: {
                "native_nll": parsed[case]["score_domain"][0],
                "vocab_size": parsed[case]["score_domain"][1],
                "target_ids_sha256": parsed[case]["score_domain"][2],
            }
            for case in order
        },
        **FLAGS,
    }
