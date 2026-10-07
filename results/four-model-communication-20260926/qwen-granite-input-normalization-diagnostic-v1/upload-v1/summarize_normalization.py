"""Pure scalar summarization for the fixed input-normalization diagnostic."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

ARMS = (
    "original_map_original_stats",
    "direct_map_original_stats",
    "direct_map_recalibrated_x_stats",
)
BUCKETS = ("approximately-256", "approximately-512")
COMPONENTS = ("key", "value")
CONTRASTS = (
    ("B-A", ARMS[0], ARMS[1]),
    ("C-B", ARMS[1], ARMS[2]),
    ("C-A", ARMS[0], ARMS[2]),
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SCORE_KEYS = {
    "native_nll",
    "arm_nll",
    "nll_delta",
    "kl_native_to_arm",
    "scored_tokens",
    "vocab_size",
    "target_ids_sha256",
}
FP32_SUBTRACTION_RELATIVE_TOLERANCE = 2.0**-22


class NormalizationSummaryError(RuntimeError):
    """Measurement rows do not satisfy the frozen summary contract."""


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NormalizationSummaryError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise NormalizationSummaryError(f"{label} must be finite")
    return result


def _total(values: Sequence[float], label: str) -> float:
    total = 0.0
    for value in values:
        total += value
        if not math.isfinite(total):
            raise NormalizationSummaryError(f"{label} total is nonfinite")
    return total


def _mean(values: Sequence[float], label: str) -> float:
    if not values:
        raise NormalizationSummaryError(f"{label} inventory is empty")
    return _number(_total(values, label) / len(values), label)


def _difference(right: float, left: float, label: str) -> float:
    return _number(right - left, label)


def _recovery(a: float, b: float, c: float, label: str) -> float | None:
    denominator = _difference(b, a, f"{label} denominator")
    if denominator == 0.0:
        return None
    return _number((b - c) / denominator, f"{label} recovery fraction")


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise NormalizationSummaryError(f"{label} flags changed")


def _sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise NormalizationSummaryError(f"{label} SHA-256 changed")
    return value


def _scores(value: Any, label: str) -> tuple[float, float, tuple[float, int, str]]:
    if not isinstance(value, Mapping) or set(value) != SCORE_KEYS:
        raise NormalizationSummaryError(f"{label} score shape changed")
    native_nll = _number(value["native_nll"], f"{label} native NLL")
    arm_nll = _number(value["arm_nll"], f"{label} arm NLL")
    nll_delta = _number(value["nll_delta"], f"{label} NLL delta")
    kl = _number(value["kl_native_to_arm"], f"{label} KL")
    vocab_size = value.get("vocab_size")
    target_ids_sha256 = _sha256(value.get("target_ids_sha256"), f"{label} target IDs")
    subtraction_tolerance = FP32_SUBTRACTION_RELATIVE_TOLERANCE * max(
        1.0, abs(native_nll), abs(arm_nll), abs(nll_delta)
    )
    if (
        native_nll < 0.0
        or arm_nll < 0.0
        or kl < 0.0
        or value.get("scored_tokens") != 64
        or type(vocab_size) is not int
        or vocab_size <= 0
        or abs(nll_delta - (arm_nll - native_nll)) > subtraction_tolerance
    ):
        raise NormalizationSummaryError(f"{label} score contract changed")
    return kl, nll_delta, (native_nll, vocab_size, target_ids_sha256)


def _evidence(
    value: Any, *, zero: bool, label: str
) -> tuple[float, float, tuple[float, int, str]]:
    expected = (
        {"metrics", "control_proof", "suffix_trace", "suffix_proof"}
        if zero
        else {"metrics", "suffix_trace", "suffix_proof"}
    )
    if not isinstance(value, Mapping) or set(value) != expected:
        raise NormalizationSummaryError(f"{label} evidence shape changed")
    if (
        not isinstance(value.get("suffix_trace"), list)
        or not value["suffix_trace"]
        or not isinstance(value.get("suffix_proof"), Mapping)
        or not value["suffix_proof"]
        or (zero and not isinstance(value.get("control_proof"), Mapping))
        or (zero and not value["control_proof"])
    ):
        raise NormalizationSummaryError(f"{label} evidence changed")
    return _scores(value["metrics"], label)


def _metric_rows(value: Any) -> dict[tuple[int, str], tuple[float, float, float]]:
    if not isinstance(value, list) or len(value) != 80:
        raise NormalizationSummaryError("metric row inventory changed")
    expected_order = [
        (layer, component) for layer in range(40) for component in COMPONENTS
    ]
    indexed = {}
    for expected, row in zip(expected_order, value, strict=True):
        if not isinstance(row, Mapping) or set(row) != {
            "layer",
            "component",
            "sse",
            "sst",
            "normalized_error",
        }:
            raise NormalizationSummaryError("metric row shape changed")
        coordinate = (row.get("layer"), row.get("component"))
        if coordinate != expected:
            raise NormalizationSummaryError("metric row order changed")
        sse = _number(row["sse"], "metric SSE")
        sst = _number(row["sst"], "metric SST")
        normalized = _number(row["normalized_error"], "normalized cache error")
        if sse < 0.0 or sst <= 0.0 or normalized != sse / sst:
            raise NormalizationSummaryError("metric arithmetic changed")
        indexed[expected] = (sse, sst, normalized)
    return indexed


def _native(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "full_trace",
        "full_proof",
        "prefix_trace",
        "prefix_proof",
        "cached_trace",
        "cached_proof",
        "parity",
    }:
        raise NormalizationSummaryError("native evidence shape changed")
    for key in ("full_trace", "prefix_trace", "cached_trace"):
        if not isinstance(value[key], list) or not value[key]:
            raise NormalizationSummaryError("native trace changed")
    for key in ("full_proof", "prefix_proof", "cached_proof"):
        if not isinstance(value[key], Mapping) or not value[key]:
            raise NormalizationSummaryError("native proof changed")
    parity = value["parity"]
    if (
        not isinstance(parity, Mapping)
        or set(parity) != {"kl", "nll_delta", "argmax_matches", "passed"}
        or parity.get("passed") is not True
        or parity.get("argmax_matches") != 64
        or abs(_number(parity.get("kl"), "native parity KL")) > 1e-5
        or abs(_number(parity.get("nll_delta"), "native parity NLL")) > 1e-4
    ):
        raise NormalizationSummaryError("native parity changed")


def _parse(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    if isinstance(rows, (str, bytes)) or len(rows) != 32:
        raise NormalizationSummaryError("measurement row count changed")
    case_order = []
    articles = []
    parsed: dict[str, Any] = {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "case_id",
            "article_sha256",
            "bucket",
            "native",
            "arms",
            *FLAGS,
        }:
            raise NormalizationSummaryError("measurement row shape changed")
        _false_flags(row, "measurement")
        case_id = row.get("case_id")
        article = _sha256(row.get("article_sha256"), "article")
        bucket = row.get("bucket")
        if not isinstance(case_id, str) or not case_id or bucket not in BUCKETS:
            raise NormalizationSummaryError("measurement identity changed")
        _native(row["native"])
        arm_rows = row["arms"]
        if (
            not isinstance(arm_rows, list)
            or len(arm_rows) != 3
            or [item.get("arm") for item in arm_rows if isinstance(item, Mapping)]
            != list(ARMS)
        ):
            raise NormalizationSummaryError("measurement arm order changed")
        arm_values = {}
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
                raise NormalizationSummaryError("arm row shape changed")
            _false_flags(item, "arm")
            if (
                item.get("arm") != arm
                or item.get("wrong_source_rerun") is not False
                or item.get("seeded_control_rerun") is not False
            ):
                raise NormalizationSummaryError("arm control contract changed")
            metrics = _metric_rows(item["metric_rows"])
            sum_sse = _total([triple[0] for triple in metrics.values()], "case SSE")
            sum_sst = _total([triple[1] for triple in metrics.values()], "case SST")
            arm_values[arm] = {
                "metrics": metrics,
                "case_error": _number(sum_sse / sum_sst, "case cache error"),
                "mapped": _evidence(item["mapped"], zero=False, label="mapped"),
                "zero": _evidence(
                    item["physical_source_zero"], zero=True, label="physical zero"
                ),
            }
        score_domains = [
            arm_values[arm][kind][2] for arm in ARMS for kind in ("mapped", "zero")
        ]
        if any(domain != score_domains[0] for domain in score_domains[1:]):
            raise NormalizationSummaryError("case score domain changed across arms")
        case_order.append(case_id)
        articles.append(article)
        parsed[case_id] = {
            "bucket": bucket,
            "arms": arm_values,
            "score_domain": score_domains[0],
        }
    if len(parsed) != 32 or len(set(articles)) != 32:
        raise NormalizationSummaryError("measurement cases or articles are not unique")
    if any(
        sum(parsed[case_id]["bucket"] == bucket for case_id in case_order) != 16
        for bucket in BUCKETS
    ):
        raise NormalizationSummaryError("measurement bucket count changed")
    return case_order, parsed


def _arm_summary(
    cases: Sequence[str], parsed: Mapping[str, Any], arm: str
) -> dict[str, Any]:
    case_errors = [parsed[case]["arms"][arm]["case_error"] for case in cases]
    metric_maps = [parsed[case]["arms"][arm]["metrics"] for case in cases]
    all_sse = [triple[0] for metrics in metric_maps for triple in metrics.values()]
    all_sst = [triple[1] for metrics in metric_maps for triple in metrics.values()]
    sum_sse = _total(all_sse, "bucket SSE")
    sum_sst = _total(all_sst, "bucket SST")
    layer_components = []
    for layer in range(40):
        for component in COMPONENTS:
            triples = [metrics[(layer, component)] for metrics in metric_maps]
            coordinate_sse = _total([item[0] for item in triples], "coordinate SSE")
            coordinate_sst = _total([item[1] for item in triples], "coordinate SST")
            layer_components.append(
                {
                    "layer": layer,
                    "component": component,
                    "mean_normalized_error": _mean(
                        [item[2] for item in triples], "coordinate mean error"
                    ),
                    "pooled_sse_over_sst": _number(
                        coordinate_sse / coordinate_sst, "coordinate pooled error"
                    ),
                    "sum_sse": coordinate_sse,
                    "sum_sst": coordinate_sst,
                }
            )
    mapped = [parsed[case]["arms"][arm]["mapped"] for case in cases]
    zero = [parsed[case]["arms"][arm]["zero"] for case in cases]
    return {
        "cases": 16,
        "mean_case_cache_error": _mean(case_errors, "mean case cache error"),
        "pooled_cache_error": _number(sum_sse / sum_sst, "pooled cache error"),
        "sum_sse": sum_sse,
        "sum_sst": sum_sst,
        "mapped": {
            "kl_mean": _mean([item[0] for item in mapped], "mapped KL mean"),
            "nll_delta_mean": _mean([item[1] for item in mapped], "mapped NLL mean"),
        },
        "physical_source_zero": {
            "kl_mean": _mean([item[0] for item in zero], "zero KL mean"),
            "nll_delta_mean": _mean([item[1] for item in zero], "zero NLL mean"),
        },
        "layer_components": layer_components,
    }


def _paired_contrast(
    cases: Sequence[str],
    parsed: Mapping[str, Any],
    summaries: Mapping[str, Mapping[str, Any]],
    left: str,
    right: str,
) -> dict[str, Any]:
    left_cases = [parsed[case]["arms"][left] for case in cases]
    right_cases = [parsed[case]["arms"][right] for case in cases]

    def paired(kind: str, index: int) -> tuple[float, int]:
        deltas = [
            _difference(
                right[kind][index], left[kind][index], f"{kind} paired difference"
            )
            for left, right in zip(left_cases, right_cases, strict=True)
        ]
        return _mean(deltas, f"{kind} paired mean difference"), sum(
            delta < 0.0 for delta in deltas
        )

    mapped_kl, mapped_kl_wins = paired("mapped", 0)
    mapped_nll, mapped_nll_wins = paired("mapped", 1)
    zero_kl, zero_kl_wins = paired("zero", 0)
    zero_nll, zero_nll_wins = paired("zero", 1)
    case_deltas = [
        _difference(right["case_error"], left["case_error"], "case cache difference")
        for left, right in zip(left_cases, right_cases, strict=True)
    ]
    layer_components = []
    for coordinate, (left_row, right_row) in enumerate(
        zip(
            summaries[left]["layer_components"],
            summaries[right]["layer_components"],
            strict=True,
        )
    ):
        layer = coordinate // 2
        component = COMPONENTS[coordinate % 2]
        per_case = [
            _difference(
                right["metrics"][(layer, component)][2],
                left["metrics"][(layer, component)][2],
                "coordinate paired difference",
            )
            for left, right in zip(left_cases, right_cases, strict=True)
        ]
        layer_components.append(
            {
                "layer": layer,
                "component": component,
                "mean_normalized_error_difference": _difference(
                    right_row["mean_normalized_error"],
                    left_row["mean_normalized_error"],
                    "coordinate mean difference",
                ),
                "pooled_sse_over_sst_difference": _difference(
                    right_row["pooled_sse_over_sst"],
                    left_row["pooled_sse_over_sst"],
                    "coordinate pooled difference",
                ),
                "strict_improvements": sum(delta < 0.0 for delta in per_case),
                "paired_cases": 16,
            }
        )
    return {
        "from_arm": left,
        "to_arm": right,
        "mean_case_cache_error_difference": _difference(
            summaries[right]["mean_case_cache_error"],
            summaries[left]["mean_case_cache_error"],
            "mean case cache difference",
        ),
        "pooled_cache_error_difference": _difference(
            summaries[right]["pooled_cache_error"],
            summaries[left]["pooled_cache_error"],
            "pooled cache difference",
        ),
        "strict_case_cache_error_improvements": sum(
            delta < 0.0 for delta in case_deltas
        ),
        "mapped": {
            "kl_mean_difference": mapped_kl,
            "nll_delta_mean_difference": mapped_nll,
            "strict_kl_improvements": mapped_kl_wins,
            "strict_nll_improvements": mapped_nll_wins,
        },
        "physical_source_zero": {
            "kl_mean_difference": zero_kl,
            "nll_delta_mean_difference": zero_nll,
            "strict_kl_improvements": zero_kl_wins,
            "strict_nll_improvements": zero_nll_wins,
        },
        "layer_components": layer_components,
        "paired_cases": 16,
    }


def _recovery_fractions(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    a, b, c = (summaries[arm] for arm in ARMS)
    layer_components = []
    for a_row, b_row, c_row in zip(
        a["layer_components"],
        b["layer_components"],
        c["layer_components"],
        strict=True,
    ):
        layer_components.append(
            {
                "layer": a_row["layer"],
                "component": a_row["component"],
                "mean_normalized_error": _recovery(
                    a_row["mean_normalized_error"],
                    b_row["mean_normalized_error"],
                    c_row["mean_normalized_error"],
                    "coordinate mean",
                ),
                "pooled_sse_over_sst": _recovery(
                    a_row["pooled_sse_over_sst"],
                    b_row["pooled_sse_over_sst"],
                    c_row["pooled_sse_over_sst"],
                    "coordinate pooled",
                ),
            }
        )
    return {
        "formula": "(B-C)/(B-A)",
        "zero_denominator": "null",
        "mean_case_cache_error": _recovery(
            a["mean_case_cache_error"],
            b["mean_case_cache_error"],
            c["mean_case_cache_error"],
            "mean case cache error",
        ),
        "pooled_cache_error": _recovery(
            a["pooled_cache_error"],
            b["pooled_cache_error"],
            c["pooled_cache_error"],
            "pooled cache error",
        ),
        "mapped_kl_mean": _recovery(
            a["mapped"]["kl_mean"],
            b["mapped"]["kl_mean"],
            c["mapped"]["kl_mean"],
            "mapped KL",
        ),
        "mapped_nll_delta_mean": _recovery(
            a["mapped"]["nll_delta_mean"],
            b["mapped"]["nll_delta_mean"],
            c["mapped"]["nll_delta_mean"],
            "mapped NLL",
        ),
        "physical_zero_kl_mean": _recovery(
            a["physical_source_zero"]["kl_mean"],
            b["physical_source_zero"]["kl_mean"],
            c["physical_source_zero"]["kl_mean"],
            "zero KL",
        ),
        "physical_zero_nll_delta_mean": _recovery(
            a["physical_source_zero"]["nll_delta_mean"],
            b["physical_source_zero"]["nll_delta_mean"],
            c["physical_source_zero"]["nll_delta_mean"],
            "zero NLL",
        ),
        "layer_components": layer_components,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate and aggregate the fixed 32-case, three-arm measurement rows."""

    case_order, parsed = _parse(rows)
    bucket_summaries = {}
    cache_passes = []
    functional_passes = []
    for bucket in BUCKETS:
        cases = [case for case in case_order if parsed[case]["bucket"] == bucket]
        arms = {arm: _arm_summary(cases, parsed, arm) for arm in ARMS}
        contrasts = {
            label: _paired_contrast(cases, parsed, arms, left, right)
            for label, left, right in CONTRASTS
        }
        cache_conditions = {
            "c_mean_case_cache_error_lower_than_b": arms[ARMS[2]][
                "mean_case_cache_error"
            ]
            < arms[ARMS[1]]["mean_case_cache_error"],
            "c_pooled_cache_error_lower_than_b": arms[ARMS[2]]["pooled_cache_error"]
            < arms[ARMS[1]]["pooled_cache_error"],
            "c_strict_case_improvements_at_least_9_of_16": contrasts["C-B"][
                "strict_case_cache_error_improvements"
            ]
            >= 9,
        }
        cache_conditions["passed"] = all(cache_conditions.values())
        functional_conditions = {
            "c_mapped_kl_mean_lower_than_b": arms[ARMS[2]]["mapped"]["kl_mean"]
            < arms[ARMS[1]]["mapped"]["kl_mean"],
            "c_strict_mapped_kl_improvements_at_least_9_of_16": contrasts["C-B"][
                "mapped"
            ]["strict_kl_improvements"]
            >= 9,
            "c_mapped_nll_delta_mean_no_higher_than_b": arms[ARMS[2]]["mapped"][
                "nll_delta_mean"
            ]
            <= arms[ARMS[1]]["mapped"]["nll_delta_mean"],
        }
        functional_conditions["passed"] = all(functional_conditions.values())
        cache_passes.append(cache_conditions["passed"])
        functional_passes.append(functional_conditions["passed"])
        bucket_summaries[bucket] = {
            "cases": 16,
            "case_order": cases,
            "arms": arms,
            "contrast_order": [item[0] for item in CONTRASTS],
            "contrasts": contrasts,
            "recovery_fractions": _recovery_fractions(arms),
            "normalization_recalibration_conditions": cache_conditions,
            "functional_recovery_conditions": functional_conditions,
        }
    return {
        "schema": "qwen-granite-input-normalization-diagnostic-summary/v1",
        "cases": 32,
        "arm_case_rows": 96,
        "metric_rows": 7_680,
        "arm_order": list(ARMS),
        "bucket_order": list(BUCKETS),
        "score_domains": [
            {
                "case_id": case_id,
                "native_nll": parsed[case_id]["score_domain"][0],
                "vocab_size": parsed[case_id]["score_domain"][1],
                "target_ids_sha256": parsed[case_id]["score_domain"][2],
            }
            for case_id in case_order
        ],
        "buckets": bucket_summaries,
        "controls_valid": True,
        "normalization_recalibration_supported": all(cache_passes),
        "functional_recovery_supported": all(functional_passes),
        "interpretation_is_conditional": True,
        "no_quality_or_optimal_map_claim": True,
        "ranking_performed": False,
        **FLAGS,
    }
