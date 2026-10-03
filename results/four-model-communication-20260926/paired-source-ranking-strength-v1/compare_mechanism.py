"""Pure-CPU comparison of rank1 and rank4 TRAIN endpoint diagnostics."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Mapping, Sequence


VARIANTS = ("original", "counterfactual")
CATEGORIES = ("comparison", "lookup", "prose", "relation")
EXPECTED_DIRECTIONS = 58
EXPECTED_UPDATES = 116
REPLAY_TOLERANCE = 1e-5
DIAGNOSTIC_FIELDS = {
    "checkpoint_role",
    "case_id",
    "category",
    "variant",
    "answer_tokens_including_eos",
    "own_nll",
    "crossed_nll",
    "margin",
    "teacher_kl",
}
EXPECTED_GATES = {
    "positive_margin_delta_count_min": 46,
    "positive_margin_delta_by_category_min": {
        "comparison": 11,
        "lookup": 6,
        "prose": 11,
        "relation": 17,
    },
    "median_margin_delta_min": 0.10,
    "category_median_margin_delta_strictly_positive": True,
    "rank4_median_margin_min": 0.25,
    "rank4_margin_at_least_one_count_min": 15,
    "margin_at_least_one_gain_min": 12,
    "rank4_margin_at_least_one_each_category_min": 1,
    "preservation_median_degradation_max": 0.05,
    "preservation_category_median_degradation_max": 0.10,
    "preservation_degradation_above_0_25_count_max": 6,
}
EXPECTED_CONTRACT_FIELDS = {
    "baseline_clipping_context",
    "coefficients",
    "defined_before_rank4_execution",
    "dev_evaluation_allowed",
    "experiment",
    "gates",
    "heldout_evaluation_allowed",
    "interpretation",
    "inventory",
    "optimizer",
    "preservation_metrics",
    "promotion_allowed",
    "quality_certified",
    "replay",
    "schema",
    "source_bindings",
    "train_only",
}
EXPECTED_CONTRACT_SECTIONS = {
    "coefficients": {
        "ce": 1.0,
        "kl": 1.0,
        "margin": 1.0,
        "mse": 0.02,
        "rank1": 1.0,
        "rank4": 4.0,
    },
    "inventory": {
        "connected_kv_gradient_flags": 29696,
        "dev_calls": 0,
        "diagnostic_forward_calls_per_checkpoint": 174,
        "directions_per_checkpoint": 58,
        "heldout_calls": 0,
        "new_captures": 0,
        "pairs": 29,
        "total_forward_calls": 1160,
        "training_forward_calls": 812,
        "training_updates": 116,
    },
    "optimizer": {
        "epsilon": 1e-6,
        "foreach": False,
        "fresh_state": True,
        "gradient_clip_norm": 1.0,
        "learning_rate": 3e-5,
        "name": "AdamW",
        "weight_decay": 0.01,
    },
    "replay": {
        "absolute_tolerance": 1e-5,
        "fields": ["own_nll", "crossed_nll", "margin"],
        "role": "rank1",
    },
    "source_bindings": {
        "capture_manifest_file_sha256": "57d5a1f4540b979e9f71546049b4874ba7962b36ff1e2257ea4114241be25e04",
        "capture_manifest_internal_sha256": "1625319e4353e2f9f3cbd2ccc239e92c694606cfacc003d305d4854efc63c801",
        "parent_sha256": "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137",
        "prepared_file_sha256": "8c42f5f0d63a2138519d19f3c7ff6150dddb26b7594a41e844f8cc296e863239",
        "prepared_internal_sha256": "711d67979d0b2caa03734cf9927234fc5fd40b03f8540b9dccb214c7c9a754fc",
        "rank1_endpoint_sha256": "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b",
    },
}
EXPECTED_EXPERIMENT = (
    "Fresh rank4 from original step4608 versus completed rank1 broad endpoint; "
    "TRAIN-only mechanism."
)
EXPECTED_INTERPRETATION = {
    "harmful_tradeoff": "Margin criteria pass but NLL or KL preservation fails.",
    "invalid": "Stop interpretation and diagnose provenance/replay/numerical failure.",
    "margin_failure": "Rank4 is insufficient in this setup.",
    "mechanism_supported": (
        "Supports planning a new preregistered generalization study only; "
        "no quality certification or evaluation authorization."
    ),
}


class MechanismComparisonError(ValueError):
    """A comparison input is malformed or does not replay frozen evidence."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MechanismComparisonError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise MechanismComparisonError(f"{label} must be finite")
    return result


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MechanismComparisonError(f"{label} must be a positive integer")
    return value


def _contract(
    contract: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    gates = contract.get("gates")
    baseline_clipping = contract.get("baseline_clipping_context")
    if (
        set(contract) != EXPECTED_CONTRACT_FIELDS
        or contract.get("schema")
        != "paired-source-ranking-strength-mechanism-decision/v1"
        or contract.get("defined_before_rank4_execution") is not True
        or contract.get("train_only") is not True
        or contract.get("quality_certified") is not False
        or contract.get("promotion_allowed") is not False
        or contract.get("dev_evaluation_allowed") is not False
        or contract.get("heldout_evaluation_allowed") is not False
        or not isinstance(gates, Mapping)
        or dict(gates) != EXPECTED_GATES
        or contract.get("experiment") != EXPECTED_EXPERIMENT
        or contract.get("interpretation") != EXPECTED_INTERPRETATION
        or contract.get("preservation_metrics") != ["own_nll", "teacher_kl"]
        or any(contract.get(name) != expected for name, expected in EXPECTED_CONTRACT_SECTIONS.items())
        or not isinstance(baseline_clipping, Mapping)
        or dict(baseline_clipping)
        != {
            "pre_clip_norm_observation_count": 116,
            "pre_clip_norm_above_clip_count": 116,
            "clip_norm": 1.0,
            "derived_from_actual_rows": True,
        }
    ):
        raise MechanismComparisonError("mechanism decision contract changed")
    return gates, baseline_clipping


def _prepared_keys(
    prepared: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], tuple[str, int]], list[str]]:
    pairs = prepared.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 29:
        raise MechanismComparisonError("prepared inventory must contain exactly 29 pairs")
    expected: dict[tuple[str, str], tuple[str, int]] = {}
    prepared_order: list[str] = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, Mapping):
            raise MechanismComparisonError(f"prepared pair {index} is not an object")
        case_id = pair.get("case_id")
        category = pair.get("category")
        variants = pair.get("variants")
        if (
            not isinstance(case_id, str)
            or not case_id
            or category not in CATEGORIES
            or not isinstance(variants, Mapping)
            or set(variants) != set(VARIANTS)
        ):
            raise MechanismComparisonError(f"prepared pair {index} identity changed")
        for variant in VARIANTS:
            detail = variants[variant]
            boundary = detail.get("answer_boundary") if isinstance(detail, Mapping) else None
            count = boundary.get("count") if isinstance(boundary, Mapping) else None
            tokens = _positive_int(count, f"prepared {case_id}/{variant} answer count") + 1
            key = (case_id, variant)
            if key in expected:
                raise MechanismComparisonError(f"duplicate prepared direction {key}")
            expected[key] = (str(category), tokens)
        prepared_order.append(case_id)
    if len(expected) != EXPECTED_DIRECTIONS:
        raise MechanismComparisonError("prepared direction inventory is not exactly 58")
    actual_categories = Counter(category for category, _ in expected.values())
    if actual_categories != Counter(comparison=14, lookup=8, prose=14, relation=22):
        raise MechanismComparisonError("prepared category direction counts changed")
    schedules = prepared.get("schedules")
    if not isinstance(schedules, Mapping):
        raise MechanismComparisonError("prepared schedules must be an object")
    broad = schedules.get("broad")
    if not isinstance(broad, list) or broad != prepared_order * 4:
        raise MechanismComparisonError(
            "prepared broad schedule must be four exact passes in prepared order"
        )
    return expected, list(broad)


def _diagnostics(
    rows: Sequence[Mapping[str, Any]],
    role: str,
    expected: Mapping[tuple[str, str], tuple[str, int]],
) -> dict[tuple[str, str], dict[str, Any]]:
    if len(rows) != EXPECTED_DIRECTIONS:
        raise MechanismComparisonError(f"{role} diagnostics must contain exactly 58 rows")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise MechanismComparisonError(f"{role} diagnostic row {index} is not an object")
        if set(raw) != DIAGNOSTIC_FIELDS:
            raise MechanismComparisonError(
                f"{role} diagnostic row {index} fields changed"
            )
        if raw.get("checkpoint_role") != role:
            raise MechanismComparisonError(f"{role} diagnostic row {index} has wrong role")
        case_id = raw.get("case_id")
        variant = raw.get("variant")
        if not isinstance(case_id, str) or not isinstance(variant, str):
            raise MechanismComparisonError(
                f"{role} diagnostic row {index} has invalid key types"
            )
        key = (case_id, variant)
        if key not in expected:
            raise MechanismComparisonError(f"{role} diagnostic row {index} has unknown key")
        if key in indexed:
            raise MechanismComparisonError(f"duplicate {role} diagnostic direction {key}")
        category, tokens = expected[key]
        if raw.get("category") != category:
            raise MechanismComparisonError(f"{role} category mismatch for {key}")
        if raw.get("answer_tokens_including_eos") != tokens:
            raise MechanismComparisonError(f"{role} token-count mismatch for {key}")
        own = _finite(raw.get("own_nll"), f"{role} own_nll {key}")
        crossed = _finite(raw.get("crossed_nll"), f"{role} crossed_nll {key}")
        margin = _finite(raw.get("margin"), f"{role} margin {key}")
        teacher_kl = _finite(raw.get("teacher_kl"), f"{role} teacher_kl {key}")
        if own < 0 or crossed < 0 or teacher_kl < 0:
            raise MechanismComparisonError(f"{role} NLL/KL cannot be negative for {key}")
        if abs(margin - (crossed - own)) > REPLAY_TOLERANCE:
            raise MechanismComparisonError(f"{role} margin arithmetic mismatch for {key}")
        indexed[key] = {
            "case_id": case_id,
            "category": category,
            "variant": variant,
            "answer_tokens_including_eos": tokens,
            "own_nll": own,
            "crossed_nll": crossed,
            "margin": margin,
            "teacher_kl": teacher_kl,
        }
    if set(indexed) != set(expected):
        raise MechanismComparisonError(f"{role} diagnostic inventory is incomplete")
    return indexed


def _frozen_baseline(
    rows: Sequence[Mapping[str, Any]],
    expected: Mapping[tuple[str, str], tuple[str, int]],
) -> dict[tuple[str, str], tuple[float, float]]:
    if len(rows) != EXPECTED_DIRECTIONS:
        raise MechanismComparisonError("frozen baseline must contain exactly 58 rows")
    indexed: dict[tuple[str, str], tuple[float, float]] = {}
    for index, raw in enumerate(rows):
        case_id = raw.get("case_id") if isinstance(raw, Mapping) else None
        variant = raw.get("variant") if isinstance(raw, Mapping) else None
        if not isinstance(case_id, str) or not isinstance(variant, str):
            raise MechanismComparisonError(
                f"invalid frozen baseline key types at row {index}"
            )
        key = (case_id, variant)
        if key not in expected or key in indexed:
            raise MechanismComparisonError(f"invalid frozen baseline key at row {index}")
        category, tokens = expected[key]
        if raw.get("category") != category:
            raise MechanismComparisonError(f"frozen baseline category mismatch for {key}")
        if raw.get("answer_tokens_including_eos") != tokens:
            raise MechanismComparisonError(f"frozen baseline token-count mismatch for {key}")
        own = _finite(raw.get("own_nll"), f"frozen own_nll {key}")
        crossed = _finite(raw.get("crossed_nll"), f"frozen crossed_nll {key}")
        margin = _finite(raw.get("margin"), f"frozen margin {key}")
        if own < 0 or crossed < 0 or abs(margin - (crossed - own)) > REPLAY_TOLERANCE:
            raise MechanismComparisonError(f"invalid frozen baseline metrics for {key}")
        indexed[key] = (own, margin)
    if set(indexed) != set(expected):
        raise MechanismComparisonError("frozen baseline inventory is incomplete")
    return indexed


def _training(
    rows: Sequence[Mapping[str, Any]],
    schedule: list[str],
    expected: Mapping[tuple[str, str], tuple[str, int]],
) -> dict[str, Any]:
    if len(rows) != EXPECTED_UPDATES:
        raise MechanismComparisonError("rank4 training must contain exactly 116 rows")
    norms: list[float] = []
    clip_norms: list[float] = []
    clip_scales: list[float] = []
    clip_applied: list[bool] = []
    components = ("ce", "kl", "mse", "ranking", "loss", "own_nll", "crossed_nll", "margin")
    component_values: dict[str, list[float]] = {
        f"{variant}_{name}": [] for variant in VARIANTS for name in components
    }
    for index, raw in enumerate(rows, 1):
        if not isinstance(raw, Mapping):
            raise MechanismComparisonError(f"rank4 training row {index} is not an object")
        if raw.get("step") != index:
            raise MechanismComparisonError("rank4 training steps must be exactly 1..116")
        if raw.get("case_id") != schedule[index - 1]:
            raise MechanismComparisonError(f"rank4 schedule mismatch at step {index}")
        case_id = raw.get("case_id")
        if not isinstance(case_id, str):
            raise MechanismComparisonError(
                f"rank4 case ID is invalid at step {index}"
            )
        expected_case = expected.get((case_id, "original"))
        if (
            raw.get("arm") != "rank4"
            or expected_case is None
            or raw.get("category") != expected_case[0]
            or raw.get("epoch") != 1 + (index - 1) // 29
            or raw.get("mapped_forward_count") != 4
            or raw.get("teacher_forward_count") != 2
        ):
            raise MechanismComparisonError(
                f"rank4 training identity/counts changed at step {index}"
            )
        coefficient = _finite(raw.get("ranking_coefficient"), f"rank4 coefficient step {index}")
        if coefficient != 4.0:
            raise MechanismComparisonError(f"rank4 coefficient changed at step {index}")
        if raw.get("ranking_margin") != 1.0:
            raise MechanismComparisonError(f"ranking margin changed at step {index}")
        if raw.get("optimizer_updates") != 1:
            raise MechanismComparisonError(f"optimizer update count changed at step {index}")
        norm_value = raw.get("pre_clip_grad_norm", raw.get("grad_norm"))
        norm = _finite(norm_value, f"rank4 pre-clip norm step {index}")
        if norm < 0:
            raise MechanismComparisonError(f"rank4 pre-clip norm is negative at step {index}")
        norms.append(norm)
        clip_norm = _finite(raw.get("clip_norm"), f"rank4 clip norm step {index}")
        scale = _finite(raw.get("clip_scale"), f"rank4 clip scale step {index}")
        applied = raw.get("clip_applied")
        if clip_norm != 1.0 or not isinstance(applied, bool):
            raise MechanismComparisonError(f"rank4 clipping configuration changed at step {index}")
        expected_applied = norm > clip_norm
        expected_scale = min(1.0, clip_norm / max(norm, 1e-12))
        if applied is not expected_applied or abs(scale - expected_scale) > REPLAY_TOLERANCE:
            raise MechanismComparisonError(f"rank4 clipping evidence mismatch at step {index}")
        clip_norms.append(clip_norm)
        clip_scales.append(scale)
        clip_applied.append(applied)
        for variant in VARIANTS:
            values = raw.get(variant)
            if not isinstance(values, Mapping):
                raise MechanismComparisonError(f"missing {variant} losses at step {index}")
            for name in components:
                value = _finite(values.get(name), f"rank4 {variant}.{name} step {index}")
                component_values[f"{variant}_{name}"].append(value)
            ce = component_values[f"{variant}_ce"][-1]
            kl = component_values[f"{variant}_kl"][-1]
            mse = component_values[f"{variant}_mse"][-1]
            ranking = component_values[f"{variant}_ranking"][-1]
            loss = component_values[f"{variant}_loss"][-1]
            own = component_values[f"{variant}_own_nll"][-1]
            crossed = component_values[f"{variant}_crossed_nll"][-1]
            expected_ranking = max(0.0, own - crossed + 1.0)
            expected_loss = (own + kl + 0.02 * mse + 4.0 * ranking) / 2.0
            if abs(
                component_values[f"{variant}_margin"][-1]
                - (crossed - own)
            ) > REPLAY_TOLERANCE:
                raise MechanismComparisonError(f"training margin mismatch at step {index}")
            if abs(ce - own) > REPLAY_TOLERANCE:
                raise MechanismComparisonError(f"training CE mismatch at step {index}")
            if abs(ranking - expected_ranking) > REPLAY_TOLERANCE:
                raise MechanismComparisonError(
                    f"training ranking mismatch at step {index}"
                )
            if abs(loss - expected_loss) > REPLAY_TOLERANCE:
                raise MechanismComparisonError(f"training loss mismatch at step {index}")
    return {
        "updates": len(rows),
        "ranking_coefficient": 4.0,
        "clip_norm": clip_norms[0],
        "clip_applied_count": sum(clip_applied),
        "clip_scale_min": min(clip_scales),
        "clip_scale_median": statistics.median(clip_scales),
        "clip_scale_max": max(clip_scales),
        "pre_clip_norm_finite_count": len(norms),
        "pre_clip_norm_above_clip_count": sum(value > 1.0 for value in norms),
        "pre_clip_norm_equal_clip_count": sum(value == 1.0 for value in norms),
        "pre_clip_norm_below_clip_count": sum(value < 1.0 for value in norms),
        "pre_clip_norm_min": min(norms),
        "pre_clip_norm_median": statistics.median(norms),
        "pre_clip_norm_max": max(norms),
        "component_loss_medians": {
            name: statistics.median(values) for name, values in component_values.items()
        },
    }


def _summary(values: Sequence[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def _stats(
    baseline: Mapping[tuple[str, str], Mapping[str, Any]],
    rank4: Mapping[tuple[str, str], Mapping[str, Any]],
    selector: str | None = None,
) -> dict[str, Any]:
    keys = [
        key
        for key, row in baseline.items()
        if selector is None or row["category"] == selector or row["variant"] == selector
    ]
    margin_delta = [rank4[key]["margin"] - baseline[key]["margin"] for key in keys]
    nll_delta = [rank4[key]["own_nll"] - baseline[key]["own_nll"] for key in keys]
    kl_delta = [rank4[key]["teacher_kl"] - baseline[key]["teacher_kl"] for key in keys]
    return {
        "directions": len(keys),
        "margin_delta": {
            **_summary(margin_delta),
            "positive_count": sum(value > 0 for value in margin_delta),
        },
        "baseline_margin": {
            **_summary([baseline[key]["margin"] for key in keys]),
            "at_least_one_count": sum(baseline[key]["margin"] >= 1 for key in keys),
        },
        "rank4_margin": {
            **_summary([rank4[key]["margin"] for key in keys]),
            "at_least_one_count": sum(rank4[key]["margin"] >= 1 for key in keys),
        },
        "own_nll_degradation": {
            **_summary(nll_delta),
            "above_0_25_count": sum(value > 0.25 for value in nll_delta),
        },
        "teacher_kl_degradation": {
            **_summary(kl_delta),
            "above_0_25_count": sum(value > 0.25 for value in kl_delta),
        },
    }


def _valid_report(
    gates: Mapping[str, Any],
    baseline: Mapping[tuple[str, str], Mapping[str, Any]],
    rank4: Mapping[tuple[str, str], Mapping[str, Any]],
    training: Mapping[str, Any],
    replay: Mapping[str, Any],
    baseline_clipping: Mapping[str, Any],
) -> dict[str, Any]:
    overall = _stats(baseline, rank4)
    by_category = {category: _stats(baseline, rank4, category) for category in CATEGORIES}
    by_variant = {variant: _stats(baseline, rank4, variant) for variant in VARIANTS}
    base_satisfied = overall["baseline_margin"]["at_least_one_count"]
    rank4_satisfied = overall["rank4_margin"]["at_least_one_count"]
    margin_criteria = {
        "positive_margin_delta_count": overall["margin_delta"]["positive_count"]
        >= gates["positive_margin_delta_count_min"],
        "positive_margin_delta_by_category": all(
            by_category[category]["margin_delta"]["positive_count"]
            >= gates["positive_margin_delta_by_category_min"][category]
            for category in CATEGORIES
        ),
        "median_margin_delta": overall["margin_delta"]["median"]
        >= gates["median_margin_delta_min"],
        "category_median_margin_delta": all(
            by_category[category]["margin_delta"]["median"] > 0
            for category in CATEGORIES
        ),
        "rank4_median_margin": overall["rank4_margin"]["median"]
        >= gates["rank4_median_margin_min"],
        "rank4_margin_at_least_one_count": rank4_satisfied
        >= gates["rank4_margin_at_least_one_count_min"],
        "margin_at_least_one_gain": rank4_satisfied - base_satisfied
        >= gates["margin_at_least_one_gain_min"],
        "rank4_margin_at_least_one_each_category": all(
            by_category[category]["rank4_margin"]["at_least_one_count"]
            >= gates["rank4_margin_at_least_one_each_category_min"]
            for category in CATEGORIES
        ),
    }
    preservation: dict[str, bool] = {}
    for metric in ("own_nll_degradation", "teacher_kl_degradation"):
        prefix = "own_nll" if metric.startswith("own") else "teacher_kl"
        preservation[f"{prefix}_median_degradation"] = (
            overall[metric]["median"] <= gates["preservation_median_degradation_max"]
        )
        preservation[f"{prefix}_category_median_degradation"] = all(
            by_category[category][metric]["median"]
            <= gates["preservation_category_median_degradation_max"]
            for category in CATEGORIES
        )
        preservation[f"{prefix}_large_degradation_count"] = (
            overall[metric]["above_0_25_count"]
            <= gates["preservation_degradation_above_0_25_count_max"]
        )
    margin_passed = all(margin_criteria.values())
    preservation_passed = all(preservation.values())
    if margin_passed and preservation_passed:
        classification = "mechanism-supported"
    elif margin_passed:
        classification = "harmful-tradeoff"
    else:
        classification = "margin-failure"
    return {
        "schema": "paired-source-ranking-strength-mechanism-comparison/v1",
        "valid": True,
        "classification": classification,
        "criteria": {
            "margin": margin_criteria,
            "preservation": preservation,
            "all_margin_criteria": margin_passed,
            "all_preservation_criteria": preservation_passed,
            "all_conjunctive_criteria": margin_passed and preservation_passed,
        },
        "statistics": {
            "overall": overall,
            "by_category": by_category,
            "by_variant": by_variant,
            "margin_at_least_one_gain": rank4_satisfied - base_satisfied,
        },
        "baseline_replay": dict(replay),
        "baseline_clipping_context": {
            **dict(baseline_clipping),
            "source": "prospective contract bound to historical actual rows",
            "recomputed_by_this_function": False,
        },
        "rank4_training": dict(training),
        "execution_verification_required": True,
        "lifecycle": {
            "train_only": True,
            "quality_certified": False,
            "promotion_allowed": False,
            "dev_evaluation_allowed": False,
            "heldout_evaluation_allowed": False,
            "route_qualification_allowed": False,
            "fresh_generalization_study_planning_supported": classification
            == "mechanism-supported",
        },
    }


def compare_mechanism(
    contract: Mapping[str, Any],
    baseline_rows: Sequence[Mapping[str, Any]],
    rank4_rows: Sequence[Mapping[str, Any]],
    frozen_baseline_margin_rows: Sequence[Mapping[str, Any]],
    rank4_training_rows: Sequence[Mapping[str, Any]],
    prepared_inventory: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and compare two endpoint diagnostic inventories without side effects."""

    try:
        gates, baseline_clipping = _contract(contract)
        expected, schedule = _prepared_keys(prepared_inventory)
        baseline = _diagnostics(baseline_rows, "rank1", expected)
        rank4 = _diagnostics(rank4_rows, "rank4", expected)
        frozen = _frozen_baseline(frozen_baseline_margin_rows, expected)
        own_deltas = {
            key: abs(baseline[key]["own_nll"] - frozen[key][0]) for key in expected
        }
        margin_deltas = {
            key: abs(baseline[key]["margin"] - frozen[key][1]) for key in expected
        }
        max_own = max(own_deltas.values())
        max_margin = max(margin_deltas.values())
        if max_own > REPLAY_TOLERANCE or max_margin > REPLAY_TOLERANCE:
            raise MechanismComparisonError(
                "rank1 diagnostics do not replay frozen own NLL/margin within 1e-5"
            )
        training = _training(rank4_training_rows, schedule, expected)
        replay = {
            "directions": EXPECTED_DIRECTIONS,
            "tolerance": REPLAY_TOLERANCE,
            "max_abs_own_nll_delta": max_own,
            "max_abs_margin_delta": max_margin,
            "passed": True,
        }
        return _valid_report(
            gates, baseline, rank4, training, replay, baseline_clipping
        )
    except (MechanismComparisonError, KeyError, TypeError) as error:
        return {
            "schema": "paired-source-ranking-strength-mechanism-comparison/v1",
            "valid": False,
            "classification": "validity-failure",
            "validity_errors": [str(error)],
            "criteria": {"all_conjunctive_criteria": False},
            "execution_verification_required": True,
            "lifecycle": {
                "train_only": True,
                "quality_certified": False,
                "promotion_allowed": False,
                "dev_evaluation_allowed": False,
                "heldout_evaluation_allowed": False,
                "route_qualification_allowed": False,
                "fresh_generalization_study_planning_supported": False,
            },
        }
