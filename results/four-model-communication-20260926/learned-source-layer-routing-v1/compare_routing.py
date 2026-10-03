"""Pure-CPU comparison for the prospective learned source-layer routing study."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Mapping, Sequence


ROLES = ("parent", "fixed", "routed")
ARMS = ("fixed", "routed")
SPLITS = ("optimization", "one_use_internal_validation")
CATEGORIES = ("comparison", "lookup", "prose", "relation")
VARIANTS = ("original", "counterfactual")
DIAGNOSTIC_FIELDS = {
    "checkpoint_role", "case_id", "split", "category", "variant",
    "answer_tokens_including_eos", "own_nll", "crossed_nll",
    "physical_source_zero_nll", "margin", "teacher_kl",
    "teacher_answer_argmax_all_match", "teacher_eos_argmax_match",
    "native_exact_eos", "own_exact_eos", "physical_source_zero_exact_eos",
    "physical_source_zero_before_adapter", "mapped_forward_count",
    "teacher_reference_reused",
}
TRAINING_FIELDS = {
    "step", "epoch", "case_id", "category", "arm", "ranking_coefficient",
    "pre_clip_grad_norm", "base_pre_clip_grad_norm", "router_pre_clip_grad_norm",
    "clip_norm", "clip_applied", "route_grad_norm", "route_grad_nonzero",
    "route_grad_nonzero_rows", "route_grad_min_row_norm",
    "route_grad_max_row_norm", "route_projected", "original", "counterfactual",
    "mapped_forward_count", "teacher_forward_count", "optimizer_updates",
}
LOSS_FIELDS = {"loss", "ce", "kl", "mse", "ranking", "own_nll", "crossed_nll", "margin"}
ROUTE_AUDIT_FIELDS = {
    "rows", "columns", "parameters", "minimum", "maximum",
    "maximum_row_sum_error", "changed_coefficients", "maximum_abs_change", "layers",
}
ROUTE_LAYER_FIELDS = {
    "target_layer", "initial_source_layer", "argmax_source_layer",
    "selected_source_mass", "nonzero_source_layers", "l1_change", "entropy_nats",
}
TOLERANCE = 1e-5

GATES = {
    "internal_positive_direction_count_min": 48,
    "internal_positive_pair_count_min": 24,
    "internal_positive_direction_each_category_min": 12,
    "internal_positive_pair_each_category_min": 6,
    "internal_positive_direction_each_variant_min": 24,
    "internal_median_margin_delta_min": 0.10,
    "internal_category_and_variant_median_delta_strictly_positive": True,
    "internal_routed_median_margin_min": 0.25,
    "internal_routed_margin_at_least_one_count_min": 16,
    "internal_margin_at_least_one_gain_min": 12,
    "internal_routed_margin_at_least_one_each_category_min": 1,
    "internal_routed_margin_at_least_one_each_variant_min": 4,
    "preservation_overall_median_degradation_max": 0.05,
    "preservation_category_and_variant_median_degradation_max": 0.10,
    "preservation_degradation_above_0_25_count_max": 6,
    "internal_endpoint_exact_eos_not_below_parent": True,
    "native_exact_eos_count_min": 60,
    "native_exact_eos_each_category_min": 14,
    "native_exact_eos_each_variant_min": 28,
    "optimization_median_margin_delta_strictly_positive": True,
    "routed_training_gradient_and_route_movement_required": True,
}


class RoutingComparisonError(ValueError):
    """Comparison evidence is malformed or not bound to the prospective design."""


def _finite(value: Any, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RoutingComparisonError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise RoutingComparisonError(f"{label} must be finite" + (" and nonnegative" if nonnegative else ""))
    return result


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RoutingComparisonError(f"{label} must be an integer >= {minimum}")
    return value


def _contract(contract: Mapping[str, Any], prepared: Mapping[str, Any]) -> None:
    expected_fields = {
        "schema", "status", "defined_before_outcome_inspection", "gates",
        "prepared_binding", "diagnostic_roles", "primary_split", "training",
        "classifications", "lifecycle",
    }
    lifecycle = {
        "quality_certified": False, "promotion_allowed": False,
        "dev_evaluation_allowed": False, "heldout_evaluation_allowed": False,
        "execution_verification_required": True,
    }
    training = {
        "arms": ["fixed", "routed"], "updates_per_arm": 128, "epochs": 4,
        "ranking_coefficient": 1.0, "clip_norm": 1.0,
        "fixed_router_trainable": False, "routed_router_trainable": True,
    }
    classifications = [
        "invalid", "insufficient-native-reference", "routing-not-exercised",
        "margin-failure", "harmful-tradeoff", "mechanism-supported",
    ]
    binding = contract.get("prepared_binding")
    if (
        set(contract) != expected_fields
        or contract.get("schema") != "learned-source-layer-routing-decision-contract/v1"
        or contract.get("status") != "FROZEN"
        or contract.get("defined_before_outcome_inspection") is not True
        or contract.get("gates") != GATES
        or contract.get("diagnostic_roles") != list(ROLES)
        or contract.get("primary_split") != "one_use_internal_validation"
        or contract.get("training") != training
        or contract.get("classifications") != classifications
        or contract.get("lifecycle") != lifecycle
        or not isinstance(binding, Mapping)
        or set(binding) != {"schema", "prepared_sha256", "case_ids_sha256"}
        or binding.get("schema") != prepared.get("schema")
        or binding.get("prepared_sha256") != prepared.get("prepared_sha256")
        or binding.get("case_ids_sha256")
        != (prepared.get("corpus") or {}).get("case_ids_sha256")
    ):
        raise RoutingComparisonError("decision contract changed or is not bound to prepared-v4")


def _prepared(prepared: Mapping[str, Any]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, list[str]]]:
    if prepared.get("schema") != "learned-source-layer-routing-prepared/v1":
        raise RoutingComparisonError("prepared schema changed")
    pairs = prepared.get("pairs")
    directions = prepared.get("directions")
    selection = prepared.get("selection")
    schedules = prepared.get("schedules")
    if not isinstance(pairs, list) or len(pairs) != 64 or not isinstance(directions, list) or len(directions) != 128:
        raise RoutingComparisonError("prepared inventory must contain 64 pairs and 128 directions")
    if not isinstance(selection, Mapping) or not isinstance(schedules, Mapping):
        raise RoutingComparisonError("prepared selection or schedules missing")
    optimization = selection.get("optimization_case_ids")
    internal = selection.get("internal_validation_case_ids")
    all_ids = selection.get("all_case_ids")
    if not all(isinstance(value, list) for value in (optimization, internal, all_ids)):
        raise RoutingComparisonError("prepared case selections changed")
    assert isinstance(optimization, list) and isinstance(internal, list) and isinstance(all_ids, list)
    if len(optimization) != 32 or len(internal) != 32 or all_ids != optimization + internal:
        raise RoutingComparisonError("prepared split order/counts changed")
    schedule_map: dict[str, list[str]] = {}
    for arm in ARMS:
        schedule = schedules.get(arm)
        if not isinstance(schedule, list) or schedule != optimization * 4:
            raise RoutingComparisonError(f"prepared {arm} schedule changed")
        schedule_map[arm] = list(schedule)
    if schedules.get("epochs") != 4 or schedules.get("updates_per_arm") != 128:
        raise RoutingComparisonError("prepared training counts changed")
    expected: dict[tuple[str, str], dict[str, Any]] = {}
    pair_ids: list[str] = []
    split_category = Counter()
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise RoutingComparisonError("prepared pair is not an object")
        case_id, split, category, variants = (
            pair.get("case_id"), pair.get("split"), pair.get("category"), pair.get("variants")
        )
        if (
            not isinstance(case_id, str) or split not in SPLITS or category not in CATEGORIES
            or not isinstance(variants, Mapping) or set(variants) != set(VARIANTS)
        ):
            raise RoutingComparisonError("prepared pair identity changed")
        pair_ids.append(case_id)
        split_category[(split, category)] += 1
        for variant in VARIANTS:
            detail = variants[variant]
            boundary = detail.get("answer_boundary") if isinstance(detail, Mapping) else None
            count = boundary.get("count") if isinstance(boundary, Mapping) else None
            tokens = _integer(count, f"{case_id}/{variant} answer tokens", minimum=1) + 1
            key = (case_id, variant)
            if key in expected:
                raise RoutingComparisonError(f"duplicate prepared direction {key}")
            expected[key] = {"case_id": case_id, "split": split, "category": category, "variant": variant, "tokens": tokens}
    if pair_ids != all_ids or split_category != Counter({(s, c): 8 for s in SPLITS for c in CATEGORIES}):
        raise RoutingComparisonError("prepared pair ordering or balance changed")
    direction_keys: list[tuple[str, str]] = []
    for row in directions:
        if not isinstance(row, Mapping):
            raise RoutingComparisonError("prepared direction is not an object")
        case_id = row.get("case_id")
        variant = row.get("variant")
        if not isinstance(case_id, str) or not isinstance(variant, str):
            raise RoutingComparisonError("prepared direction key types changed")
        key = (case_id, variant)
        if key not in expected or row.get("split") != expected[key]["split"] or row.get("category") != expected[key]["category"]:
            raise RoutingComparisonError("prepared direction identity changed")
        direction_keys.append(key)
    if direction_keys != list(expected):
        raise RoutingComparisonError("prepared direction order changed")
    return expected, schedule_map


def _diagnostics(rows: Sequence[Mapping[str, Any]], role: str, expected: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    if len(rows) != 128:
        raise RoutingComparisonError(f"{role} diagnostics must contain exactly 128 rows")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping) or set(raw) != DIAGNOSTIC_FIELDS:
            raise RoutingComparisonError(f"{role} diagnostic row {index} fields changed")
        case_id, variant = raw.get("case_id"), raw.get("variant")
        if not isinstance(case_id, str) or not isinstance(variant, str):
            raise RoutingComparisonError(f"{role} diagnostic row {index} key types changed")
        key = (case_id, variant)
        identity = expected.get(key)
        if identity is None or key in result:
            raise RoutingComparisonError(f"{role} diagnostic key invalid or duplicate: {key}")
        if (
            raw.get("checkpoint_role") != role or raw.get("split") != identity["split"]
            or raw.get("category") != identity["category"]
            or raw.get("answer_tokens_including_eos") != identity["tokens"]
            or raw.get("mapped_forward_count") != 3
            or raw.get("physical_source_zero_before_adapter") is not True
            or raw.get("teacher_reference_reused") is not True
        ):
            raise RoutingComparisonError(f"{role} diagnostic identity/control changed for {key}")
        own = _finite(raw.get("own_nll"), f"{role} own_nll {key}", nonnegative=True)
        crossed = _finite(raw.get("crossed_nll"), f"{role} crossed_nll {key}", nonnegative=True)
        zero = _finite(raw.get("physical_source_zero_nll"), f"{role} zero_nll {key}", nonnegative=True)
        margin = _finite(raw.get("margin"), f"{role} margin {key}")
        kl = _finite(raw.get("teacher_kl"), f"{role} teacher_kl {key}", nonnegative=True)
        if abs(margin - (crossed - own)) > TOLERANCE:
            raise RoutingComparisonError(f"{role} margin arithmetic mismatch for {key}")
        bool_fields = (
            "teacher_answer_argmax_all_match", "teacher_eos_argmax_match", "native_exact_eos",
            "own_exact_eos", "physical_source_zero_exact_eos",
        )
        if any(not isinstance(raw.get(field), bool) for field in bool_fields):
            raise RoutingComparisonError(f"{role} exact-EOS evidence changed for {key}")
        native = raw["teacher_answer_argmax_all_match"] and raw["teacher_eos_argmax_match"]
        if raw["native_exact_eos"] is not native:
            raise RoutingComparisonError(f"{role} native exact-EOS arithmetic mismatch for {key}")
        result[key] = {**identity, "own_nll": own, "crossed_nll": crossed, "physical_source_zero_nll": zero, "margin": margin, "teacher_kl": kl, **{field: raw[field] for field in bool_fields}}
    if set(result) != set(expected):
        raise RoutingComparisonError(f"{role} diagnostic inventory incomplete")
    return result


def _training(rows: Sequence[Mapping[str, Any]], arm: str, schedule: Sequence[str], expected: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) != 128:
        raise RoutingComparisonError(f"{arm} training must contain exactly 128 rows")
    route_grad_norms: list[float] = []
    router_preclips: list[float] = []
    for step, raw in enumerate(rows, 1):
        if not isinstance(raw, Mapping) or set(raw) != TRAINING_FIELDS:
            raise RoutingComparisonError(f"{arm} training row {step} fields changed")
        case_id = raw.get("case_id")
        identity = expected.get((case_id, "original")) if isinstance(case_id, str) else None
        if (
            raw.get("step") != step or raw.get("epoch") != 1 + (step - 1) // 32
            or case_id != schedule[step - 1] or identity is None
            or raw.get("category") != identity["category"] or raw.get("arm") != arm
            or raw.get("ranking_coefficient") != 1.0 or raw.get("clip_norm") != 1.0
            or raw.get("mapped_forward_count") != 4 or raw.get("teacher_forward_count") != 2
            or raw.get("optimizer_updates") != 1 or not isinstance(raw.get("clip_applied"), bool)
        ):
            raise RoutingComparisonError(f"{arm} training identity/counts changed at step {step}")
        preclip = _finite(raw.get("pre_clip_grad_norm"), f"{arm} preclip {step}")
        base = _finite(raw.get("base_pre_clip_grad_norm"), f"{arm} base preclip {step}")
        router = _finite(raw.get("router_pre_clip_grad_norm"), f"{arm} router preclip {step}")
        grad = _finite(raw.get("route_grad_norm"), f"{arm} route grad {step}")
        grad_nonzero = _integer(raw.get("route_grad_nonzero"), f"{arm} route grad nonzero {step}")
        nonzero_rows = _integer(raw.get("route_grad_nonzero_rows"), f"{arm} route grad rows {step}")
        min_row = _finite(raw.get("route_grad_min_row_norm"), f"{arm} min row grad {step}")
        max_row = _finite(raw.get("route_grad_max_row_norm"), f"{arm} max row grad {step}")
        if preclip <= 0 or base <= 0 or raw["clip_applied"] is not (preclip > 1.0):
            raise RoutingComparisonError(f"{arm} gradient/clipping evidence changed at step {step}")
        if arm == "fixed":
            if any(value != 0 for value in (router, grad, grad_nonzero, nonzero_rows, min_row, max_row)) or raw.get("route_projected") is not False:
                raise RoutingComparisonError(f"fixed router moved or accumulated gradients at step {step}")
        elif router <= 0 or grad <= 0 or grad_nonzero <= 0 or nonzero_rows != 32 or min_row <= 0 or max_row < min_row or raw.get("route_projected") is not True:
            raise RoutingComparisonError(f"routed gradient did not exercise every target row at step {step}")
        route_grad_norms.append(grad)
        router_preclips.append(router)
        for variant in VARIANTS:
            values = raw.get(variant)
            if not isinstance(values, Mapping) or set(values) != LOSS_FIELDS:
                raise RoutingComparisonError(f"{arm} {variant} losses changed at step {step}")
            parsed = {name: _finite(values.get(name), f"{arm} {variant}.{name} {step}") for name in LOSS_FIELDS}
            own, crossed = parsed["own_nll"], parsed["crossed_nll"]
            if own < 0 or crossed < 0 or parsed["kl"] < 0 or parsed["mse"] < 0:
                raise RoutingComparisonError(f"{arm} losses must be nonnegative at step {step}")
            if abs(parsed["ce"] - own) > TOLERANCE or abs(parsed["margin"] - (crossed - own)) > TOLERANCE:
                raise RoutingComparisonError(f"{arm} CE/margin arithmetic mismatch at step {step}")
            ranking = max(0.0, own - crossed + 1.0)
            loss = (own + parsed["kl"] + 0.02 * parsed["mse"] + ranking) / 2.0
            if abs(parsed["ranking"] - ranking) > TOLERANCE or abs(parsed["loss"] - loss) > TOLERANCE:
                raise RoutingComparisonError(f"{arm} objective arithmetic mismatch at step {step}")
    return {
        "updates": len(rows), "all_route_gradients_finite": True,
        "route_grad_norm_min": min(route_grad_norms),
        "router_pre_clip_grad_norm_min": min(router_preclips),
    }


def _route_audit(raw: Mapping[str, Any], arm: str) -> dict[str, Any]:
    if set(raw) != ROUTE_AUDIT_FIELDS or raw.get("rows") != 32 or raw.get("columns") != 36 or raw.get("parameters") != 1152:
        raise RoutingComparisonError(f"{arm} route audit dimensions/fields changed")
    minimum = _finite(raw.get("minimum"), f"{arm} route minimum")
    maximum = _finite(raw.get("maximum"), f"{arm} route maximum")
    row_error = _finite(raw.get("maximum_row_sum_error"), f"{arm} row sum error", nonnegative=True)
    changed = _integer(raw.get("changed_coefficients"), f"{arm} changed coefficients")
    movement = _finite(raw.get("maximum_abs_change"), f"{arm} maximum route change", nonnegative=True)
    layers = raw.get("layers")
    if minimum < 0 or maximum > 1 + TOLERANCE or row_error > 1e-6 or not isinstance(layers, list) or len(layers) != 32:
        raise RoutingComparisonError(f"{arm} route audit simplex evidence changed")
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping) or set(layer) != ROUTE_LAYER_FIELDS or layer.get("target_layer") != index:
            raise RoutingComparisonError(f"{arm} route layer audit changed at row {index}")
        initial = _integer(layer.get("initial_source_layer"), f"{arm} route row {index} initial source")
        argmax = _integer(layer.get("argmax_source_layer"), f"{arm} route row {index} argmax source")
        nonzero = _integer(layer.get("nonzero_source_layers"), f"{arm} route row {index} nonzero sources", minimum=1)
        mass = _finite(layer.get("selected_source_mass"), f"{arm} route row {index} selected mass", nonnegative=True)
        change = _finite(layer.get("l1_change"), f"{arm} route row {index} l1 change", nonnegative=True)
        _finite(layer.get("entropy_nats"), f"{arm} route row {index} entropy", nonnegative=True)
        if initial >= 36 or argmax >= 36 or nonzero > 36 or mass > 1 + TOLERANCE or change > 2 + TOLERANCE:
            raise RoutingComparisonError(f"{arm} route layer bounds changed at row {index}")
    if arm == "fixed" and (changed != 0 or movement != 0 or any(layer["l1_change"] != 0 for layer in layers)):
        raise RoutingComparisonError("fixed route audit shows movement")
    exercised = changed > 0 and movement > 0 and any(layer["l1_change"] > 0 for layer in layers)
    return {"changed_coefficients": changed, "maximum_abs_change": movement, "exercised": exercised}


def _summary(values: Sequence[float]) -> dict[str, Any]:
    return {"count": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}


def _keys(rows: Mapping[tuple[str, str], Mapping[str, Any]], split: str, selector: str | None = None) -> list[tuple[str, str]]:
    return [key for key, row in rows.items() if row["split"] == split and (selector is None or row["category"] == selector or row["variant"] == selector)]


def _comparison(base: Mapping[tuple[str, str], Mapping[str, Any]], treatment: Mapping[tuple[str, str], Mapping[str, Any]], split: str, selector: str | None = None) -> dict[str, Any]:
    keys = _keys(base, split, selector)
    margin_delta = [treatment[key]["margin"] - base[key]["margin"] for key in keys]
    nll_delta = [treatment[key]["own_nll"] - base[key]["own_nll"] for key in keys]
    kl_delta = [treatment[key]["teacher_kl"] - base[key]["teacher_kl"] for key in keys]
    return {
        "directions": len(keys),
        "margin_delta": {**_summary(margin_delta), "positive_count": sum(value > 0 for value in margin_delta)},
        "own_nll_degradation": {**_summary(nll_delta), "above_0_25_count": sum(value > 0.25 for value in nll_delta)},
        "teacher_kl_degradation": {**_summary(kl_delta), "above_0_25_count": sum(value > 0.25 for value in kl_delta)},
        "base_margin": {**_summary([base[key]["margin"] for key in keys]), "at_least_one_count": sum(base[key]["margin"] >= 1 for key in keys)},
        "treatment_margin": {**_summary([treatment[key]["margin"] for key in keys]), "at_least_one_count": sum(treatment[key]["margin"] >= 1 for key in keys)},
    }


def _strata(base: Mapping[tuple[str, str], Mapping[str, Any]], treatment: Mapping[tuple[str, str], Mapping[str, Any]], split: str) -> dict[str, Any]:
    return {
        "overall": _comparison(base, treatment, split),
        "by_category": {category: _comparison(base, treatment, split, category) for category in CATEGORIES},
        "by_variant": {variant: _comparison(base, treatment, split, variant) for variant in VARIANTS},
    }


def _preservation_criteria(stats: Mapping[str, Any], prefix: str) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for metric in ("own_nll_degradation", "teacher_kl_degradation"):
        name = "own_nll" if metric.startswith("own") else "teacher_kl"
        result[f"{prefix}_{name}_overall_median"] = stats["overall"][metric]["median"] <= 0.05
        result[f"{prefix}_{name}_category_medians"] = all(stats["by_category"][category][metric]["median"] <= 0.10 for category in CATEGORIES)
        result[f"{prefix}_{name}_variant_medians"] = all(stats["by_variant"][variant][metric]["median"] <= 0.10 for variant in VARIANTS)
        result[f"{prefix}_{name}_large_degradation_count"] = stats["overall"][metric]["above_0_25_count"] <= 6
    return result


def _valid_report(parent: Mapping[tuple[str, str], Mapping[str, Any]], fixed: Mapping[tuple[str, str], Mapping[str, Any]], routed: Mapping[tuple[str, str], Mapping[str, Any]], training: Mapping[str, Any], route_audits: Mapping[str, Any]) -> dict[str, Any]:
    split = "one_use_internal_validation"
    primary = _strata(fixed, routed, split)
    fixed_parent = _strata(parent, fixed, split)
    routed_parent = _strata(parent, routed, split)
    optimized = _strata(fixed, routed, "optimization")
    internal_keys = _keys(parent, split)
    native_by_category = {category: sum(parent[key]["native_exact_eos"] for key in _keys(parent, split, category)) for category in CATEGORIES}
    native_by_variant = {variant: sum(parent[key]["native_exact_eos"] for key in _keys(parent, split, variant)) for variant in VARIANTS}
    native_count = sum(parent[key]["native_exact_eos"] for key in internal_keys)
    native_criteria = {
        "overall": native_count >= 60,
        "by_category": all(value >= 14 for value in native_by_category.values()),
        "by_variant": all(value >= 28 for value in native_by_variant.values()),
    }
    positive_pairs = 0
    pair_by_category = Counter()
    for case_id in {key[0] for key in internal_keys}:
        deltas = [routed[(case_id, variant)]["margin"] - fixed[(case_id, variant)]["margin"] for variant in VARIANTS]
        if all(value > 0 for value in deltas):
            positive_pairs += 1
            pair_by_category[routed[(case_id, "original")]["category"]] += 1
    overall = primary["overall"]
    routed_one = overall["treatment_margin"]["at_least_one_count"]
    fixed_one = overall["base_margin"]["at_least_one_count"]
    margin = {
        "positive_directions": overall["margin_delta"]["positive_count"] >= 48,
        "positive_pairs": positive_pairs >= 24,
        "positive_directions_by_category": all(primary["by_category"][category]["margin_delta"]["positive_count"] >= 12 for category in CATEGORIES),
        "positive_pairs_by_category": all(pair_by_category[category] >= 6 for category in CATEGORIES),
        "positive_directions_by_variant": all(primary["by_variant"][variant]["margin_delta"]["positive_count"] >= 24 for variant in VARIANTS),
        "median_margin_delta": overall["margin_delta"]["median"] >= 0.10,
        "category_median_margin_delta": all(primary["by_category"][category]["margin_delta"]["median"] > 0 for category in CATEGORIES),
        "variant_median_margin_delta": all(primary["by_variant"][variant]["margin_delta"]["median"] > 0 for variant in VARIANTS),
        "routed_median_margin": overall["treatment_margin"]["median"] >= 0.25,
        "routed_margin_at_least_one": routed_one >= 16,
        "margin_at_least_one_gain": routed_one - fixed_one >= 12,
        "routed_margin_at_least_one_by_category": all(primary["by_category"][category]["treatment_margin"]["at_least_one_count"] >= 1 for category in CATEGORIES),
        "routed_margin_at_least_one_by_variant": all(primary["by_variant"][variant]["treatment_margin"]["at_least_one_count"] >= 4 for variant in VARIANTS),
    }
    preservation = {}
    preservation.update(_preservation_criteria(primary, "routed_vs_fixed"))
    preservation.update(_preservation_criteria(fixed_parent, "fixed_vs_parent"))
    preservation.update(_preservation_criteria(routed_parent, "routed_vs_parent"))
    exact_counts = {role: sum(rows[key]["own_exact_eos"] for key in internal_keys) for role, rows in (("parent", parent), ("fixed", fixed), ("routed", routed))}
    preservation["fixed_own_exact_eos_not_below_parent"] = exact_counts["fixed"] >= exact_counts["parent"]
    preservation["routed_own_exact_eos_not_below_parent"] = exact_counts["routed"] >= exact_counts["parent"]
    exercise = {
        "fixed_route_unchanged": route_audits["fixed"]["changed_coefficients"] == 0,
        "routed_route_moved": route_audits["routed"]["exercised"] is True,
        "routed_gradients_positive": training["routed"]["route_grad_norm_min"] > 0 and training["routed"]["router_pre_clip_grad_norm_min"] > 0,
        "optimization_median_margin_delta_positive": optimized["overall"]["margin_delta"]["median"] > 0,
    }
    native_pass = all(native_criteria.values())
    exercise_pass = all(exercise.values())
    margin_pass = all(margin.values())
    preservation_pass = all(preservation.values())
    if not native_pass:
        classification = "insufficient-native-reference"
    elif not exercise_pass:
        classification = "routing-not-exercised"
    elif not margin_pass:
        classification = "margin-failure"
    elif not preservation_pass:
        classification = "harmful-tradeoff"
    else:
        classification = "mechanism-supported"
    return {
        "schema": "learned-source-layer-routing-comparison/v1", "valid": True,
        "classification": classification,
        "criteria": {"native_reference": native_criteria, "routing_exercise": exercise, "margin": margin, "preservation": preservation, "all_native_reference": native_pass, "all_routing_exercise": exercise_pass, "all_margin": margin_pass, "all_preservation": preservation_pass, "all_conjunctive": native_pass and exercise_pass and margin_pass and preservation_pass},
        "statistics": {"internal_routed_vs_fixed": primary, "internal_fixed_vs_parent": fixed_parent, "internal_routed_vs_parent": routed_parent, "optimization_routed_vs_fixed": optimized, "positive_pair_count": positive_pairs, "positive_pair_count_by_category": dict(pair_by_category), "margin_at_least_one_gain": routed_one - fixed_one, "native_exact_eos": {"overall": native_count, "by_category": native_by_category, "by_variant": native_by_variant}, "own_exact_eos_by_role": exact_counts, "physical_source_zero": {role: {"nll": _summary([rows[key]["physical_source_zero_nll"] for key in internal_keys]), "exact_eos_count": sum(rows[key]["physical_source_zero_exact_eos"] for key in internal_keys)} for role, rows in (("parent", parent), ("fixed", fixed), ("routed", routed))}},
        "training": dict(training), "route_audits": dict(route_audits),
        "execution_verification_required": True,
        "lifecycle": {"quality_certified": False, "promotion_allowed": False, "dev_evaluation_allowed": False, "heldout_evaluation_allowed": False, "fresh_generalization_study_planning_supported": classification == "mechanism-supported"},
    }


def compare_routing(contract: Mapping[str, Any], parent_rows: Sequence[Mapping[str, Any]], fixed_rows: Sequence[Mapping[str, Any]], routed_rows: Sequence[Mapping[str, Any]], fixed_training_rows: Sequence[Mapping[str, Any]], routed_training_rows: Sequence[Mapping[str, Any]], fixed_route_audit: Mapping[str, Any], routed_route_audit: Mapping[str, Any], prepared_inventory: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and compare the three fixed endpoints without side effects."""
    try:
        _contract(contract, prepared_inventory)
        expected, schedules = _prepared(prepared_inventory)
        endpoints = {"parent": _diagnostics(parent_rows, "parent", expected), "fixed": _diagnostics(fixed_rows, "fixed", expected), "routed": _diagnostics(routed_rows, "routed", expected)}
        for key in expected:
            native = tuple(endpoints[role][key][field] for role in ROLES for field in ("teacher_answer_argmax_all_match", "teacher_eos_argmax_match", "native_exact_eos"))
            if native[:3] != native[3:6] or native[:3] != native[6:9]:
                raise RoutingComparisonError(f"shared native teacher reference changed across roles for {key}")
        training = {arm: _training(rows, arm, schedules[arm], expected) for arm, rows in (("fixed", fixed_training_rows), ("routed", routed_training_rows))}
        route_audits = {"fixed": _route_audit(fixed_route_audit, "fixed"), "routed": _route_audit(routed_route_audit, "routed")}
        return _valid_report(endpoints["parent"], endpoints["fixed"], endpoints["routed"], training, route_audits)
    except (RoutingComparisonError, KeyError, TypeError, ValueError) as error:
        return {"schema": "learned-source-layer-routing-comparison/v1", "valid": False, "classification": "invalid", "validity_errors": [str(error)], "criteria": {"all_conjunctive": False}, "execution_verification_required": True, "lifecycle": {"quality_certified": False, "promotion_allowed": False, "dev_evaluation_allowed": False, "heldout_evaluation_allowed": False, "fresh_generalization_study_planning_supported": False}}


__all__ = ["GATES", "RoutingComparisonError", "compare_routing"]
