"""Hostile pure-CPU tests for the prospective routing comparator."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("compare_routing", HERE / "compare_routing.py")
assert SPEC is not None and SPEC.loader is not None
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)

Json = dict[str, Any]
Rows = list[Json]
Fixture = tuple[Json, Rows, Rows, Rows, Rows, Rows, Json, Json, Json]


def _prepared() -> Json:
    return json.loads((HERE / "prepared-v4.json").read_text())


def _contract() -> Json:
    return json.loads((HERE / "decision-contract-v1.json").read_text())


def _diagnostics(prepared: Json, role: str, *, internal_margin: float, optimization_margin: float, own_delta: float = 0.0, kl_delta: float = 0.0) -> Rows:
    rows = []
    for direction in prepared["directions"]:
        margin = internal_margin if direction["split"] == "one_use_internal_validation" else optimization_margin
        own = 0.5 + own_delta
        rows.append({
            "checkpoint_role": role,
            "case_id": direction["case_id"],
            "split": direction["split"],
            "category": direction["category"],
            "variant": direction["variant"],
            "answer_tokens_including_eos": direction["answer_boundary"]["count"] + 1,
            "own_nll": own,
            "crossed_nll": own + margin,
            "physical_source_zero_nll": 1.5,
            "margin": margin,
            "teacher_kl": 0.4 + kl_delta,
            "teacher_answer_argmax_all_match": True,
            "teacher_eos_argmax_match": True,
            "native_exact_eos": True,
            "own_exact_eos": True,
            "physical_source_zero_exact_eos": False,
            "physical_source_zero_before_adapter": True,
            "mapped_forward_count": 3,
            "teacher_reference_reused": True,
        })
    return rows


def _losses() -> Json:
    own, crossed, kl, mse = 0.5, 0.7, 0.4, 0.3
    ranking = max(0.0, own - crossed + 1.0)
    return {"own_nll": own, "crossed_nll": crossed, "margin": crossed - own, "ce": own, "kl": kl, "mse": mse, "ranking": ranking, "loss": (own + kl + 0.02 * mse + ranking) / 2.0}


def _training(prepared: Json, arm: str) -> Rows:
    result = []
    for step, case_id in enumerate(prepared["schedules"][arm], 1):
        category = next(pair["category"] for pair in prepared["pairs"] if pair["case_id"] == case_id)
        routed = arm == "routed"
        result.append({
            "step": step, "epoch": 1 + (step - 1) // 32, "case_id": case_id,
            "category": category, "arm": arm, "ranking_coefficient": 1.0,
            "pre_clip_grad_norm": 2.0, "base_pre_clip_grad_norm": 1.0,
            "router_pre_clip_grad_norm": 0.5 if routed else 0.0, "clip_norm": 1.0,
            "clip_applied": True, "route_grad_norm": 0.4 if routed else 0.0,
            "route_grad_nonzero": 64 if routed else 0,
            "route_grad_nonzero_rows": 32 if routed else 0,
            "route_grad_min_row_norm": 0.01 if routed else 0.0,
            "route_grad_max_row_norm": 0.2 if routed else 0.0,
            "route_projected": routed, "original": _losses(), "counterfactual": _losses(),
            "mapped_forward_count": 4, "teacher_forward_count": 2, "optimizer_updates": 1,
        })
    return result


def _route_audit(arm: str) -> Json:
    routed = arm == "routed"
    layers = [{
        "target_layer": index, "initial_source_layer": index,
        "argmax_source_layer": index, "selected_source_mass": 0.9 if routed else 1.0,
        "nonzero_source_layers": 2 if routed else 1,
        "l1_change": 0.2 if routed else 0.0, "entropy_nats": 0.1 if routed else 0.0,
    } for index in range(32)]
    return {"rows": 32, "columns": 36, "parameters": 1152, "minimum": 0.0,
            "maximum": 0.9 if routed else 1.0, "maximum_row_sum_error": 0.0,
            "changed_coefficients": 64 if routed else 0,
            "maximum_abs_change": 0.1 if routed else 0.0, "layers": layers}


def _fixture() -> Fixture:
    prepared = _prepared()
    return (_contract(), _diagnostics(prepared, "parent", internal_margin=0.0, optimization_margin=0.0),
            _diagnostics(prepared, "fixed", internal_margin=0.0, optimization_margin=0.0),
            _diagnostics(prepared, "routed", internal_margin=1.2, optimization_margin=0.2),
            _training(prepared, "fixed"), _training(prepared, "routed"),
            _route_audit("fixed"), _route_audit("routed"), prepared)


def _compare(fixture: Fixture) -> Json:
    return C.compare_routing(*fixture)


def test_supported_fixture_recomputes_manual_statistics_and_lifecycle() -> None:
    result = _compare(_fixture())
    assert result["valid"] is True
    assert result["classification"] == "mechanism-supported"
    assert result["criteria"]["all_conjunctive"] is True
    stats = result["statistics"]
    assert stats["internal_routed_vs_fixed"]["overall"]["directions"] == 64
    assert stats["internal_routed_vs_fixed"]["overall"]["margin_delta"]["median"] == 1.2
    assert stats["positive_pair_count"] == 32
    assert stats["positive_pair_count_by_category"] == {category: 8 for category in C.CATEGORIES}
    assert stats["margin_at_least_one_gain"] == 64
    assert stats["native_exact_eos"]["overall"] == 64
    assert stats["physical_source_zero"]["routed"]["exact_eos_count"] == 0
    assert result["lifecycle"]["quality_certified"] is False
    assert result["lifecycle"]["promotion_allowed"] is False
    assert result["lifecycle"]["dev_evaluation_allowed"] is False


def test_classification_priority_native_then_exercise_then_margin_then_harm() -> None:
    fixture = _fixture()
    for row in [row for row in fixture[1] if row["split"] == "one_use_internal_validation"][:5]:
        row["teacher_answer_argmax_all_match"] = False
        row["native_exact_eos"] = False
    for rows in (fixture[2], fixture[3]):
        for row in [row for row in rows if row["split"] == "one_use_internal_validation"][:5]:
            row["teacher_answer_argmax_all_match"] = False
            row["native_exact_eos"] = False
    assert _compare(fixture)["classification"] == "insufficient-native-reference"

    fixture = _fixture()
    fixture[7]["changed_coefficients"] = 0
    fixture[7]["maximum_abs_change"] = 0.0
    for layer in fixture[7]["layers"]:
        layer["l1_change"] = 0.0
    assert _compare(fixture)["classification"] == "routing-not-exercised"

    fixture = _fixture()
    for row in fixture[3]:
        if row["split"] == "one_use_internal_validation":
            row["crossed_nll"] = row["own_nll"] + 0.05
            row["margin"] = 0.05
    assert _compare(fixture)["classification"] == "margin-failure"

    fixture = _fixture()
    for row in fixture[3]:
        if row["split"] == "one_use_internal_validation":
            row["own_nll"] += 0.3
            row["crossed_nll"] += 0.3
            row["teacher_kl"] += 0.3
    assert _compare(fixture)["classification"] == "harmful-tradeoff"


def test_pair_gate_requires_both_directions_and_variant_gate_is_separate() -> None:
    fixture = _fixture()
    internal_original = [row for row in fixture[3] if row["split"] == "one_use_internal_validation" and row["variant"] == "original"]
    for row in internal_original[:9]:
        row["crossed_nll"] = row["own_nll"]
        row["margin"] = 0.0
    result = _compare(fixture)
    assert result["statistics"]["internal_routed_vs_fixed"]["overall"]["margin_delta"]["positive_count"] == 55
    assert result["statistics"]["positive_pair_count"] == 23
    assert result["criteria"]["margin"]["positive_directions"] is True
    assert result["criteria"]["margin"]["positive_pairs"] is False
    assert result["classification"] == "margin-failure"


def test_each_arm_parent_preservation_and_own_exact_eos_are_conjunctive() -> None:
    fixture = _fixture()
    for row in fixture[2]:
        if row["split"] == "one_use_internal_validation":
            row["own_nll"] += 0.3
            row["crossed_nll"] += 0.3
            row["teacher_kl"] += 0.3
    for row in fixture[3]:
        if row["split"] == "one_use_internal_validation":
            row["own_nll"] += 0.3
            row["crossed_nll"] += 0.3
            row["teacher_kl"] += 0.3
    result = _compare(fixture)
    assert result["criteria"]["preservation"]["routed_vs_fixed_own_nll_overall_median"] is True
    assert result["criteria"]["preservation"]["fixed_vs_parent_own_nll_overall_median"] is False
    assert result["classification"] == "harmful-tradeoff"

    fixture = _fixture()
    fixture[3][64]["own_exact_eos"] = False
    result = _compare(fixture)
    assert result["criteria"]["preservation"]["routed_own_exact_eos_not_below_parent"] is False


def test_invalid_rows_fail_closed_for_duplicates_nonfinite_and_arithmetic() -> None:
    fixture = _fixture()
    fixture[3][-1] = copy.deepcopy(fixture[3][0])
    assert _compare(fixture)["classification"] == "invalid"

    fixture = _fixture()
    fixture[3][0]["teacher_kl"] = float("nan")
    assert _compare(fixture)["classification"] == "invalid"

    fixture = _fixture()
    fixture[3][0]["margin"] += 0.01
    assert _compare(fixture)["classification"] == "invalid"

    fixture = _fixture()
    del fixture[3][0]["physical_source_zero_exact_eos"]
    assert _compare(fixture)["classification"] == "invalid"


def test_training_schedule_objective_and_all_row_route_gradient_are_bound() -> None:
    for mutate in ("schedule", "objective", "gradient", "fixed-gradient"):
        fixture = _fixture()
        if mutate == "schedule":
            fixture[5][0]["case_id"] = "unknown"
        elif mutate == "objective":
            fixture[5][0]["original"]["loss"] = 999.0
        elif mutate == "gradient":
            fixture[5][0]["route_grad_nonzero_rows"] = 31
        else:
            fixture[4][0]["route_grad_norm"] = 0.1
        assert _compare(fixture)["classification"] == "invalid"


def test_contract_and_prepared_inventory_are_exactly_bound() -> None:
    fixture = _fixture()
    fixture[0]["gates"]["native_exact_eos_count_min"] = 59
    assert _compare(fixture)["classification"] == "invalid"

    fixture = _fixture()
    fixture[8]["schedules"]["routed"] = list(reversed(fixture[8]["schedules"]["routed"]))
    assert _compare(fixture)["classification"] == "invalid"


def test_unfrozen_contract_is_rejected():
    prepared = _prepared()
    contract = json.loads((HERE / "decision-contract-DRAFT.json").read_text())
    try:
        C._contract(contract, prepared)
    except C.RoutingComparisonError:
        return
    raise AssertionError("draft contract unexpectedly accepted")
