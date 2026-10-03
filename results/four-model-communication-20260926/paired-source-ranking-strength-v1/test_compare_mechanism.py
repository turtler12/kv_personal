"""Hostile CPU-only tests for the prospective rank4 mechanism comparator."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any


MODULE_PATH = Path(__file__).with_name("compare_mechanism.py")
SPEC = importlib.util.spec_from_file_location("compare_mechanism", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)


JsonObject = dict[str, Any]
Rows = list[JsonObject]
Fixture = tuple[JsonObject, Rows, Rows, Rows, Rows, JsonObject]


def _contract():
    return copy.deepcopy(
        json.loads(MODULE_PATH.with_name("mechanism-decision-contract-v1.json").read_text())
    )


def _prepared():
    counts = {"comparison": 7, "lookup": 4, "prose": 7, "relation": 11}
    pairs = []
    case_ids = []
    for category, count in counts.items():
        for index in range(count):
            case_id = f"mesh-{category}-{index:02d}"
            case_ids.append(case_id)
            pairs.append(
                {
                    "case_id": case_id,
                    "category": category,
                    "variants": {
                        "original": {"answer_boundary": {"count": 2}},
                        "counterfactual": {"answer_boundary": {"count": 2}},
                    },
                }
            )
    return {
        "pairs": pairs,
        "schedules": {"broad": case_ids * 4},
    }


def _diagnostics(prepared, role, margin=0.0, own_delta=0.0, kl_delta=0.0):
    rows = []
    for pair in prepared["pairs"]:
        for variant in C.VARIANTS:
            own = 0.5 + own_delta
            rows.append(
                {
                    "checkpoint_role": role,
                    "case_id": pair["case_id"],
                    "category": pair["category"],
                    "variant": variant,
                    "answer_tokens_including_eos": 3,
                    "own_nll": own,
                    "crossed_nll": own + margin,
                    "margin": margin,
                    "teacher_kl": 0.4 + kl_delta,
                }
            )
    return rows


def _frozen(baseline):
    return [
        {key: value for key, value in row.items() if key != "checkpoint_role" and key != "teacher_kl"}
        for row in baseline
    ]


def _training(prepared):
    rows = []
    for step, case_id in enumerate(prepared["schedules"]["broad"], 1):
        metric = {
            "ce": 0.5,
            "kl": 0.4,
            "mse": 0.3,
            "ranking": 0.8,
            "loss": 2.053,
            "own_nll": 0.5,
            "crossed_nll": 0.7,
            "margin": 0.2,
        }
        rows.append(
            {
                "step": step,
                "epoch": 1 + (step - 1) // 29,
                "case_id": case_id,
                "category": case_id.split("-")[1],
                "arm": "rank4",
                "ranking_coefficient": 4.0,
                "ranking_margin": 1.0,
                "optimizer_updates": 1,
                "pre_clip_grad_norm": 2.0 if step <= 100 else 0.5,
                "clip_norm": 1.0,
                "clip_applied": step <= 100,
                "clip_scale": 1.0 / (2.0 + 1e-6) if step <= 100 else 1.0,
                "mapped_forward_count": 4,
                "teacher_forward_count": 2,
                "original": dict(metric),
                "counterfactual": dict(metric),
            }
        )
    return rows


def _fixture(
    rank4_margin: float = 1.2,
    own_delta: float = 0.0,
    kl_delta: float = 0.0,
) -> Fixture:
    prepared = _prepared()
    baseline = _diagnostics(prepared, "rank1")
    rank4 = _diagnostics(
        prepared,
        "rank4",
        margin=rank4_margin,
        own_delta=own_delta,
        kl_delta=kl_delta,
    )
    return (
        _contract(),
        baseline,
        rank4,
        _frozen(baseline),
        _training(prepared),
        prepared,
    )


def _compare(fixture: Fixture):
    return C.compare_mechanism(*fixture)


def test_mechanism_supported_reports_all_strata_and_actual_clipping_context():
    result = _compare(_fixture())

    assert result["valid"] is True
    assert result["classification"] == "mechanism-supported"
    assert result["criteria"]["all_conjunctive_criteria"] is True
    assert result["statistics"]["overall"]["directions"] == 58
    assert {
        category: value["directions"]
        for category, value in result["statistics"]["by_category"].items()
    } == {"comparison": 14, "lookup": 8, "prose": 14, "relation": 22}
    assert {
        variant: value["directions"]
        for variant, value in result["statistics"]["by_variant"].items()
    } == {"original": 29, "counterfactual": 29}
    assert result["rank4_training"]["pre_clip_norm_above_clip_count"] == 100
    assert result["rank4_training"]["pre_clip_norm_below_clip_count"] == 16
    assert result["rank4_training"]["pre_clip_norm_finite_count"] == 116
    assert result["rank4_training"]["clip_applied_count"] == 100
    assert result["baseline_clipping_context"]["pre_clip_norm_above_clip_count"] == 116
    assert result["baseline_clipping_context"]["recomputed_by_this_function"] is False
    assert result["execution_verification_required"] is True
    assert result["lifecycle"]["promotion_allowed"] is False
    assert result["lifecycle"]["dev_evaluation_allowed"] is False


def test_margin_failure_is_distinct_from_harmful_tradeoff():
    margin_failure = _compare(_fixture(rank4_margin=0.05))
    harmful = _compare(_fixture(own_delta=0.30, kl_delta=0.30))

    assert margin_failure["classification"] == "margin-failure"
    assert margin_failure["criteria"]["all_margin_criteria"] is False
    assert harmful["classification"] == "harmful-tradeoff"
    assert harmful["criteria"]["all_margin_criteria"] is True
    assert harmful["criteria"]["all_preservation_criteria"] is False


def test_thresholds_are_inclusive_but_positive_delta_is_strict():
    contract, baseline, rank4, frozen, training, prepared = _fixture(rank4_margin=0.10)
    fixture = (contract, baseline, rank4, frozen, training, prepared)
    result = _compare(fixture)
    assert result["criteria"]["margin"]["median_margin_delta"] is True

    for row in rank4[:12]:
        row["crossed_nll"] = row["own_nll"]
        row["margin"] = 0.0
    result = _compare(fixture)
    assert result["statistics"]["overall"]["margin_delta"]["positive_count"] == 46
    assert result["criteria"]["margin"]["positive_margin_delta_count"] is True


def test_baseline_replay_mismatch_is_validity_failure():
    contract, baseline, rank4, frozen, training, prepared = _fixture()
    frozen[0]["own_nll"] += 2e-5
    frozen[0]["crossed_nll"] += 2e-5

    result = _compare((contract, baseline, rank4, frozen, training, prepared))

    assert result["valid"] is False
    assert result["classification"] == "validity-failure"
    assert "do not replay" in result["validity_errors"][0]


def test_duplicate_direction_and_nonfinite_kl_fail_validity():
    contract, baseline, rank4, frozen, training, prepared = _fixture()
    rank4[-1] = dict(rank4[0])
    assert _compare((contract, baseline, rank4, frozen, training, prepared))[
        "classification"
    ] == "validity-failure"

    contract, baseline, rank4, frozen, training, prepared = _fixture()
    baseline[0]["teacher_kl"] = float("nan")
    result = _compare((contract, baseline, rank4, frozen, training, prepared))
    assert result["classification"] == "validity-failure"
    assert "finite" in result["validity_errors"][0]


def test_wrong_category_token_count_and_margin_arithmetic_fail_validity():
    for field, value in (
        ("category", "lookup"),
        ("answer_tokens_including_eos", 2),
        ("margin", 9.0),
    ):
        contract, baseline, rank4, frozen, training, prepared = _fixture()
        rank4[0][field] = value
        assert _compare((contract, baseline, rank4, frozen, training, prepared))[
            "classification"
        ] == "validity-failure"

    contract, baseline, rank4, frozen, training, prepared = _fixture()
    rank4[0]["unexpected"] = 1
    result = _compare((contract, baseline, rank4, frozen, training, prepared))
    assert result["classification"] == "validity-failure"
    assert "fields changed" in result["validity_errors"][0]


def test_training_schedule_coefficient_and_preclip_norm_are_bound():
    mutations = (
        ("case_id", "unknown-case"),
        ("ranking_coefficient", 1.0),
        ("pre_clip_grad_norm", float("inf")),
        ("clip_applied", False),
        ("clip_scale", 0.75),
    )
    for field, value in mutations:
        contract, baseline, rank4, frozen, training, prepared = _fixture()
        training[17][field] = value
        result = _compare((contract, baseline, rank4, frozen, training, prepared))
        assert result["classification"] == "validity-failure"


def test_prepared_schedule_is_required_and_is_four_exact_ordered_passes():
    contract, baseline, rank4, frozen, training, prepared = _fixture()
    del prepared["schedules"]
    result = _compare((contract, baseline, rank4, frozen, training, prepared))
    assert result["classification"] == "validity-failure"
    assert "schedules" in result["validity_errors"][0]

    contract, baseline, rank4, frozen, training, prepared = _fixture()
    schedule = prepared["schedules"]["broad"]
    schedule[0], schedule[1] = schedule[1], schedule[0]
    training[0]["case_id"], training[1]["case_id"] = (
        training[1]["case_id"],
        training[0]["case_id"],
    )
    result = _compare((contract, baseline, rank4, frozen, training, prepared))
    assert result["classification"] == "validity-failure"
    assert "four exact passes" in result["validity_errors"][0]


def test_training_component_arithmetic_is_replayed_for_each_variant():
    for variant, field, value in (
        ("original", "ce", 888.0),
        ("counterfactual", "ranking", 999.0),
        ("original", "loss", 999.0),
    ):
        contract, baseline, rank4, frozen, training, prepared = _fixture()
        training[12][variant][field] = value
        result = _compare((contract, baseline, rank4, frozen, training, prepared))
        assert result["classification"] == "validity-failure"
        assert "mismatch" in result["validity_errors"][0]


def test_contract_and_prepared_inventory_are_prospective_and_exact():
    contract, baseline, rank4, frozen, training, prepared = _fixture()
    contract["gates"]["median_margin_delta_min"] = 0.09
    assert _compare((contract, baseline, rank4, frozen, training, prepared))[
        "classification"
    ] == "validity-failure"

    contract, baseline, rank4, frozen, training, prepared = _fixture()
    prepared["pairs"][0]["variants"]["original"]["answer_boundary"]["count"] = 3
    result = _compare((contract, baseline, rank4, frozen, training, prepared))
    assert result["classification"] == "validity-failure"
    assert "token-count mismatch" in result["validity_errors"][0]


def test_every_prospective_contract_section_is_bound():
    mutations = (
        ("coefficients", "rank4", 3.0),
        ("optimizer", "learning_rate", 4e-5),
        ("replay", "absolute_tolerance", 1e-4),
        ("inventory", "training_updates", 115),
        ("source_bindings", "parent_sha256", "0" * 64),
    )
    for section, field, value in mutations:
        contract, baseline, rank4, frozen, training, prepared = _fixture()
        contract[section][field] = value
        result = _compare((contract, baseline, rank4, frozen, training, prepared))
        assert result["classification"] == "validity-failure"
        assert "contract changed" in result["validity_errors"][0]

    for field, value in (
        ("preservation_metrics", ["own_nll"]),
        ("experiment", "adaptive replacement"),
        ("interpretation", {}),
    ):
        contract, baseline, rank4, frozen, training, prepared = _fixture()
        contract[field] = value
        result = _compare((contract, baseline, rank4, frozen, training, prepared))
        assert result["classification"] == "validity-failure"

    contract, baseline, rank4, frozen, training, prepared = _fixture()
    contract["unexpected"] = True
    result = _compare((contract, baseline, rank4, frozen, training, prepared))
    assert result["classification"] == "validity-failure"
