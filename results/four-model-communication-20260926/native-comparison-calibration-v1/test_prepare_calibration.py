from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "native_comparison_calibration_prepare", HERE / "prepare_calibration.py"
)
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def saved() -> dict[str, Any]:
    return json.loads((HERE / "calibration-v1.json").read_text())


def test_saved_payload_has_exact_balance_novelty_and_hash() -> None:
    payload = saved()
    assert prepare.validate_payload(payload) == {
        "case_count": 72,
        "direction_count": 144,
        "semantic_pair_count": 24,
        "layout_case_counts": {layout: 24 for layout in prepare.LAYOUTS},
        "row_count_cases_per_layout": {"8": 8, "16": 8, "32": 8},
        "answer_count_per_color_per_layout_variant": 3,
    }
    assert payload["novelty_audit"]["prior_case_occurrences"] == 6314
    assert payload["novelty_audit"]["overlap_counts"] == {
        "ids": 0, "keys": 0, "documents": 0, "questions": 0, "templates": 0,
    }
    assert prepare.build_payload()["calibration_sha256"] == payload["calibration_sha256"]


def test_labels_are_unique_eligible_maxima_and_layouts_share_semantics() -> None:
    payload = saved()
    groups: dict[str, list[dict[str, Any]]] = {}
    for wrapper in payload["cases"]:
        case = wrapper["case"]
        assert prepare.recompute_gold(case["records"]) == case["answer"]
        assert prepare.recompute_gold(case["counterfactual_records"]) == case["counterfactual_answer"]
        assert case["answer"] != case["counterfactual_answer"]
        for field in ("records", "counterfactual_records"):
            eligible = [row for row in case[field] if row["candidate"]]
            assert len(eligible) == 8
            assert len({row["score"] for row in eligible}) == 8
        groups.setdefault(wrapper["semantic_pair_id"], []).append(wrapper)
    assert len(groups) == 24
    for rows in groups.values():
        assert {row["layout_id"] for row in rows} == set(prepare.LAYOUTS)
        assert len({row["semantic_sha256"] for row in rows}) == 1
        assert len({json.dumps(row["case"]["records"], sort_keys=True) for row in rows}) == 1
        assert len({row["case"]["document"] for row in rows}) == 3


def test_payload_rejects_label_semantic_and_inventory_mutations() -> None:
    for mutation, match in (
        (lambda value: value["cases"][0]["case"].__setitem__("answer", "umber"), "wrapper"),
        (lambda value: value["cases"][1].__setitem__("semantic_sha256", "0" * 64), "hash"),
        (lambda value: value["cases"].pop(), "envelope"),
    ):
        payload = saved()
        mutation(payload)
        body = dict(payload)
        body.pop("calibration_sha256", None)
        payload["calibration_sha256"] = prepare.canonical_sha256(body)
        with pytest.raises(prepare.CalibrationError, match=match):
            prepare.validate_payload(payload)


def rows_for(payload: dict[str, Any], *, exact: dict[str, int]) -> list[dict[str, Any]]:
    rows = []
    seen = {layout: 0 for layout in prepare.LAYOUTS}
    for wrapper in payload["cases"]:
        for variant in prepare.VARIANTS:
            layout = wrapper["layout_id"]
            passed = seen[layout] < exact[layout]
            seen[layout] += 1
            rows.append({
                "case_id": wrapper["case_id"],
                "layout_id": layout,
                "semantic_pair_id": wrapper["semantic_pair_id"],
                "variant": variant,
                "record_count": wrapper["record_count"],
                "teacher_exact_eos": passed,
                "greedy_exact_answer": passed,
                "terminated": passed,
                "exact_eos": passed,
                "extra_runtime_evidence": {"preserved": True},
            })
    return rows


def test_summary_applies_frozen_floor_and_deterministic_choice_without_pruning() -> None:
    payload = saved()
    rows = rows_for(payload, exact={"reference": 48, "sections": 48, "table": 43})
    summary = prepare.summarize_rows(payload, rows)
    assert summary["qualifying_layouts"] == ["reference", "sections"]
    assert summary["selected_layout"] == "reference"
    assert summary["posthoc_rows_dropped"] == 0
    assert summary["rows"] == 144
    assert summary["quality_certified"] is False
    assert summary["fresh_full_cohort_native_preflight_required_before_training"] is True
    failed = prepare.summarize_rows(
        payload, rows_for(payload, exact={layout: 13 for layout in prepare.LAYOUTS})
    )
    assert failed["selected_layout"] is None
    assert failed["if_ineligible"] == "stop_without_training"


def test_summary_rejects_missing_duplicate_and_inconsistent_gate_rows() -> None:
    payload = saved()
    valid = rows_for(payload, exact={layout: 48 for layout in prepare.LAYOUTS})
    with pytest.raises(prepare.CalibrationError, match="count"):
        prepare.summarize_rows(payload, valid[:-1])
    duplicate = copy.deepcopy(valid)
    duplicate[1] = copy.deepcopy(duplicate[0])
    with pytest.raises(prepare.CalibrationError, match="identity"):
        prepare.summarize_rows(payload, duplicate)
    inconsistent = copy.deepcopy(valid)
    inconsistent[0]["teacher_exact_eos"] = False
    with pytest.raises(prepare.CalibrationError, match="identity or gate"):
        prepare.summarize_rows(payload, inconsistent)

    wrong_count = copy.deepcopy(valid)
    wrong_count[0]["record_count"] = 16
    with pytest.raises(prepare.CalibrationError, match="identity or gate"):
        prepare.summarize_rows(payload, wrong_count)


def test_summary_accepts_unterminated_nonexact_result() -> None:
    payload = saved()
    rows = rows_for(payload, exact={layout: 48 for layout in prepare.LAYOUTS})
    rows[0]["terminated"] = False
    rows[0]["exact_eos"] = False
    summary = prepare.summarize_rows(payload, rows)
    assert summary["exact_eos_by_layout"]["reference"] == 47


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) for character in text]


class FakeRenderer:
    @staticmethod
    def render_case(tokenizer: CharacterTokenizer, case: dict[str, Any], *, counterfactual: bool):
        document = case["counterfactual_document"] if counterfactual else case["document"]
        prefix = case["instruction"] + "\n" + document
        suffix = "\n" + case["question"]
        empty = case["instruction"] + "\n" + case["question"]
        return {
            "prefix": prefix, "suffix": suffix, "empty": empty,
            "prefix_ids": tokenizer.encode(prefix, add_special_tokens=False),
            "suffix_ids": tokenizer.encode(suffix, add_special_tokens=False),
            "empty_ids": tokenizer.encode(empty, add_special_tokens=False),
        }


def test_render_contract_accepts_nested_runtime_case_and_rejects_boundary_drift() -> None:
    case = saved()["cases"][0]["case"]
    evidence = prepare.validate_rendered_case(case, FakeRenderer, CharacterTokenizer())
    assert evidence["original"]["prefix_count"] == evidence["counterfactual"]["prefix_count"]
    assert evidence["original"]["answer_count"] > 0

    class BrokenTokenizer(CharacterTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            values = super().encode(text, add_special_tokens=add_special_tokens)
            return [999, *values] if text.endswith(case["answer"]) else values

    with pytest.raises(prepare.CalibrationError, match="answer changes"):
        prepare.validate_rendered_case(case, FakeRenderer, BrokenTokenizer())
