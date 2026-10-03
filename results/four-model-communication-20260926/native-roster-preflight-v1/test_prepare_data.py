from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("native_roster_prepare", HERE / "prepare_data.py")
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def saved() -> dict[str, Any]:
    return json.loads((HERE / "cases-v1.json").read_text())


def rehash(payload: dict[str, Any]) -> None:
    body = dict(payload)
    body.pop("payload_sha256", None)
    payload["payload_sha256"] = prepare.canonical_sha256(body)


def rows_for(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "model_id": model,
            "case_id": wrapper["case_id"],
            "split": wrapper["split"],
            "category": wrapper["category"],
            "record_count": wrapper["record_count"],
            "variant": variant,
            "teacher_exact_eos": True,
            "greedy_exact_answer": True,
            "terminated": True,
            "greedy_primary_eos": True,
            "exact_eos": True,
            "extra_runtime_evidence": {"preserved": True},
        }
        for model in prepare.ROSTER
        for wrapper in payload["cases"]
        for variant in prepare.VARIANTS
    ]


def test_saved_payload_is_deterministic_balanced_and_novel() -> None:
    payload = saved()
    assert prepare.validate_payload(payload) == {
        "semantic_pairs": 64,
        "directions": 128,
        "split_case_counts": {split: 32 for split in prepare.SPLITS},
        "category_cases_per_split": {category: 8 for category in prepare.CATEGORIES},
        "record_counts_per_split_category": {"8": 3, "16": 3, "32": 2},
        "recipients": 4,
        "recipient_directions": 512,
        "parity_semantic_pairs": 4,
        "parity_directions": 8,
        "parity_recipient_directions": 32,
    }
    assert payload["novelty_audit"]["prior_case_occurrences"] == 6386
    assert payload["novelty_audit"]["overlap_counts"] == {
        "ids": 0,
        "documents": 0,
        "keys_and_links": 0,
        "questions": 0,
        "template_structures": 0,
    }
    assert prepare.build_payload()["payload_sha256"] == payload["payload_sha256"]


def test_wrappers_gold_balance_unsorted_comparisons_and_fresh_parity() -> None:
    payload = saved()
    main_ids = {wrapper["case_id"] for wrapper in payload["cases"]}
    main_documents = {
        wrapper["case"][field]
        for wrapper in payload["cases"]
        for field in ("document", "counterfactual_document")
    }
    main_questions = {wrapper["case"]["question"] for wrapper in payload["cases"]}
    assert len(main_ids) == 64
    assert {wrapper["category"] for wrapper in payload["parity_cases"]} == set(prepare.CATEGORIES)
    for wrapper in [*payload["cases"], *payload["parity_cases"]]:
        assert set(wrapper) == prepare.WRAPPER_FIELDS
        case = wrapper["case"]
        assert wrapper["case_id"] == case["id"]
        assert prepare.recompute_gold(case["category"], case["records"]) == case["answer"]
        assert prepare.recompute_gold(case["category"], case["counterfactual_records"]) == case["counterfactual_answer"]
        assert case["answer"] != case["counterfactual_answer"]
        if case["category"] == "comparison":
            scores = [record["score"] for record in case["records"][:8]]
            assert scores != sorted(scores)
            assert scores != sorted(scores, reverse=True)
    for wrapper in payload["parity_cases"]:
        case = wrapper["case"]
        assert wrapper["split"] == "parity"
        assert wrapper["case_id"] not in main_ids
        assert case["document"] not in main_documents
        assert case["counterfactual_document"] not in main_documents
        assert case["question"] not in main_questions


def test_payload_rejects_semantic_balance_gate_and_parity_mutations() -> None:
    mutations = [
        lambda value: value["cases"][0]["case"].__setitem__("answer", "umber"),
        lambda value: value["cases"][0].__setitem__("record_count", 16),
        lambda value: value["native_gate"].__setitem__("minimum_exact_eos_per_split", 59),
        lambda value: value["parity_cases"][0].__setitem__("split", "optimization"),
    ]
    for mutation in mutations:
        payload = saved()
        mutation(payload)
        rehash(payload)
        with pytest.raises(prepare.DataError):
            prepare.validate_payload(payload)


def test_summary_applies_all_gates_and_frozen_priority_without_order_dependence() -> None:
    payload = saved()
    rows = rows_for(payload)
    rows.reverse()
    summary = prepare.summarize_rows(payload, rows)
    assert summary["all_four_recipients_passed"] is True
    assert summary["selected_recipient"] == "granite"
    assert summary["bridge_training_eligible"] is True

    degraded = rows_for(payload)
    failures = [
        row for row in degraded
        if row["model_id"] == "granite" and row["split"] == "optimization"
        and row["category"] == "comparison"
    ][:3]
    for row in failures:
        row.update(teacher_exact_eos=False, exact_eos=False)
    summary = prepare.summarize_rows(payload, degraded)
    assert summary["recipient_reports"]["granite"]["native_gate_passed"] is False
    assert summary["selected_recipient"] == "olmo2"


def test_summary_rejects_alternate_eos_wrong_count_duplicate_and_missing() -> None:
    payload = saved()
    valid = rows_for(payload)
    alternate_eos = copy.deepcopy(valid)
    alternate_eos[0]["greedy_primary_eos"] = False
    alternate_eos[0]["exact_eos"] = False
    summary = prepare.summarize_rows(payload, alternate_eos)
    assert summary["recipient_reports"]["granite"]["exact_eos_by_split"]["optimization"] == 63

    inconsistent = copy.deepcopy(valid)
    inconsistent[0]["greedy_primary_eos"] = False
    with pytest.raises(prepare.DataError, match="identity or gate"):
        prepare.summarize_rows(payload, inconsistent)
    wrong_count = copy.deepcopy(valid)
    wrong_count[0]["record_count"] = 16
    with pytest.raises(prepare.DataError, match="identity or gate"):
        prepare.summarize_rows(payload, wrong_count)
    duplicate = copy.deepcopy(valid)
    duplicate[1] = copy.deepcopy(duplicate[0])
    with pytest.raises(prepare.DataError, match="identity or gate"):
        prepare.summarize_rows(payload, duplicate)
    with pytest.raises(prepare.DataError, match="row count"):
        prepare.summarize_rows(payload, valid[:-1])


def test_validate_and_summary_do_not_read_bound_local_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = saved()

    def forbidden(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("pure validation attempted a filesystem read")

    monkeypatch.setattr(Path, "read_text", forbidden)
    prepare.validate_payload(payload)
    assert prepare.summarize_rows(payload, rows_for(payload))["selected_recipient"] == "granite"
