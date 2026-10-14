"""Independent audit regressions and actual adapter contract probes; CPU only."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import audit_evaluation_v2 as audit
import run_evaluation_v1 as runner
import test_audit_evaluation_v1 as legacy_fixture
from test_long_context_evaluation_adapter import case as toy_case
from test_long_context_evaluation_adapter_v2 import make_adapter_v2


GENERATION_BYTES = b'{"eos_token_id": [2, 3]}\n'
GENERATION_SHA = hashlib.sha256(GENERATION_BYTES).hexdigest()


def geometry_for(cases: dict[int, list[dict[str, Any]]]) -> dict[tuple[int, int], dict[str, int]]:
    return {
        (budget, index): {
            "source_tokens": item["target_prefix_tokens"],
            "wrong_source_tokens": item["target_prefix_tokens"],
            "target_prefix_tokens": item["target_prefix_tokens"],
            "wrong_target_prefix_tokens": item["target_prefix_tokens"],
            "suffix_tokens": item["selected_suffix_tokens"],
            "empty_tokens": 1,
        }
        for budget, values in cases.items() for index, item in enumerate(values)
    }


@pytest.fixture(scope="module")
def evidence() -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[tuple[int, int], dict[str, int]]]:
    cases = legacy_fixture.cases()
    rows = []
    for item in runner.matrix("development"):
        checkpoint, budget, base = item["checkpoint_configuration"], item["budget"], item["base_index"]
        row = legacy_fixture.row(checkpoint, budget, base, item["arm"], item["paired_repeat"],
                                 item["order_index"], cases[budget][base], legacy_fixture.provenance(checkpoint))
        row["adapter_output"]["eos_token_ids"] = [2, 3]
        if item["arm"] == "split_native":
            # Actual adapter performs prefix, suffix, then single-token decode.
            row["adapter_output"]["target_forward_lengths"] = [
                cases[budget][base]["target_prefix_tokens"], cases[budget][base]["selected_suffix_tokens"], 1]
        rows.append(row)
    return rows, cases, geometry_for(cases)


def complete_audit(evidence: tuple[Any, Any, Any], rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    original, cases, geometry = evidence
    return audit.audit_rows(original if rows is None else rows, cases, legacy_fixture.LocalTokenizer(),
                            split="development", generation_config_bytes=GENERATION_BYTES,
                            expected_generation_config_sha256=GENERATION_SHA, case_geometry=geometry)


def test_complete_product_has_pinned_eos_geometry_and_both_required_parity_gates(evidence) -> None:
    result = complete_audit(evidence)
    assert result["raw_rows"] == 28800 and result["budget_specific_case_identities"] == 320
    assert result["shared_base_identities"] == 64
    assert result["generation_config_sha256"] == GENERATION_SHA
    assert result["expected_eos_token_ids"] == [2, 3]
    parity = result["required_output_parity"]
    assert set(parity["gates"]) == {
        "dense_sparse_generated_ids_text_and_terminal_exact",
        "native_split_native_generated_ids_text_and_terminal_exact",
    }
    assert all(parity["gates"].values()) and len(parity["by_configuration_and_budget"]) == 30
    assert sum(item["comparisons"] for item in parity["by_configuration_and_budget"]) == 5760
    assert result["row_protocol_checks_passed"] is True
    assert result["quality_gate_applied"] is False and result["formal_admission_verified"] is False
    assert result["private_case_reconstruction_performed_by_this_auditor"] is False


@pytest.mark.parametrize("arm", audit.PAIRED_ARMS + audit.CONTROLS)
def test_actual_adapter_all_nine_arm_traces_are_accepted(arm: str) -> None:
    adapter, _runtime = make_adapter_v2("dense" if arm == "dense" else "sparse")
    output = adapter.evaluate_case(toy_case(), arm, instrument=arm in audit.CONTROLS)
    geometry = {"source_tokens": 3, "wrong_source_tokens": 3,
                "target_prefix_tokens": 3, "wrong_target_prefix_tokens": 3,
                "suffix_tokens": 1, "empty_tokens": 1}
    audit.validate_arm_trace(output, arm=arm, geometry=geometry, max_new_tokens=8, expected_eos_ids=(2,))


@pytest.mark.parametrize("arm,changes,message", [
    ("native", {"eos_token_ids": [4242], "terminal_token_id": 4242,
                "generated_ids_with_terminal": [7, 4242]}, "pinned GenerationConfig"),
    ("native", {"prefix_cache_tokens": 999, "first_result_cache_tokens": 1,
                "final_cache_tokens": 999999, "target_forward_lengths": [0]}, "cache/input"),
    ("native", {"target_context_prefilled": False}, "prefill semantics"),
    ("dense", {"alignment_mode": "sparse"}, "alignment mode"),
    ("split_native", {"target_forward_lengths": [8179, 1]}, "forward trace"),
    ("wrong_source", {"source_tokens": 0}, "cache/input"),
    ("source_zero", {"source_prefill_performed": False}, "prefill semantics"),
    ("target_zero", {"fresh_source_prefill": False}, "prefill semantics"),
    ("no_context", {"target_input_tokens": 7}, "cache/input"),
    ("native", {"terminated": False, "terminal_token_id": None,
                "generated_ids_with_terminal": [7]}, "exhaust"),
    ("native", {"generated_ids": [7] * 8, "generated_ids_with_terminal": [7] * 8 + [2]}, "termination trace"),
    ("native", {"generated_ids": [-1], "generated_ids_with_terminal": [-1, 2]}, "termination trace"),
])
def test_previously_accepted_output_mutations_now_refuse(evidence, arm, changes, message) -> None:
    rows, cases, geometry = evidence
    source = next(row for row in rows if row["arm"] == arm)
    output = copy.deepcopy(source["adapter_output"])
    output.update(changes)
    with pytest.raises(ValueError, match=message):
        audit._validate_output(output, row=source, case=cases[8192][0],
                               tokenizer=legacy_fixture.LocalTokenizer(), geometry=geometry[(8192, 0)],
                               expected_eos_ids=(2, 3))


@pytest.mark.parametrize("terminated", [False, True])
def test_exact_decode_edge_geometry_including_empty_answer(evidence, terminated: bool) -> None:
    rows, _cases, geometry = evidence
    output = copy.deepcopy(rows[0]["adapter_output"])
    if terminated:
        output.update(generated_ids=[], generated_ids_with_terminal=[3], terminal_token_id=3)
        output["target_forward_lengths"] = [8179]
        output["final_cache_tokens"] = output["first_result_cache_tokens"]
    else:
        output.update(generated_ids=[7] * 8, generated_ids_with_terminal=[7] * 8,
                      terminal_token_id=None, terminated=False)
        output["target_forward_lengths"] = [8179] + [1] * 7
        output["final_cache_tokens"] = output["first_result_cache_tokens"] + 7
    audit.validate_arm_trace(output, arm="native", geometry=geometry[(8192, 0)],
                             max_new_tokens=8, expected_eos_ids=(2, 3))


def test_generation_config_requires_pinned_exact_bytes_and_valid_eos() -> None:
    assert audit.generation_eos_ids(GENERATION_BYTES, expected_sha256=GENERATION_SHA) == (2, 3)
    with pytest.raises(ValueError, match="hash"):
        audit.generation_eos_ids(GENERATION_BYTES + b" ", expected_sha256=GENERATION_SHA)
    for value in (True, [], [2, 2], [-1], [False], None):
        payload = json.dumps({"eos_token_id": value}).encode()
        with pytest.raises(ValueError, match="EOS"):
            audit.generation_eos_ids(payload, expected_sha256=hashlib.sha256(payload).hexdigest())
    payload = b'{"eos_token_id": 2}'
    assert audit.generation_eos_ids(payload, expected_sha256=hashlib.sha256(payload).hexdigest()) == (2,)


def test_independent_geometry_inventory_and_prepared_lengths_are_bound(evidence) -> None:
    _rows, cases, geometry = evidence
    checked = audit.validate_cases(cases, split="development")
    assert len(audit.validate_case_geometry(checked, geometry)) == 64
    changed = copy.deepcopy(geometry)
    changed.pop((65536, 63))
    with pytest.raises(ValueError, match="inventory"):
        audit.validate_case_geometry(checked, changed)
    changed = copy.deepcopy(geometry)
    changed[(8192, 0)]["suffix_tokens"] = cases[8192][0]["max_question_suffix_tokens"]
    with pytest.raises(ValueError, match="source/target/empty"):
        audit.validate_case_geometry(checked, changed)
    # The correct selected suffix is shorter than the padding-reserved maximum.
    assert geometry[(8192, 0)]["suffix_tokens"] < cases[8192][0]["max_question_suffix_tokens"]


@pytest.mark.parametrize("arm", ["dense", "split_native"])
def test_required_exact_parity_rejects_different_allowed_terminal(evidence, arm: str) -> None:
    original, _cases, _geometry = evidence
    rows = list(original)
    index = next(index for index, row in enumerate(rows) if row["arm"] == arm)
    rows[index] = copy.deepcopy(rows[index])
    rows[index]["adapter_output"]["terminal_token_id"] = 3
    rows[index]["adapter_output"]["generated_ids_with_terminal"] = [7, 3]
    with pytest.raises(ValueError, match="required dense/sparse or native/split-native parity"):
        complete_audit(evidence, rows)


def test_transfer_quality_can_fail_without_invalidating_exact_protocol_parity(evidence) -> None:
    original, _cases, _geometry = evidence
    rows = list(original)
    for index, row in enumerate(rows):
        if row["arm"] in {"dense", "sparse"}:
            rows[index] = copy.deepcopy(row)
            rows[index]["adapter_output"].update(answer="red", correct=False, counterfactual_correct=True,
                                                  generated_ids=[8], generated_ids_with_terminal=[8, 2])
    result = complete_audit(evidence, rows)
    assert all(result["required_output_parity"]["gates"].values())
    assert all(item["accuracy"] == 0 for item in result["quality"] if item["arm"] in {"dense", "sparse"})
    assert result["quality_gate_applied"] is False


def test_cli_stays_closed_before_missing_private_or_row_files(tmp_path: Path) -> None:
    with pytest.raises(audit.MissingAuditAdmission):
        audit.run(rows_path=tmp_path / "missing-rows", cases_path=tmp_path / "missing-private",
                  output=(tmp_path / "output").resolve(), split="final")
    assert not (tmp_path / "output").exists()
