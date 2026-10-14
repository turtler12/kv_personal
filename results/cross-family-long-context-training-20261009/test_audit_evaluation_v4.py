"""Independent audit regressions and actual adapter contract probes; CPU only."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest

import audit_evaluation_v4 as audit
import audit_evaluation_v3 as previous
import evaluation_rows_v3 as runner
import test_audit_evaluation_v1 as legacy_fixture
from test_long_context_evaluation_adapter import case as toy_case
from test_long_context_evaluation_adapter_v4 import tiny_adapters


GENERATION_BYTES = b'{"eos_token_id": [2, 3]}\n'
GENERATION_SHA = hashlib.sha256(GENERATION_BYTES).hexdigest()
EXPECTED_PLACEMENT = dict(audit.EXPECTED_RECEIVER_PLACEMENT)
NEW_PROOF_FIELDS = (
    "mapper_state_sha256", "checkpoint_admission_sha256",
    "evaluation_admission_sha256", "configuration_proof_sha256",
)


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


def make_evidence(split: str = "development"):
    cases = {budget: values[:audit.SPLITS[split]] for budget, values in legacy_fixture.cases().items()}
    proofs = {}
    for checkpoint in audit.CHECKPOINTS:
        proof = {name: hashlib.sha256(f"fixture:{checkpoint}:{name}".encode()).hexdigest()
                 for name in audit.PROVENANCE_KEYS}
        proof.update(evaluation_policy_sha256=audit.POLICY_SHA256,
                     evaluation_adapter_sha256=audit.ADAPTER_SHA256,
                     runtime_source_sha256=audit.RUNTIME_SHA256,
                     parent_checkpoint_sha256=audit.PARENT_SHA256,
                     checkpoint_sha256=audit.PARENT_SHA256 if checkpoint == "untouched-parent"
                     else hashlib.sha256(checkpoint.encode()).hexdigest())
        proofs[checkpoint] = proof
    rows = []
    for item in runner.matrix(split):
        checkpoint, budget, base = item["checkpoint_configuration"], item["budget"], item["base_index"]
        row = legacy_fixture.row(checkpoint, budget, base, item["arm"], item["paired_repeat"],
                                 item["order_index"], cases[budget][base], dict(proofs[checkpoint]))
        row.update(schema_version=audit.ROW_SCHEMA, split=split)
        row["adapter_output"].update(schema_version=audit.ADAPTER_SCHEMA, eos_token_ids=[2, 3],
                                     receiver_placement=EXPECTED_PLACEMENT,
                                     receiver_placement_sha256=audit._hash_json(EXPECTED_PLACEMENT))
        if item["arm"] == "split_native":
            row["adapter_output"]["target_forward_lengths"] = [
                cases[budget][base]["target_prefix_tokens"], cases[budget][base]["selected_suffix_tokens"], 1]
        rows.append(row)
    return rows, cases, geometry_for(cases), proofs


@pytest.fixture(scope="module")
def evidence():
    return make_evidence()


@pytest.fixture(scope="module")
def smoke():
    return make_evidence("smoke")


def complete_audit(evidence, rows=None, *, split="development", proofs=None, placement=None):
    original, cases, geometry, expected = evidence
    return audit.audit_rows(original if rows is None else rows, cases, legacy_fixture.LocalTokenizer(),
                            split=split, generation_config_bytes=GENERATION_BYTES,
                            expected_generation_config_sha256=GENERATION_SHA, case_geometry=geometry,
                            expected_configuration_provenance=expected if proofs is None else proofs,
                            expected_receiver_placement=EXPECTED_PLACEMENT if placement is None else placement)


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
    assert result["configuration_provenance_matches_supplied_evidence"] is True
    assert result["expected_configuration_provenance_sha256"] == audit._hash_json(evidence[3])
    assert result["receiver_placement_matches_supplied_evidence"] is True
    assert result["expected_receiver_placement_sha256"] == audit._hash_json(EXPECTED_PLACEMENT)


@pytest.mark.parametrize("arm", audit.PAIRED_ARMS + audit.CONTROLS)
def test_actual_adapter_all_nine_arm_traces_are_accepted(monkeypatch, arm: str) -> None:
    _old, adapter = tiny_adapters(monkeypatch, mode="dense" if arm == "dense" else "sparse")
    output = adapter.evaluate_case(toy_case(), arm, instrument=arm in audit.CONTROLS)
    geometry = {"source_tokens": 3, "wrong_source_tokens": 3,
                "target_prefix_tokens": 3, "wrong_target_prefix_tokens": 3,
                "suffix_tokens": 1, "empty_tokens": 1}
    expected_case = {**toy_case(), "target_prefix_tokens": 3, "selected_suffix_tokens": 1,
                     "selected_target_total_tokens": 12, "max_new_tokens": 8}
    # Full decode, correctness, timing and output checks use the actual v4 row,
    # not just a handcrafted cache trace. The map is supplied by the runtime.
    placement = adapter.runtime.target_device_map
    assert isinstance(placement, dict)
    checked = audit._validate_output(
        {key: value for key, value in output.items() if key != "case"},
        row={"arm": arm, "budget": 8192}, case=expected_case,
        tokenizer=adapter.target_tokenizer, geometry=geometry, expected_eos_ids=(2,),
        expected_receiver_placement=placement)
    assert checked["trace"] == tuple(output["generated_ids_with_terminal"])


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
    rows, cases, geometry, _proofs = evidence
    source = next(row for row in rows if row["arm"] == arm)
    output = copy.deepcopy(source["adapter_output"])
    output.update(changes)
    with pytest.raises(ValueError, match=message):
        audit._validate_output(output, row=source, case=cases[8192][0],
                               tokenizer=legacy_fixture.LocalTokenizer(), geometry=geometry[(8192, 0)],
                               expected_eos_ids=(2, 3), expected_receiver_placement=EXPECTED_PLACEMENT)


@pytest.mark.parametrize("terminated", [False, True])
def test_exact_decode_edge_geometry_including_empty_answer(evidence, terminated: bool) -> None:
    rows, _cases, geometry, _proofs = evidence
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
    _rows, cases, geometry, _proofs = evidence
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
    original, _cases, _geometry, _proofs = evidence
    rows = list(original)
    index = next(index for index, row in enumerate(rows) if row["arm"] == arm)
    rows[index] = copy.deepcopy(rows[index])
    rows[index]["adapter_output"]["terminal_token_id"] = 3
    rows[index]["adapter_output"]["generated_ids_with_terminal"] = [7, 3]
    with pytest.raises(ValueError, match="required dense/sparse or native/split-native parity"):
        complete_audit(evidence, rows)


def test_transfer_quality_can_fail_without_invalidating_exact_protocol_parity(evidence) -> None:
    original, _cases, _geometry, _proofs = evidence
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


def test_independent_constants_and_order_match_new_row_contract() -> None:
    assert audit.ROW_SCHEMA == runner.SCHEMA
    assert audit.ADAPTER_SCHEMA == runner.ADAPTER_SCHEMA
    assert audit.PROVENANCE_KEYS == runner.PREREQUISITE_HASHES
    assert len(audit.PROVENANCE_KEYS) == 20
    assert audit.OUTPUT_KEYS == runner.OUTPUT_KEYS
    assert audit.ROW_KEYS == runner.ROW_KEYS
    assert audit.PROVENANCE_KEYS == previous.PROVENANCE_KEYS
    assert audit.OUTPUT_KEYS == previous.OUTPUT_KEYS
    assert audit.RUNTIME_SHA256 == runner.RUNTIME_SHA256
    assert audit.EXPECTED_RECEIVER_PLACEMENT == runner.EXPECTED_RECEIVER_PLACEMENT
    assert audit.RECEIVER_LAYER_COUNTS == (10, 12, 12, 12, 12, 11, 11)
    assert audit.RUNNER_PATH == Path(runner.__file__).resolve()
    for split in audit.SPLITS:
        actual = tuple((row["checkpoint_configuration"], row["budget"], row["base_index"],
                        row["arm"], row["paired_repeat"], row["order_index"])
                       for row in runner.matrix(split))
        assert audit.expected_row_sequence(split=split) == actual
        assert len(actual) == (900 if split == "smoke" else 28800)


def test_smoke_uses_the_same_product_and_parity_with_two_bases(smoke) -> None:
    report = complete_audit(smoke, split="smoke")
    assert report["raw_rows"] == report["unique_row_keys"] == 900
    assert report["logical_cases"] == 60
    assert report["shared_base_identities"] == 2
    assert report["budget_specific_case_identities"] == 10
    assert all(report["required_output_parity"]["gates"].values())
    assert sum(item["comparisons"] for item in report["required_output_parity"]["by_configuration_and_budget"]) == 180
    assert report["formal_admission_verified"] is False
    assert all(item["base_clusters"] == 2 for item in report["paired_latency_base_clusters"])
    assert report["paired_latency_base_clusters"][0]["mean_base_mean_delta_ms"] == pytest.approx(2.0)
    assert report["paired_latency_base_clusters"][1]["mean_base_mean_delta_ms"] == pytest.approx(1.0)


def test_synthetic_final_retains_exact_28800_rows_without_authorizing_final_reads(evidence) -> None:
    original = evidence[0]
    rows = [{**row, "split": "final"} for row in original]
    report = complete_audit(evidence, rows, split="final")
    assert report["raw_rows"] == 28800 and report["split"] == "final"
    assert report["formal_admission_verified"] is False
    assert report["private_case_reconstruction_performed_by_this_auditor"] is False


@pytest.mark.parametrize("field", NEW_PROOF_FIELDS + ("checkpoint_sha256",))
def test_consistent_but_unadmitted_configuration_proof_is_rejected(smoke, field: str) -> None:
    rows = [{**row, "provenance": {**row["provenance"], field: "a" * 64}}
            if row["checkpoint_configuration"] == "train-8192" else row for row in smoke[0]]
    with pytest.raises(ValueError, match="externally supplied configuration evidence"):
        complete_audit(smoke, rows, split="smoke")


@pytest.mark.parametrize("mutation", ["empty", "missing", "extra", "missing-field", "nonhash", "wrong-parent"])
def test_external_expected_provenance_must_be_complete_and_well_formed(smoke, mutation: str) -> None:
    values = copy.deepcopy(smoke[3])
    if mutation == "empty":
        values.clear()
    elif mutation == "missing":
        values.pop("train-8192")
    elif mutation == "extra":
        values["unadmitted"] = values["train-8192"]
    elif mutation == "missing-field":
        values["train-8192"].pop("mapper_state_sha256")
    elif mutation == "nonhash":
        values["train-8192"]["evaluation_admission_sha256"] = True
    else:
        values["untouched-parent"]["checkpoint_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="inventory|provenance|checkpoint"):
        complete_audit(smoke, split="smoke", proofs=values)


def test_foreign_but_self_consistent_receiver_placement_is_rejected(smoke) -> None:
    replacement = {"model.embed_tokens": "cuda:2", "lm_head": "cuda:6"}
    rows = [{**row, "adapter_output": {**row["adapter_output"],
             "receiver_placement": replacement,
             "receiver_placement_sha256": audit._hash_json(replacement)}} for row in smoke[0]]
    with pytest.raises(ValueError, match="receiver placement differs from externally"):
        complete_audit(smoke, rows, split="smoke")
    with pytest.raises(ValueError, match="expected receiver placement"):
        complete_audit(smoke, split="smoke", placement={})


@pytest.mark.parametrize("mutation,message", [
    ("missing", "count"), ("duplicate", "duplicate"), ("reorder", "order differs"),
    ("identity", "private case identity"), ("decode", "decoded answer"),
    ("unknown-row-field", "raw-row fields"), ("unknown-output-field", "output fields"),
    ("private-receipt-field", "cold metadata receipt"),
])
def test_smoke_cannot_bypass_full_independent_row_checks(smoke, mutation: str, message: str) -> None:
    rows = list(smoke[0])
    rows[0] = copy.deepcopy(rows[0])
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1] = rows[0]
    elif mutation == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "identity":
        rows[0]["prepared_case_sha256"] = "0" * 64
    elif mutation == "decode":
        rows[0]["adapter_output"]["answer"] = "wrong-decoded-text"
    elif mutation == "unknown-row-field":
        rows[0]["private_prefix"] = "must reject"
    elif mutation == "unknown-output-field":
        rows[0]["adapter_output"]["private_prefix"] = "must reject"
    else:
        rows[0]["adapter_output"]["cold_metadata_receipt"]["private_prefix"] = "must reject"
    with pytest.raises(ValueError, match=message):
        complete_audit(smoke, rows, split="smoke")


def test_new_expected_inputs_are_required_and_reports_export_no_private_payload(smoke) -> None:
    with pytest.raises(TypeError, match="expected_configuration_provenance"):
        cast(Any, audit.audit_rows)(
            smoke[0], smoke[1], legacy_fixture.LocalTokenizer(), split="smoke",
            generation_config_bytes=GENERATION_BYTES,
            expected_generation_config_sha256=GENERATION_SHA, case_geometry=smoke[2])
    report = complete_audit(smoke, split="smoke")
    encoded = json.dumps(report)
    for private in ('"blue"', '"red"', '"base-0"', '"case-0-t8192"'):
        assert private not in encoded


def test_runtime_hash_rejects_consistent_old_method_in_rows_and_external_proof(smoke) -> None:
    old_runtime_sha = "08983e8f1743dde85a4d7ad5b34849ab3074bfd5406037b4e8f119041498779a"
    proofs = {name: {**proof, "runtime_source_sha256": old_runtime_sha}
              for name, proof in smoke[3].items()}
    rows = [{**row, "provenance": proofs[row["checkpoint_configuration"]]} for row in smoke[0]]
    with pytest.raises(ValueError, match="runtime-v7 hash"):
        complete_audit(smoke, rows, split="smoke", proofs=proofs)


def test_old_map_cannot_become_authority_by_changing_external_map_and_rows(smoke) -> None:
    placement = {**EXPECTED_PLACEMENT, "model.layers.10": "cuda:1"}
    rows = [{**row, "adapter_output": {**row["adapter_output"],
             "receiver_placement": placement,
             "receiver_placement_sha256": audit._hash_json(placement)}} for row in smoke[0]]
    with pytest.raises(ValueError, match="frozen runtime-v7 map"):
        complete_audit(smoke, rows, split="smoke", placement=placement)


def test_runtime_source_tampering_refuses_before_rows(smoke, monkeypatch, tmp_path) -> None:
    copied = tmp_path / audit.RUNTIME_PATH.name
    copied.write_bytes(audit.RUNTIME_PATH.read_bytes() + b"\n# mutated method\n")
    monkeypatch.setattr(audit, "RUNTIME_PATH", copied)
    with pytest.raises(ValueError, match="reviewed runtime-v7 bytes"):
        complete_audit(smoke, split="smoke")
