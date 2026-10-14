"""Raw-row export regressions; no real model, data or checkpoint access."""
from __future__ import annotations

import copy
import json
from typing import Any

import pytest

import evaluation_rows_v3 as rows
import evaluation_rows_v2 as previous
import long_context_evaluation_adapter_v4 as adapter_v4
import long_context_runtime_v7 as runtime_v7
from test_audit_evaluation_v1 import adapter_output, cases
from test_long_context_evaluation_adapter import case as toy_case
from test_long_context_evaluation_adapter_v4 import tiny_adapters


def fixture() -> tuple[Any, Any, Any, Any, Any]:
    selected = {budget: values[:2] for budget, values in cases().items()}
    lock = rows.held_out_lock_payload(split="smoke", cases_by_budget=selected)
    proofs = {}
    for name in rows.CHECKPOINT_CONFIGURATIONS:
        proof = {key: "b" * 64 for key in rows.PREREQUISITE_HASHES}
        proof.update(evaluation_policy_sha256=rows.POLICY_SHA256,
                     evaluation_adapter_sha256=rows.ADAPTER_SHA256,
                     runtime_source_sha256=rows.RUNTIME_SHA256,
                     parent_checkpoint_sha256=rows.PARENT_SHA256,
                     checkpoint_sha256=rows.PARENT_SHA256 if name == "untouched-parent" else "c" * 64,
                     case_lock_sha256=rows.hash_json(lock))
        proofs[name] = proof
    item = rows.matrix("smoke")[0]
    case = selected[item["budget"]][item["base_index"]]
    output = adapter_output(arm=item["arm"], case=case, budget=item["budget"],
                            base=item["base_index"], repeat=item["paired_repeat"])
    output.update(case=case["id"], schema_version=rows.ADAPTER_SCHEMA,
                  receiver_placement=dict(rows.EXPECTED_RECEIVER_PLACEMENT),
                  receiver_placement_sha256=rows.hash_json(rows.EXPECTED_RECEIVER_PLACEMENT))
    return item, case, output, lock, proofs


def emit(item, case, output, lock, proofs):
    return rows.make_row(split="smoke", schedule_item=item, case=case, output=output,
                         provenance=proofs[item["checkpoint_configuration"]],
                         held_out_lock=lock, expected_configuration_provenance=proofs)


@pytest.mark.parametrize("arm", rows.PAIRED_ARMS + rows.CONTROLS)
def test_actual_v4_outputs_pass_exact_export_allowlist(monkeypatch, arm: str) -> None:
    _old, adapter = tiny_adapters(monkeypatch, mode="dense" if arm == "dense" else "sparse")
    output = adapter.evaluate_case(toy_case(), arm, instrument=arm in rows.CONTROLS)
    rows.validate_adapter_output(output, arm=arm)


def test_frozen_matrix_and_real_hash_pins_remain_exact() -> None:
    assert rows.load_policy()["raw_rows_per_split"] == 28800
    assert rows.planned_rows("smoke") == 900
    assert rows.planned_rows("development") == rows.planned_rows("final") == 28800
    item, case, output, lock, proofs = fixture()
    rows.verify_configuration_provenance(proofs)
    row = emit(item, case, output, lock, proofs)
    assert set(row) == rows.ROW_KEYS
    assert row["schema_version"] == rows.SCHEMA
    assert set(row["adapter_output"]) == rows.OUTPUT_KEYS
    assert case["id"] not in json.dumps(row) and case["base_id"] not in json.dumps(row)
    assert row["adapter_output"]["generated_ids_with_terminal"] == [7, 2]
    output["generated_ids_with_terminal"].append(5)
    assert row["adapter_output"]["generated_ids_with_terminal"] == [7, 2]


@pytest.mark.parametrize("field", ["mapper_state_sha256", "checkpoint_admission_sha256",
                                   "evaluation_admission_sha256", "configuration_proof_sha256"])
def test_new_proof_hashes_must_match_external_configuration(field: str) -> None:
    item, case, output, lock, proofs = fixture()
    changed = dict(proofs["untouched-parent"])
    changed[field] = "d" * 64
    with pytest.raises(ValueError, match="admitted configuration"):
        rows.make_row(split="smoke", schedule_item=item, case=case, output=output,
                      provenance=changed, held_out_lock=lock,
                      expected_configuration_provenance=proofs)


@pytest.mark.parametrize("change,message", [
    ({"private_prompt": "must never export"}, "allowlist"),
    ({"schema_version": "scale72-long-context-evaluation-adapter/v2"}, "schema"),
    ({"terminal_token_id": 9}, "terminal EOS"),
    ({"generated_ids": [True]}, "token output"),
    ({"generated_ids": [7, 2]}, "includes terminal EOS"),
    ({"total_first_logit_ms": float("nan")}, "timing/NLL"),
    ({"source_tokens": {"private_prefix": "PRIVATE_PAYLOAD_SENTINEL"}}, "bounded integers"),
    ({"target_forward_lengths": [4, {"private_prefix": "PRIVATE_PAYLOAD_SENTINEL"}]}, "positive integers"),
    ({"receiver_placement": {"private_prefix": "PRIVATE_PAYLOAD_SENTINEL"}}, "noncanonical"),
    ({"receiver_placement_sha256": "b" * 64}, "placement hash"),
    ({"stage_ms": {"private_prefix": "PRIVATE_PAYLOAD_SENTINEL"}}, "paired timing"),
    ({"metadata_built_after_timer_start": False}, "cold metadata"),
    ({"fresh_source_prefill": {"private_prefix": "PRIVATE_PAYLOAD_SENTINEL"}}, "prefill semantics"),
])
def test_invalid_or_private_outputs_refuse_before_export(change, message) -> None:
    item, case, output, lock, proofs = fixture()
    output.update(change)
    with pytest.raises(ValueError, match=message):
        emit(item, case, output, lock, proofs)


def test_negative_quality_and_decode_exhaustion_are_retained() -> None:
    item, case, output, lock, proofs = fixture()
    output.update(correct=False, counterfactual_correct=False, answer="unknown " * 8,
                  generated_ids=[9] * 8, generated_ids_with_terminal=[9] * 8,
                  terminal_token_id=None, terminated=False)
    row = emit(item, case, output, lock, proofs)
    assert row["adapter_output"]["correct"] is False
    assert row["adapter_output"]["terminated"] is False
    output["generated_ids"] = output["generated_ids_with_terminal"] = [9]
    with pytest.raises(ValueError, match="exhaust"):
        emit(item, case, output, lock, proofs)


def test_rotation_and_private_metadata_receipt_mutation_refuse() -> None:
    item, case, output, lock, proofs = fixture()
    item["order_index"] = 1
    with pytest.raises(ValueError, match="frozen rotation"):
        emit(item, case, output, lock, proofs)
    item["order_index"] = 0
    changed = copy.deepcopy(output)
    changed["cold_metadata_receipt"]["context"] = "private context"
    with pytest.raises(ValueError, match="receipt allowlist"):
        emit(item, case, changed, lock, proofs)


def test_v4_method_and_runtime_v7_placement_match_actual_sources() -> None:
    assert rows.ADAPTER_SCHEMA == adapter_v4.SCHEMA_VERSION
    assert rows.sha(rows.ADAPTER_PATH) == rows.ADAPTER_SHA256
    assert rows.sha(rows.RUNTIME_PATH) == rows.RUNTIME_SHA256
    assert adapter_v4._method_sources()[rows.RUNTIME_PATH.name] == rows.RUNTIME_SHA256
    assert rows.EXPECTED_RECEIVER_PLACEMENT == {
        name: f"cuda:{device}"
        for name, device in runtime_v7.contiguous_rebalanced_qwen_device_map(80).items()
    }
    assert rows.RECEIVER_LAYER_COUNTS == runtime_v7.predecessor.QWEN_LAYER_COUNTS
    assert rows.OUTPUT_KEYS == previous.OUTPUT_KEYS
    assert rows.ROW_KEYS == previous.ROW_KEYS
    assert rows.PREREQUISITE_HASHES == previous.PREREQUISITE_HASHES
    assert len(rows.PREREQUISITE_HASHES) == 20
    for split in rows.MODE_BASES:
        assert rows.matrix(split) == previous.matrix(split)


@pytest.mark.parametrize("field,value,message", [
    ("evaluation_adapter_sha256", previous.ADAPTER_SHA256, "adapter-v4"),
    ("runtime_source_sha256", "08983e8f1743dde85a4d7ad5b34849ab3074bfd5406037b4e8f119041498779a",
     "runtime-v7"),
])
def test_self_consistent_old_method_proofs_refuse(field, value, message) -> None:
    item, case, output, lock, proofs = fixture()
    for proof in proofs.values():
        proof[field] = value
    with pytest.raises(ValueError, match=message):
        emit(item, case, output, lock, proofs)


def test_old_map_refuses_even_with_consistent_output_digest() -> None:
    item, case, output, lock, proofs = fixture()
    output["receiver_placement"]["model.layers.10"] = "cuda:1"
    output["receiver_placement_sha256"] = rows.hash_json(output["receiver_placement"])
    with pytest.raises(ValueError, match="frozen runtime-v7 map"):
        emit(item, case, output, lock, proofs)
