#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile

import pytest

import audit_evaluation_v1 as audit
import run_evaluation_v1 as runner


class LocalTokenizer:
    values = {7: "blue", 8: "red", 9: "unknown"}

    def decode(self, ids, *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return " ".join(self.values[item] for item in ids)


def cases() -> dict[int, list[dict[str, object]]]:
    result = {}
    for budget in audit.BUDGETS:
        values = []
        for index in range(64):
            case_id = f"case-{index}-t{budget}"
            target_prefix = budget - 20
            values.append({
                "base_id": f"base-{index}", "id": case_id, "base_index": index,
                "budget": budget, "answer": "blue", "wrong_answer": "red",
                "prepared_case_id_sha256": audit._sha_text(case_id),
                "prepared_case_sha256": audit._sha_text(f"prepared:{case_id}"),
                "selected_question_sha256": audit._sha_text(f"question:{case_id}"),
                "target_prefix_tokens": target_prefix,
                "selected_suffix_tokens": 7,
                "selected_target_total_tokens": target_prefix + 7 + 8,
                "max_question_suffix_tokens": 10,
                "max_new_tokens": 8,
                "unused_budget_tokens": 2,
            })
        result[budget] = values
    return result


def provenance(checkpoint: str) -> dict[str, str]:
    values = {name: "b" * 64 for name in audit.PROVENANCE_KEYS}
    values["evaluation_policy_sha256"] = audit.sha(audit.POLICY_PATH)
    values["evaluation_adapter_sha256"] = audit.sha(audit.ADAPTER_PATH)
    values["checkpoint_sha256"] = audit._sha_text(checkpoint)
    return values


def adapter_output(
    *, arm: str, case: dict[str, object], budget: int, base: int, repeat: int | None
) -> dict[str, object]:
    counterfactual = arm in {"wrong_source", "wrong_native"}
    token = 8 if counterfactual else 7
    suffix_tokens = int(case["selected_suffix_tokens"])
    target_prefix_tokens = int(case["target_prefix_tokens"])
    transfer = arm in audit.TRANSFER_ARMS
    prefix_cache_tokens = target_prefix_tokens if arm not in {"native", "wrong_native", "no_context"} else 0
    target_input_tokens = target_prefix_tokens + suffix_tokens if arm in {"native", "wrong_native"} else suffix_tokens
    if arm == "no_context":
        target_input_tokens = 1
    first_result = prefix_cache_tokens + target_input_tokens
    base_latency = 10.0 + base / 100.0 + float(repeat or 0) / 1000.0
    if arm == "dense":
        base_latency += 2.0
    elif arm == "sparse":
        base_latency += 1.0
    placement = {"model.embed_tokens": "cuda:1", "lm_head": "cuda:7"}
    return {
        "schema_version": audit.ADAPTER_SCHEMA,
        "arm": arm,
        "alignment_mode": arm if arm in {"dense", "sparse"} else ("sparse" if transfer else None),
        "answer": "red" if counterfactual else "blue",
        "correct": not counterfactual,
        "counterfactual_correct": counterfactual,
        "generated_ids": [token],
        "generated_ids_with_terminal": [token, 2],
        "terminal_token_id": 2,
        "eos_token_ids": [2],
        "terminated": True,
        "finite_logits": True,
        "gold_first_token_nll": 0.25 if not counterfactual else 2.0,
        "source_tokens": target_prefix_tokens if transfer else 0,
        "target_prefix_tokens": target_prefix_tokens,
        "suffix_tokens": suffix_tokens,
        "prefix_cache_tokens": prefix_cache_tokens,
        "target_input_tokens": target_input_tokens,
        "first_result_cache_tokens": first_result,
        "final_cache_tokens": first_result + 1,
        "target_forward_lengths": [target_input_tokens, 1],
        "target_context_prefilled": arm in {"native", "split_native", "wrong_native"},
        "requested_max_new_tokens": 8,
        "total_first_logit_ms": base_latency,
        "decode_ms": 0.5,
        "stage_ms": None,
        "timing_mode": "end_to_end_noninstrumented",
        "cold_metadata": True,
        "cold_metadata_scope": "adapter_case_state",
        "cold_metadata_receipt": {
            "generation": 1 + base,
            "case_id_sha256": audit._sha_text(str(case["id"])),
            "previous_case_metadata_cleared": True,
            "scope": "adapter_case_state",
        },
        "metadata_built_after_timer_start": True,
        "source_prefill_performed": transfer,
        "fresh_source_prefill": True if transfer else None,
        "receiver_placement": placement,
        "receiver_placement_sha256": audit._hash_json(placement),
    }


@pytest.fixture(scope="module")
def complete_rows() -> list[dict[str, object]]:
    private = cases()
    rows: list[dict[str, object]] = []
    proofs = {checkpoint: provenance(checkpoint) for checkpoint in audit.CHECKPOINTS}
    for item in runner.matrix("development"):
        checkpoint = item["checkpoint_configuration"]
        budget = item["budget"]
        base = item["base_index"]
        rows.append(row(
            checkpoint, budget, base, item["arm"], item["paired_repeat"], item["order_index"],
            private[budget][base], proofs[checkpoint],
        ))
    return rows


@pytest.fixture(scope="module")
def complete_report(complete_rows) -> dict[str, object]:
    return audit.audit_rows(complete_rows, cases(), LocalTokenizer(), split="development")


def row(checkpoint, budget, base, arm, repeat, order_index, case, proof):
    return {
        "schema_version": audit.ROW_SCHEMA,
        "split": "development",
        "checkpoint_configuration": checkpoint,
        "budget": budget,
        "base_index": base,
        "arm": arm,
        "paired_repeat": repeat,
        "order_index": order_index,
        "base_id_sha256": audit._sha_text(case["base_id"]),
        "case_id_sha256": audit._sha_text(case["id"]),
        "prepared_case_id_sha256": case["prepared_case_id_sha256"],
        "prepared_case_sha256": case["prepared_case_sha256"],
        "selected_question_sha256": case["selected_question_sha256"],
        "provenance": proof,
        "adapter_output": adapter_output(
            arm=arm, case=case, budget=budget, base=base, repeat=repeat
        ),
    }


def test_complete_28800_row_product_and_descriptive_summaries(complete_report) -> None:
    report = complete_report
    assert report["raw_rows"] == report["unique_row_keys"] == 28800
    assert report["row_order_verified"] is True
    assert report["logical_cases"] == 1920
    assert report["shared_base_identities"] == 64
    assert report["budget_specific_case_identities"] == 320
    assert report["quality_is_descriptive"] is True
    assert report["quality_gate_applied"] is False
    assert report["formal_admission_verified"] is False
    assert len(report["quality"]) == 6 * 5 * 9
    assert len(report["paired_output_parity"]) == 6 * 5 * 2
    assert len(report["paired_latency_base_clusters"]) == 6 * 5 * 2
    dense = report["paired_latency_base_clusters"][0]
    sparse = report["paired_latency_base_clusters"][1]
    assert dense["mean_base_mean_delta_ms"] == pytest.approx(2.0)
    assert sparse["mean_base_mean_delta_ms"] == pytest.approx(1.0)
    wrong = next(item for item in report["quality"] if item["arm"] == "wrong_source")
    assert wrong["accuracy"] == 0.0 and wrong["counterfactual_accuracy"] == 1.0


@pytest.mark.parametrize("mutation, message", [
    ("missing", "count"),
    ("duplicate", "duplicate"),
    ("identity", "private case identity"),
    ("prepared-hash", "private case identity"),
    ("selected-geometry", "selected-question"),
    ("decode", "decoded answer"),
    ("eos", "terminal token"),
    ("control-repeat", "repeat/control"),
    ("order", "order"),
])
def test_rejects_incomplete_or_inconsistent_raw_evidence(complete_rows, mutation, message) -> None:
    rows = list(complete_rows)
    if mutation == "missing":
        rows.pop()
    elif mutation == "order":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[0] = copy.deepcopy(rows[0])
        if mutation == "duplicate":
            rows[1] = copy.deepcopy(rows[0])
        elif mutation == "identity":
            rows[0]["case_id_sha256"] = "f" * 64
        elif mutation == "prepared-hash":
            rows[0]["prepared_case_sha256"] = "f" * 64
        elif mutation == "selected-geometry":
            rows[0]["adapter_output"]["suffix_tokens"] += 1
        elif mutation == "decode":
            rows[0]["adapter_output"]["answer"] = "red"
        elif mutation == "eos":
            rows[0]["adapter_output"]["terminal_token_id"] = 4
        elif mutation == "control-repeat":
            rows[0]["arm"] = "no_context"
    with pytest.raises(ValueError, match=message):
        audit.audit_rows(rows, cases(), LocalTokenizer(), split="development")


def test_cli_is_fail_closed_before_opening_private_or_row_paths() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        output = (root / "audit-output").resolve()
        with pytest.raises(audit.MissingAuditAdmission, match="lacks bound"):
            audit.run(
                rows_path=root / "does-not-exist-rows.jsonl",
                cases_path=root / "does-not-exist-private-cases.jsonl",
                output=output,
                split="development",
            )
        assert not output.exists()
        with pytest.raises(audit.MissingAuditAdmission, match="schema is not frozen"):
            audit.require_admission_contract({"unreviewed": "proof"})


def test_private_case_payload_is_not_returned(complete_report) -> None:
    report = complete_report
    encoded = json.dumps(report, sort_keys=True)
    assert '"case-0"' not in encoded and '"base-0"' not in encoded
    assert '"blue"' not in encoded and '"red"' not in encoded
