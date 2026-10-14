#!/usr/bin/env python3
"""Pure raw-row contract for the v4 adapter and externally admitted evidence.

These helpers do not admit experiments, open private files, or launch models.
They preserve the original frozen schedule and hash-only case-lock semantics.
Production must supply actual verified configuration evidence; plausible hashes
alone do not constitute admission. Unknown adapter fields are refused so private
prompt/context fields cannot silently enter the exportable row stream.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Mapping

import run_evaluation_v1 as frozen


HERE = Path(__file__).resolve().parent
SCHEMA = "scale72-long-context-evaluation-run/v3"
ADAPTER_SCHEMA = "scale72-long-context-evaluation-adapter/v4"
ADAPTER_PATH = HERE / "long_context_evaluation_adapter_v4.py"
ADAPTER_SHA256 = "17d6aea055efb6e0cbf8166b2e409d6cf3ed01a69a0935375d3fb1bb64884906"
RUNTIME_PATH = HERE / "long_context_runtime_v7.py"
RUNTIME_SHA256 = "1ff3a2a165135dbf07d155b8a3bac1a1a6b3db58495447f9feee2b222e2ed70a"
RECEIVER_LAYER_COUNTS = (10, 12, 12, 12, 12, 11, 11)
EXPECTED_RECEIVER_PLACEMENT = {
    "model.embed_tokens": "cuda:1",
    **{f"model.layers.{layer}": f"cuda:{device}"
       for device, count in enumerate(RECEIVER_LAYER_COUNTS, 1)
       for layer in range(sum(RECEIVER_LAYER_COUNTS[:device - 1]),
                          sum(RECEIVER_LAYER_COUNTS[:device - 1]) + count)},
    "model.norm": "cuda:7", "lm_head": "cuda:7",
}
POLICY_PATH = frozen.POLICY_PATH
POLICY_SHA256 = "41e5191a792b6bb737c76f0fbb8122312cb32d88d1335405edf66fecb02e0c94"
PARENT_SHA256 = frozen.PARENT_SHA256
BUDGETS = frozen.BUDGETS
CHECKPOINT_CONFIGURATIONS = frozen.CHECKPOINT_CONFIGURATIONS
MODE_BASES = frozen.MODE_BASES
PAIRED_ARMS = frozen.PAIRED_ARMS
CONTROLS = frozen.CONTROLS
TRANSFER_ARMS = {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}
PREREQUISITE_HASHES = frozen.PREREQUISITE_HASHES | {
    "mapper_state_sha256", "checkpoint_admission_sha256", "evaluation_admission_sha256",
    "configuration_proof_sha256",
}
OUTPUT_KEYS = {
    "schema_version", "arm", "alignment_mode", "answer", "correct",
    "counterfactual_correct", "generated_ids", "generated_ids_with_terminal",
    "terminal_token_id", "eos_token_ids", "terminated", "finite_logits",
    "gold_first_token_nll", "source_tokens", "target_prefix_tokens", "suffix_tokens",
    "prefix_cache_tokens", "target_input_tokens", "first_result_cache_tokens",
    "final_cache_tokens", "target_forward_lengths", "target_context_prefilled",
    "requested_max_new_tokens", "total_first_logit_ms", "decode_ms", "stage_ms",
    "timing_mode", "cold_metadata", "cold_metadata_scope", "cold_metadata_receipt",
    "metadata_built_after_timer_start", "source_prefill_performed", "fresh_source_prefill",
    "receiver_placement", "receiver_placement_sha256",
}
ROW_KEYS = {
    "schema_version", "split", "checkpoint_configuration", "budget", "base_index",
    "arm", "paired_repeat", "order_index", "base_id_sha256", "case_id_sha256",
    "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256",
    "provenance", "adapter_output",
}
sha = frozen.sha
hash_json = frozen.hash_json
require = frozen.require
is_sha256 = frozen.is_sha256
row_schedule = frozen.row_schedule
matrix = frozen.matrix
planned_rows = frozen.planned_rows
held_out_lock_payload = frozen.held_out_lock_payload
lock_held_out_cases = frozen.lock_held_out_cases
verify_locked_case = frozen.verify_locked_case
write_raw_rows = frozen.write_raw_rows


def load_policy() -> dict[str, Any]:
    require(sha(POLICY_PATH) == POLICY_SHA256, "frozen evaluation policy bytes differ")
    return frozen.load_policy()


def verify_provenance(provenance: Mapping[str, Any]) -> None:
    require(set(provenance) == PREREQUISITE_HASHES, "evaluation provenance fields differ")
    require(all(is_sha256(value) for value in provenance.values()), "evaluation provenance hash differs")
    require(sha(POLICY_PATH) == POLICY_SHA256
            and provenance["evaluation_policy_sha256"] == POLICY_SHA256,
            "evaluation policy hash differs")
    require(sha(ADAPTER_PATH) == ADAPTER_SHA256
            and provenance["evaluation_adapter_sha256"] == ADAPTER_SHA256,
            "evaluation adapter-v4 hash differs")
    require(sha(RUNTIME_PATH) == RUNTIME_SHA256
            and provenance["runtime_source_sha256"] == RUNTIME_SHA256,
            "evaluation runtime-v7 hash differs")
    require(provenance["parent_checkpoint_sha256"] == PARENT_SHA256, "parent checkpoint hash differs")


def verify_configuration_provenance(
    values: Mapping[str, Mapping[str, Any]],
) -> None:
    """Check a proof inventory's shape; its artifacts require separate admission."""
    require(set(values) == set(CHECKPOINT_CONFIGURATIONS), "configuration evidence inventory differs")
    for name, provenance in values.items():
        verify_provenance(provenance)
        if name == "untouched-parent":
            require(provenance["checkpoint_sha256"] == PARENT_SHA256,
                    "untouched parent checkpoint binding differs")
        else:
            require(provenance["checkpoint_sha256"] != PARENT_SHA256,
                    "trained configuration requires a residual checkpoint")


def _token_ids(value: Any) -> bool:
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


def validate_adapter_output(value: Mapping[str, Any], *, arm: str) -> None:
    require(set(value) == OUTPUT_KEYS | {"case"}, "adapter raw output field allowlist differs")
    require(value["schema_version"] == ADAPTER_SCHEMA and value["arm"] == arm
            and arm in PAIRED_ARMS + CONTROLS and value["finite_logits"] is True
            and isinstance(value["case"], str) and bool(value["case"]),
            "adapter-v4 output schema/arm differs")
    generated, complete, terminal, eos = (
        value["generated_ids"], value["generated_ids_with_terminal"],
        value["terminal_token_id"], value["eos_token_ids"],
    )
    require(_token_ids(generated) and _token_ids(complete) and _token_ids(eos)
            and bool(eos) and len(eos) == len(set(eos))
            and type(value["terminated"]) is bool
            and type(value["requested_max_new_tokens"]) is int
            and value["requested_max_new_tokens"] == 8,
            "adapter token output differs")
    require(all(token not in eos for token in generated), "generated content includes terminal EOS")
    if value["terminated"]:
        require(type(terminal) is int and terminal in eos
                and complete == generated + [terminal] and 1 <= len(complete) <= 8,
                "adapter terminal EOS differs")
    else:
        require(terminal is None and complete == generated and len(complete) == 8,
                "adapter nonterminal output must exhaust the decode budget")
    require(isinstance(value["answer"], str)
            and type(value["correct"]) is bool and type(value["counterfactual_correct"]) is bool,
            "adapter answer/correctness type differs")
    require(value["terminated"] or (not value["correct"] and not value["counterfactual_correct"]),
            "unterminated output cannot be correct")
    for name in ("total_first_logit_ms", "decode_ms", "gold_first_token_nll"):
        number = value[name]
        require(type(number) in {float, int} and math.isfinite(number)
                and (number > 0 if name == "total_first_logit_ms" else number >= 0),
                "adapter timing/NLL differs")
    if arm in PAIRED_ARMS:
        require(value["timing_mode"] == "end_to_end_noninstrumented" and value["stage_ms"] is None,
                "paired timing must be noninstrumented")
    expected_alignment = ("dense" if arm == "dense" else "sparse") if arm in TRANSFER_ARMS else None
    require(value["alignment_mode"] == expected_alignment, "adapter alignment mode differs")
    for name in ("source_tokens", "target_prefix_tokens", "suffix_tokens", "prefix_cache_tokens",
                 "target_input_tokens", "first_result_cache_tokens", "final_cache_tokens"):
        require(type(value[name]) is int and 0 <= value[name] <= (131072 if name == "source_tokens" else 65536),
                "adapter token geometry must be bounded integers")
    lengths = value["target_forward_lengths"]
    require(_token_ids(lengths) and bool(lengths) and all(0 < item <= 65536 for item in lengths),
            "adapter forward lengths must be positive integers")
    transfer = arm in TRANSFER_ARMS
    require(value["target_context_prefilled"] is (arm in {"native", "split_native", "wrong_native"})
            and value["source_prefill_performed"] is transfer
            and value["fresh_source_prefill"] is (True if transfer else None),
            "adapter prefill semantics differ")
    require(value["cold_metadata"] is True
            and value["cold_metadata_scope"] == "adapter_case_state"
            and value["metadata_built_after_timer_start"] is True,
            "adapter cold metadata timing differs")
    placement = value["receiver_placement"]
    require(isinstance(placement, Mapping) and bool(placement)
            and all(isinstance(key, str) and re.fullmatch(
                r"model\.(embed_tokens|norm|layers\.\d+)|lm_head", key)
                and isinstance(device, str) and re.fullmatch(r"cpu|cuda:[0-7]", device)
                for key, device in placement.items()),
            "receiver placement contains noncanonical fields")
    require(value["receiver_placement_sha256"] == hash_json(placement), "receiver placement hash differs")
    stages = value["stage_ms"]
    if value["timing_mode"] == "end_to_end_noninstrumented":
        require(stages is None, "noninstrumented output contains stages")
    else:
        expected_stages = (
            {"fresh_source_prefill", "qwen_suffix",
             "target_cache_construction" if arm == "target_zero" else "translation_and_target_cache"}
            if transfer else {"qwen_prefix_prefill", "qwen_suffix"} if arm == "split_native"
            else {"qwen_no_context"} if arm == "no_context" else {"qwen_prefix_and_suffix"}
        )
        require(value["timing_mode"] == "instrumented_breakdown" and isinstance(stages, Mapping)
                and set(stages) == expected_stages
                and all(type(number) in {int, float} and math.isfinite(number) and number >= 0
                        for number in stages.values()),
                "adapter stage timings contain unexpected fields")
    receipt = value["cold_metadata_receipt"]
    require(isinstance(receipt, Mapping) and set(receipt) == {
        "generation", "case_id_sha256", "previous_case_metadata_cleared", "scope",
    }, "cold metadata receipt allowlist differs")
    require(type(receipt["generation"]) is int and receipt["generation"] > 0
            and receipt["scope"] == "adapter_case_state"
            and type(receipt["previous_case_metadata_cleared"]) is bool
            and receipt["case_id_sha256"] == hashlib.sha256(value["case"].encode()).hexdigest(),
            "cold metadata receipt identity differs")


def make_row(
    *, split: str, schedule_item: Mapping[str, Any], case: Mapping[str, Any],
    output: Mapping[str, Any], provenance: Mapping[str, Any], held_out_lock: Mapping[str, Any],
    expected_configuration_provenance: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind one exact scheduled output to independently supplied evidence hashes."""
    require(split in MODE_BASES, "unknown evaluation split")
    checkpoint = schedule_item.get("checkpoint_configuration")
    if not isinstance(checkpoint, str) or checkpoint not in CHECKPOINT_CONFIGURATIONS:
        raise ValueError("scheduled checkpoint configuration differs")
    require(set(expected_configuration_provenance) == set(CHECKPOINT_CONFIGURATIONS),
            "configuration evidence inventory differs")
    require(provenance == expected_configuration_provenance[checkpoint],
            "row provenance differs from admitted configuration evidence")
    verify_provenance(provenance)
    require((provenance["checkpoint_sha256"] == PARENT_SHA256) == (checkpoint == "untouched-parent"),
            "checkpoint configuration binding differs")
    budget, index = schedule_item.get("budget"), schedule_item.get("base_index")
    if (type(budget) is not int or budget not in BUDGETS
            or type(index) is not int or not 0 <= index < MODE_BASES[split]):
        raise ValueError("scheduled budget/base index differs")
    arm, repeat, order_index = (
        schedule_item.get("arm"), schedule_item.get("paired_repeat"), schedule_item.get("order_index"),
    )
    require(type(order_index) is int and (repeat is None or type(repeat) is int)
            and (arm, repeat, order_index) in row_schedule(index),
            "scheduled arm/repeat/order differs from frozen rotation")
    require(case.get("budget") == budget and case.get("base_index") == index,
            "scheduled budget-specific case differs")
    verify_locked_case(held_out_lock, split=split, budget=budget, base_index=index, case=case)
    require(provenance["case_lock_sha256"] == hash_json(held_out_lock), "case lock hash differs")
    require(output.get("case") == case["id"], "adapter output case differs from scheduled case")
    validate_adapter_output(output, arm=str(arm))
    require(output["receiver_placement"] == EXPECTED_RECEIVER_PLACEMENT,
            "row receiver placement differs from the frozen runtime-v7 map")
    return {
        "schema_version": SCHEMA, "split": split, "checkpoint_configuration": checkpoint,
        "budget": budget, "base_index": index, "arm": arm, "paired_repeat": repeat,
        "order_index": order_index,
        "base_id_sha256": hashlib.sha256(case["base_id"].encode()).hexdigest(),
        "case_id_sha256": hashlib.sha256(case["id"].encode()).hexdigest(),
        "prepared_case_id_sha256": case["prepared_case_id_sha256"],
        "prepared_case_sha256": case["prepared_case_sha256"],
        "selected_question_sha256": case["selected_question_sha256"],
        "provenance": dict(provenance),
        "adapter_output": copy.deepcopy({key: value for key, value in output.items() if key != "case"}),
    }
