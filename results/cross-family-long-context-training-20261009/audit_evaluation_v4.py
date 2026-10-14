#!/usr/bin/env python3
"""Independent v4 adapter audit with externally supplied configuration evidence.

The pure validators accept private cases only as in-memory values supplied on
the executing A100 host.  Reports contain aggregates and hashes, never prompt,
answer, or case payloads.  The CLI remains fail-closed because the formal host,
source, checkpoint, freshness, and split-admission proof schemas are not frozen.
The pure entry point requires public GenerationConfig bytes with an admitted
SHA256 and separately reconstructed token geometry; row declarations cannot
provide either authority. Expected per-configuration provenance and receiver
placement must likewise come from independent admission, never from these rows.
Matching those inputs does not itself establish production admission. No private
file is opened by these functions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
POLICY_PATH = HERE / "EVALUATION-CASE-POLICY-v1.json"
RUNNER_PATH = HERE / "evaluation_rows_v3.py"
ADAPTER_PATH = HERE / "long_context_evaluation_adapter_v4.py"
POLICY_SCHEMA = "scale72-long-context-evaluation-case-policy/v1"
ROW_SCHEMA = "scale72-long-context-evaluation-run/v3"
ADAPTER_SCHEMA = "scale72-long-context-evaluation-adapter/v4"
AUDIT_SCHEMA = "independent-scale72-long-context-evaluation/v4"
POLICY_SHA256 = "41e5191a792b6bb737c76f0fbb8122312cb32d88d1335405edf66fecb02e0c94"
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
PARENT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
CHECKPOINTS = (
    "untouched-parent", "train-8192", "train-16384", "train-32768",
    "train-49152", "train-65536",
)
BUDGETS = (8192, 16384, 32768, 49152, 65536)
PAIRED_ARMS = ("native", "dense", "sparse")
CONTROLS = (
    "split_native", "wrong_source", "wrong_native", "source_zero",
    "target_zero", "no_context",
)
TRANSFER_ARMS = {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}
SPLITS = {"smoke": 2, "development": 64, "final": 64}
REPEATS = (0, 1, 2)
ROWS_PER_CASE = 15
EXPECTED_ROWS = 6 * 5 * 64 * ROWS_PER_CASE
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ROW_KEYS = {
    "schema_version", "split", "checkpoint_configuration", "budget", "base_index",
    "arm", "paired_repeat", "order_index", "base_id_sha256", "case_id_sha256",
    "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256",
    "provenance", "adapter_output",
}
PROVENANCE_KEYS = {
    "evaluation_policy_sha256", "evaluation_adapter_sha256", "runtime_source_sha256",
    "source_inventory_sha256", "model_inventory_sha256", "target_runtime_config_sha256",
    "full_freshness_attestation_sha256", "training_lineage_sha256", "capacity_proof_sha256",
    "qualification_proof_sha256", "case_lock_sha256", "parent_checkpoint_sha256",
    "checkpoint_sha256", "evaluation_case_projection_sha256",
    "evaluation_case_materialization_done_sha256", "selected_private_cases_sha256",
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
GEOMETRY_KEYS = {
    "source_tokens", "wrong_source_tokens", "target_prefix_tokens",
    "wrong_target_prefix_tokens", "suffix_tokens", "empty_tokens",
}


class MissingAuditAdmission(RuntimeError):
    """Raised before any row or private-case file is opened."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def _normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def generation_eos_ids(metadata: bytes, *, expected_sha256: str) -> tuple[int, ...]:
    """Verify exact public GenerationConfig bytes against caller-admitted pin.

    The future admission layer must derive that pin from the reviewed public
    model inventory, not from a row or from the bytes supplied to this call.
    """

    require(isinstance(metadata, bytes) and _is_sha(expected_sha256)
            and hashlib.sha256(metadata).hexdigest() == expected_sha256,
            "pinned GenerationConfig hash differs")
    config = json.loads(metadata)
    require(isinstance(config, dict), "GenerationConfig metadata is not an object")
    value = config.get("eos_token_id")
    values = [value] if type(value) is int else value
    require(_ints(values) and bool(values) and len(values) == len(set(values))
            and all(item >= 0 for item in values), "GenerationConfig EOS ids differ")
    return tuple(values)


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    require(sha(path) == POLICY_SHA256, "frozen evaluation policy bytes differ")
    policy = json.loads(path.read_bytes())
    require(
        policy.get("schema") == POLICY_SCHEMA
        and policy.get("outcomes_seen") is False
        and tuple(policy.get("lengths", ())) == BUDGETS
        and tuple(policy.get("mapper_configurations", ())) == CHECKPOINTS
        and policy.get("splits") == {"development": 64, "final": 64}
        and policy.get("shared_bases_across_lengths_and_arms") is True
        and tuple(policy.get("paired_modes", ())) == PAIRED_ARMS
        and policy.get("paired_repeats") == 3
        and tuple(policy.get("controls_once", ())) == CONTROLS
        and policy.get("rows_per_case") == ROWS_PER_CASE
        and policy.get("raw_rows_per_split") == EXPECTED_ROWS
        and policy.get("all_questions_or_all_contexts_quality_claim") is False,
        "frozen evaluation policy differs",
    )
    return policy


def _rotated_order(repeat: int, base_index: int) -> tuple[str, ...]:
    offset = (repeat + base_index) % len(PAIRED_ARMS)
    return PAIRED_ARMS[offset:] + PAIRED_ARMS[:offset]


def _row_schedule(base_index: int) -> tuple[tuple[str, int | None, int], ...]:
    paired = tuple(
        (arm, repeat, order_index)
        for repeat in REPEATS
        for order_index, arm in enumerate(_rotated_order(repeat, base_index))
    )
    return paired + tuple(
        (arm, None, len(PAIRED_ARMS) + index) for index, arm in enumerate(CONTROLS)
    )


def expected_row_sequence(*, split: str = "development") -> tuple[tuple[str, int, int, str, int | None, int], ...]:
    require(split in SPLITS, "unknown audit split")
    return tuple(
        (checkpoint, budget, base, arm, repeat, order_index)
        for checkpoint in CHECKPOINTS
        for budget in BUDGETS
        for base in range(SPLITS[split])
        for arm, repeat, order_index in _row_schedule(base)
    )


def expected_row_keys(*, split: str = "development") -> set[tuple[str, int, int, str, int | None, int]]:
    return set(expected_row_sequence(split=split))


def require_admission_contract(contract: Mapping[str, Any] | None) -> None:
    """Refuse to interpret proof material until its reviewed schema is frozen."""

    if contract is None:
        raise MissingAuditAdmission(
            "audit admission lacks bound host, source, checkpoint, freshness, and split proof contracts"
        )
    raise MissingAuditAdmission(
        "audit admission schema is not frozen; refusing private-case or row-file access"
    )


def validate_cases(
    cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]], *, split: str
) -> dict[tuple[int, int], Mapping[str, Any]]:
    require(split in SPLITS and set(cases_by_budget) == set(BUDGETS),
            "private split/budget inventory differs")
    result: dict[tuple[int, int], Mapping[str, Any]] = {}
    seen_cases: set[str] = set()
    base_reference: list[str] | None = None
    for budget in BUDGETS:
        cases = cases_by_budget[budget]
        require(len(cases) == SPLITS[split], "private split/count differs")
        budget_bases: list[str] = []
        for index, case in enumerate(cases):
            require(
                isinstance(case, Mapping)
                and case.get("budget") == budget
                and case.get("base_index") == index
                and all(isinstance(case.get(field), str) and case[field] for field in (
                    "base_id", "id", "answer", "wrong_answer"
                ))
                and all(_is_sha(case.get(field)) for field in (
                    "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256",
                )),
                "private case audit fields differ",
            )
            require(case["id"] not in seen_cases, "budget-specific private case identities are duplicated")
            require(_sha_text(case["id"]) == case["prepared_case_id_sha256"],
                    "prepared case identity hash differs")
            require(_normalized(case["answer"]) != _normalized(case["wrong_answer"]),
                    "gold and counterfactual answers must differ")
            for field in (
                "target_prefix_tokens", "selected_suffix_tokens", "selected_target_total_tokens",
                "max_question_suffix_tokens", "max_new_tokens", "unused_budget_tokens",
            ):
                require(isinstance(case.get(field), int) and not isinstance(case[field], bool)
                        and case[field] >= 0, f"private case geometry differs: {field}")
            require(
                case["max_new_tokens"] == 8
                and case["selected_target_total_tokens"]
                == case["target_prefix_tokens"] + case["selected_suffix_tokens"] + case["max_new_tokens"]
                and case["selected_target_total_tokens"] <= budget
                and case["selected_suffix_tokens"] <= case["max_question_suffix_tokens"]
                and case["target_prefix_tokens"] + case["max_question_suffix_tokens"]
                + case["max_new_tokens"] + case["unused_budget_tokens"] == budget,
                "private selected/max-suffix budget geometry differs",
            )
            budget_bases.append(case["base_id"])
            seen_cases.add(case["id"])
            result[(budget, index)] = case
        if base_reference is None:
            base_reference = budget_bases
            require(len(set(base_reference)) == len(base_reference), "private base identities are duplicated")
        require(budget_bases == base_reference, "private shared bases differ across budgets")
    return result


def _ints(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, int) and not isinstance(item, bool) for item in value)


def _finite_number(value: Any, *, positive: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return value > 0 if positive else value >= 0


def validate_case_geometry(
    cases: Mapping[tuple[int, int], Mapping[str, Any]],
    geometry: Mapping[tuple[int, int], Mapping[str, int]],
) -> str:
    """Bind exact, separately reconstructed lengths for all private cases.

    The executing-host loader must re-tokenize the named split with the pinned
    source/target tokenizers. This function does not infer lengths from rows or
    claim to have reconstructed private text itself. The returned hash covers
    only case identities and scalar geometry, suitable for a public proof.
    """

    require(set(geometry) == set(cases), "reconstructed case geometry inventory differs")
    projection = []
    for (budget, base), case in cases.items():
        item = geometry[(budget, base)]
        require(isinstance(item, Mapping) and set(item) == GEOMETRY_KEYS
                and all(type(value) is int and value > 0 for value in item.values()),
                "reconstructed case token geometry differs")
        require(
            item["source_tokens"] == item["wrong_source_tokens"] <= 131072
            and item["target_prefix_tokens"] == item["wrong_target_prefix_tokens"]
            == case["target_prefix_tokens"]
            and item["suffix_tokens"] == case["selected_suffix_tokens"]
            and item["empty_tokens"] + case["max_new_tokens"] <= budget <= 65536,
            "reconstructed source/target/empty token geometry differs",
        )
        projection.append({"budget": budget, "base_index": base,
                           "case_id_sha256": _sha_text(case["id"]), **item})
    return _hash_json(projection)


def validate_arm_trace(
    output: Mapping[str, Any], *, arm: str, geometry: Mapping[str, int],
    max_new_tokens: int, expected_eos_ids: Sequence[int],
) -> None:
    """Validate the exact adapter's first forward, cache and greedy-decode trace."""

    require(arm in PAIRED_ARMS + CONTROLS, "unknown arm in trace")
    require(type(max_new_tokens) is int and max_new_tokens == 8
            and type(output["requested_max_new_tokens"]) is int
            and output["requested_max_new_tokens"] == max_new_tokens,
            "decode-position budget differs")
    generated, complete = output["generated_ids"], output["generated_ids_with_terminal"]
    eos, terminal, terminated = output["eos_token_ids"], output["terminal_token_id"], output["terminated"]
    require(_ints(generated) and _ints(complete) and _ints(eos)
            and eos == list(expected_eos_ids) and bool(eos), "row EOS differs from pinned GenerationConfig")
    require(all(token >= 0 and token not in eos for token in generated)
            and type(terminated) is bool and 1 <= len(complete) <= max_new_tokens,
            "generated/decode termination trace differs")
    if terminated:
        require(type(terminal) is int and terminal in eos and complete == generated + [terminal],
                "terminal EOS trace differs")
    else:
        require(terminal is None and complete == generated and len(generated) == max_new_tokens,
                "nonterminal decode must exhaust the fixed budget")

    prefix, suffix = geometry["target_prefix_tokens"], geometry["suffix_tokens"]
    transfer = arm in TRANSFER_ARMS
    if arm in {"native", "wrong_native"}:
        active_prefix = geometry["wrong_target_prefix_tokens"] if arm == "wrong_native" else prefix
        prefix_cache, target_input, initial = 0, active_prefix + suffix, [active_prefix + suffix]
    elif arm == "split_native":
        prefix_cache, target_input, initial = prefix, suffix, [prefix, suffix]
    elif arm == "no_context":
        prefix_cache, target_input, initial = 0, geometry["empty_tokens"], [geometry["empty_tokens"]]
    else:
        prefix_cache, target_input, initial = prefix, suffix, [suffix]
    source_tokens = geometry["wrong_source_tokens"] if arm == "wrong_source" else geometry["source_tokens"]
    expected_alignment = "dense" if arm == "dense" else ("sparse" if transfer else None)
    require(output["alignment_mode"] == expected_alignment,
            "arm alignment mode differs (controls use frozen sparse runtime)")
    require(output["target_context_prefilled"] is (arm in {"native", "wrong_native", "split_native"})
            and output["source_prefill_performed"] is transfer
            and output["fresh_source_prefill"] is (True if transfer else None),
            "arm native/source prefill semantics differ")
    expected = {
        "source_tokens": source_tokens if transfer else 0,
        "target_prefix_tokens": prefix, "suffix_tokens": suffix,
        "prefix_cache_tokens": prefix_cache, "target_input_tokens": target_input,
        "first_result_cache_tokens": prefix_cache + target_input,
        "final_cache_tokens": prefix_cache + target_input + len(complete) - 1,
    }
    require(all(type(output.get(field)) is int and output[field] == value for field, value in expected.items()),
            "arm-specific cache/input token geometry differs")
    require(_ints(output["target_forward_lengths"])
            and output["target_forward_lengths"] == initial + [1] * (len(complete) - 1),
            "arm-specific initial/decode forward trace differs")
    require(expected["final_cache_tokens"] <= 65536, "final cache exceeds receiver capacity")


def _validate_provenance(
    value: Any, *, expected_policy_sha256: str, expected_adapter_sha256: str
) -> None:
    require(
        isinstance(value, Mapping)
        and set(value) == PROVENANCE_KEYS
        and all(_is_sha(item) for item in value.values()),
        "raw-row provenance shape differs",
    )
    require(value["evaluation_policy_sha256"] == expected_policy_sha256, "row policy hash differs")
    require(value["evaluation_adapter_sha256"] == expected_adapter_sha256, "row adapter hash differs")
    require(value["runtime_source_sha256"] == RUNTIME_SHA256, "row runtime-v7 hash differs")
    require(value["parent_checkpoint_sha256"] == PARENT_SHA256, "parent checkpoint hash differs")


def validate_expected_configuration_provenance(
    expected: Mapping[str, Mapping[str, str]],
) -> str:
    """Validate the supplied six-by-twenty inventory, not its external authority."""
    require(isinstance(expected, Mapping) and set(expected) == set(CHECKPOINTS),
            "expected configuration provenance inventory differs")
    require(sha(ADAPTER_PATH) == ADAPTER_SHA256, "reviewed adapter-v4 bytes differ")
    require(sha(RUNTIME_PATH) == RUNTIME_SHA256, "reviewed runtime-v7 bytes differ")
    for checkpoint in CHECKPOINTS:
        value = expected[checkpoint]
        _validate_provenance(value, expected_policy_sha256=POLICY_SHA256,
                             expected_adapter_sha256=ADAPTER_SHA256)
        require((value["checkpoint_sha256"] == PARENT_SHA256) == (checkpoint == "untouched-parent"),
                "expected checkpoint configuration binding differs")
    return _hash_json(expected)


def validate_expected_receiver_placement(expected: Mapping[str, str]) -> str:
    """Bind a separately admitted canonical device map; do not infer one from rows."""
    require(isinstance(expected, Mapping) and expected == EXPECTED_RECEIVER_PLACEMENT,
            "expected receiver placement differs from the frozen runtime-v7 map")
    return _hash_json(expected)


def _validate_output(
    output: Mapping[str, Any], *, row: Mapping[str, Any], case: Mapping[str, Any], tokenizer: Any,
    geometry: Mapping[str, int], expected_eos_ids: Sequence[int],
    expected_receiver_placement: Mapping[str, str],
) -> dict[str, Any]:
    arm = row["arm"]
    require(set(output) == OUTPUT_KEYS, "adapter raw output fields differ")
    require(output["schema_version"] == ADAPTER_SCHEMA and output["arm"] == arm,
            "adapter schema/arm differs")
    validate_arm_trace(output, arm=arm, geometry=geometry,
                       max_new_tokens=case["max_new_tokens"], expected_eos_ids=expected_eos_ids)
    generated = output["generated_ids"]
    with_terminal = output["generated_ids_with_terminal"]
    terminated = output["terminated"]
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
    require(output["answer"] == decoded, "decoded answer text differs from generated ids")
    expected_correct = terminated and _normalized(decoded) == _normalized(case["answer"])
    expected_counterfactual = terminated and _normalized(decoded) == _normalized(case["wrong_answer"])
    require(output["correct"] is expected_correct, "gold correctness differs")
    require(output["counterfactual_correct"] is expected_counterfactual,
            "counterfactual correctness differs")
    require(output["finite_logits"] is True, "nonfinite logits were reported")
    require(_finite_number(output["gold_first_token_nll"]), "gold NLL differs")
    require(_finite_number(output["total_first_logit_ms"], positive=True), "first-logit timing differs")
    require(_finite_number(output["decode_ms"]), "decode timing differs")
    require(output["cold_metadata"] is True
            and output["cold_metadata_scope"] == "adapter_case_state"
            and output["metadata_built_after_timer_start"] is True,
            "cold metadata timing contract differs")
    receipt = output["cold_metadata_receipt"]
    require(
        isinstance(receipt, Mapping)
        and set(receipt) == {"generation", "case_id_sha256", "previous_case_metadata_cleared", "scope"}
        and type(receipt.get("previous_case_metadata_cleared")) is bool
        and receipt.get("case_id_sha256") == _sha_text(case["id"])
        and type(receipt.get("generation")) is int
        and receipt["generation"] > 0
        and receipt.get("scope") == "adapter_case_state",
        "cold metadata receipt differs",
    )
    require(
        isinstance(output["receiver_placement"], Mapping)
        and _is_sha(output["receiver_placement_sha256"])
        and output["receiver_placement"] == expected_receiver_placement
        and output["receiver_placement_sha256"] == _hash_json(expected_receiver_placement),
        "receiver placement differs from externally supplied evidence",
    )
    require(
        output["target_prefix_tokens"] == case["target_prefix_tokens"]
        and output["suffix_tokens"] == case["selected_suffix_tokens"]
        and output["target_prefix_tokens"] + output["suffix_tokens"]
        + output["requested_max_new_tokens"] == case["selected_target_total_tokens"]
        and case["selected_target_total_tokens"] <= row["budget"],
        "selected-question target-token geometry differs",
    )
    require(output["timing_mode"] in {"end_to_end_noninstrumented", "instrumented_breakdown"},
            "timing mode differs")
    if arm in PAIRED_ARMS:
        require(output["timing_mode"] == "end_to_end_noninstrumented" and output["stage_ms"] is None,
                "paired timing must be noninstrumented")
    return {
        "decoded": decoded,
        "trace": tuple(with_terminal),
        "correct": expected_correct,
        "counterfactual": expected_counterfactual,
        "terminated": terminated,
        "nll": float(output["gold_first_token_nll"]),
        "latency": float(output["total_first_logit_ms"]),
        "placement": output["receiver_placement_sha256"],
    }


def _mean(values: Sequence[float]) -> float:
    require(bool(values), "cannot summarize an empty metric")
    return math.fsum(values) / len(values)


def _quality_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(records),
        "correct": sum(record["correct"] for record in records),
        "accuracy": _mean([float(record["correct"]) for record in records]),
        "counterfactual_accuracy": _mean([float(record["counterfactual"]) for record in records]),
        "termination_rate": _mean([float(record["terminated"]) for record in records]),
        "mean_gold_first_token_nll": _mean([record["nll"] for record in records]),
        "median_first_logit_ms": statistics.median(record["latency"] for record in records),
    }


def required_output_parity(
    records: Mapping[tuple[str, int, int, str, int | None], Mapping[str, Any]],
    *, split: str = "development",
) -> dict[str, Any]:
    """Recount the existing exact dense/sparse and native/split-native gates.

    Native/transfer agreement is a descriptive quality result, not a gate.
    Each single split-native control is compared with all three native repeats.
    """

    require(split in SPLITS, "unknown audit split")
    base_count = SPLITS[split]
    details = []
    for checkpoint in CHECKPOINTS:
        for budget in BUDGETS:
            dense_sparse = native_split = 0
            for base in range(base_count):
                split_native = records[(checkpoint, budget, base, "split_native", None)]
                for repeat in REPEATS:
                    dense = records[(checkpoint, budget, base, "dense", repeat)]
                    sparse = records[(checkpoint, budget, base, "sparse", repeat)]
                    native = records[(checkpoint, budget, base, "native", repeat)]
                    dense_sparse += int(dense["trace"] == sparse["trace"]
                                        and dense["decoded"] == sparse["decoded"])
                    native_split += int(native["trace"] == split_native["trace"]
                                        and native["decoded"] == split_native["decoded"])
            details.append({"checkpoint_configuration": checkpoint, "evaluation_budget": budget,
                            "comparisons": base_count * 3, "dense_sparse_exact": dense_sparse,
                            "native_split_exact": native_split})
    return {
        "gates": {
            "dense_sparse_generated_ids_text_and_terminal_exact": all(
                item["dense_sparse_exact"] == item["comparisons"] for item in details),
            "native_split_native_generated_ids_text_and_terminal_exact": all(
                item["native_split_exact"] == item["comparisons"] for item in details),
        },
        "by_configuration_and_budget": details,
    }


def audit_rows(
    rows: Sequence[Mapping[str, Any]],
    cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    *,
    split: str,
    generation_config_bytes: bytes,
    expected_generation_config_sha256: str,
    case_geometry: Mapping[tuple[int, int], Mapping[str, int]],
    expected_configuration_provenance: Mapping[str, Mapping[str, str]],
    expected_receiver_placement: Mapping[str, str],
) -> dict[str, Any]:
    """Validate rows against independently supplied cases/geometry/public EOS.

    Case reconstruction, tokenizer/source/checkpoint admission and the final
    split firewall remain the caller's responsibility; the CLI stays closed.
    Expected provenance/placement must be reconstructed from verified external
    proofs, never copied from rows to satisfy equality. Smoke uses two bases;
    development/final preserve the exact 64-base, 28,800-row protocol.
    """

    load_policy()
    require(split in SPLITS, "unknown audit split")
    base_count = SPLITS[split]
    expected_provenance_sha256 = validate_expected_configuration_provenance(expected_configuration_provenance)
    expected_placement_sha256 = validate_expected_receiver_placement(expected_receiver_placement)
    expected_eos_ids = generation_eos_ids(
        generation_config_bytes, expected_sha256=expected_generation_config_sha256)
    case_by_index = validate_cases(cases_by_budget, split=split)
    geometry_sha256 = validate_case_geometry(case_by_index, case_geometry)
    require(len(rows) == len(CHECKPOINTS) * len(BUDGETS) * base_count * ROWS_PER_CASE,
            "raw-row count differs")
    expected = expected_row_keys(split=split)
    expected_sequence = expected_row_sequence(split=split)
    observed: set[tuple[str, int, int, str, int | None, int]] = set()
    observed_sequence: list[tuple[str, int, int, str, int | None, int]] = []
    base_identities: dict[int, str] = {}
    case_identities: set[str] = set()
    placements: set[str] = set()
    provenance_by_configuration: dict[str, Mapping[str, Any]] = {}
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    paired: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}
    protocol_records: dict[tuple[str, int, int, str, int | None], Mapping[str, Any]] = {}
    expected_policy_sha256 = POLICY_SHA256
    expected_adapter_sha256 = ADAPTER_SHA256

    for row in rows:
        require(isinstance(row, Mapping) and set(row) == ROW_KEYS, "raw-row fields differ")
        require(row["schema_version"] == ROW_SCHEMA and row["split"] == split,
                "raw-row schema/split differs")
        checkpoint, budget, base, arm, repeat, order_index = (
            row["checkpoint_configuration"], row["budget"], row["base_index"],
            row["arm"], row["paired_repeat"], row["order_index"],
        )
        require(checkpoint in CHECKPOINTS and budget in BUDGETS
                and isinstance(base, int) and not isinstance(base, bool) and 0 <= base < base_count,
                "row matrix identity differs")
        require((arm in PAIRED_ARMS and repeat in REPEATS and order_index in (0, 1, 2))
                or (arm in CONTROLS and repeat is None
                    and order_index == len(PAIRED_ARMS) + CONTROLS.index(arm)),
                "row repeat/control/order schedule differs")
        key = (checkpoint, budget, base, arm, repeat, order_index)
        require(key not in observed, "duplicate raw-row key")
        observed.add(key)
        observed_sequence.append(key)
        case = case_by_index[(budget, base)]
        identity = (_sha_text(case["base_id"]), _sha_text(case["id"]))
        require(
            row["base_id_sha256"] == identity[0]
            and row["case_id_sha256"] == identity[1]
            and row["prepared_case_id_sha256"] == case["prepared_case_id_sha256"]
            and row["prepared_case_sha256"] == case["prepared_case_sha256"]
            and row["selected_question_sha256"] == case["selected_question_sha256"],
                "row does not match the local private case identity")
        require(base_identities.setdefault(base, identity[0]) == identity[0],
                "base identity changed across lengths or arms")
        case_identities.add(identity[1])
        _validate_provenance(
            row["provenance"],
            expected_policy_sha256=expected_policy_sha256,
            expected_adapter_sha256=expected_adapter_sha256,
        )
        require(row["provenance"] == expected_configuration_provenance[checkpoint],
                "row provenance differs from externally supplied configuration evidence")
        previous_provenance = provenance_by_configuration.setdefault(checkpoint, row["provenance"])
        require(previous_provenance == row["provenance"],
                "provenance changed within a checkpoint configuration")
        output = row["adapter_output"]
        require(isinstance(output, Mapping) and "case" not in output,
                "raw row contains private case identity")
        record = _validate_output(output, row=row, case=case, tokenizer=tokenizer,
                                  geometry=case_geometry[(budget, base)], expected_eos_ids=expected_eos_ids,
                                  expected_receiver_placement=expected_receiver_placement)
        protocol_records[(checkpoint, budget, base, arm, repeat)] = record
        placements.add(record["placement"])
        grouped[(checkpoint, budget, arm)].append(record)
        if arm in PAIRED_ARMS:
            paired[(checkpoint, budget, base, arm, repeat)] = record

    require(observed == expected, "raw-row matrix is incomplete")
    require(tuple(observed_sequence) == expected_sequence, "raw-row order differs")
    require(len(base_identities) == base_count and len(case_identities) == base_count * len(BUDGETS)
            and placements == {expected_placement_sha256},
            "shared case identity or receiver placement differs")
    required_parity = required_output_parity(protocol_records, split=split)
    require(all(required_parity["gates"].values()), "required dense/sparse or native/split-native parity differs")

    quality = []
    for checkpoint in CHECKPOINTS:
        for budget in BUDGETS:
            for arm in PAIRED_ARMS + CONTROLS:
                records = grouped[(checkpoint, budget, arm)]
                expected_count = base_count * (3 if arm in PAIRED_ARMS else 1)
                require(len(records) == expected_count, "arm/repeat coverage differs")
                quality.append({
                    "checkpoint_configuration": checkpoint,
                    "evaluation_budget": budget,
                    "arm": arm,
                    **_quality_summary(records),
                })

    parity = []
    latency = []
    for checkpoint in CHECKPOINTS:
        for budget in BUDGETS:
            for arm in ("dense", "sparse"):
                exact = 0
                base_deltas: list[float] = []
                base_ratios: list[float] = []
                for base in range(base_count):
                    deltas: list[float] = []
                    ratios: list[float] = []
                    for repeat in REPEATS:
                        native = paired[(checkpoint, budget, base, "native", repeat)]
                        transfer = paired[(checkpoint, budget, base, arm, repeat)]
                        exact += int(
                            native["trace"] == transfer["trace"]
                            and native["decoded"] == transfer["decoded"]
                        )
                        deltas.append(transfer["latency"] - native["latency"])
                        ratios.append(transfer["latency"] / native["latency"])
                    base_deltas.append(_mean(deltas))
                    base_ratios.append(_mean(ratios))
                parity.append({
                    "checkpoint_configuration": checkpoint,
                    "evaluation_budget": budget,
                    "arm": arm,
                    "paired_rows": base_count * 3,
                    "exact_output_parity_count": exact,
                    "exact_output_parity_rate": exact / (base_count * 3),
                })
                latency.append({
                    "checkpoint_configuration": checkpoint,
                    "evaluation_budget": budget,
                    "arm": arm,
                    "cluster_unit": "base_index",
                    "base_clusters": base_count,
                    "repeats_per_base": 3,
                    "mean_base_mean_delta_ms": _mean(base_deltas),
                    "median_base_mean_delta_ms": statistics.median(base_deltas),
                    "mean_base_mean_ratio": _mean(base_ratios),
                    "median_base_mean_ratio": statistics.median(base_ratios),
                })

    return {
        "schema_version": AUDIT_SCHEMA,
        "split": split,
        "raw_rows": len(rows),
        "logical_cases": base_count * len(BUDGETS) * len(CHECKPOINTS),
        "unique_row_keys": len(observed),
        "row_order_verified": True,
        "shared_base_identities": len(base_identities),
        "budget_specific_case_identities": len(case_identities),
        "quality_is_descriptive": True,
        "quality_gate_applied": False,
        "all_questions_or_contexts_claim": False,
        "formal_admission_verified": False,
        "row_protocol_checks_passed": True,
        "configuration_provenance_matches_supplied_evidence": True,
        "expected_configuration_provenance_sha256": expected_provenance_sha256,
        "receiver_placement_matches_supplied_evidence": True,
        "expected_receiver_placement_sha256": expected_placement_sha256,
        "receiver_layer_counts": list(RECEIVER_LAYER_COUNTS),
        "generation_config_sha256": expected_generation_config_sha256,
        "expected_eos_token_ids": list(expected_eos_ids),
        "reconstructed_case_geometry_sha256": geometry_sha256,
        "private_case_reconstruction_performed_by_this_auditor": False,
        "required_output_parity": required_parity,
        "quality": quality,
        "paired_output_parity": parity,
        "paired_latency_base_clusters": latency,
        "source_sha256": {
            "policy": sha(POLICY_PATH),
            "runner": sha(RUNNER_PATH),
            "adapter": sha(ADAPTER_PATH),
            "runtime": sha(RUNTIME_PATH),
            "auditor": sha(Path(__file__)),
        },
    }


def run(
    *, rows_path: Path, cases_path: Path, output: Path, split: str,
    admission_contract: Mapping[str, Any] | None = None,
) -> None:
    """Fail before opening private cases or raw rows until proof schemas exist."""

    load_policy()
    require(split in SPLITS, "unknown audit split")
    require(output.absolute() == output.resolve() and not output.exists(),
            "new absolute audit output is required")
    require_admission_contract(admission_contract)
    raise AssertionError((rows_path, cases_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SPLITS), required=True)
    args = parser.parse_args()
    run(rows_path=args.rows, cases_path=args.cases, output=args.output, split=args.split)


if __name__ == "__main__":
    main()
