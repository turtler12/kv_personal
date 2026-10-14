#!/usr/bin/env python3
"""Independent, CPU-only audit scaffold for long-context evaluation rows.

The pure validators accept private cases only as in-memory values supplied on
the executing A100 host.  Reports contain aggregates and hashes, never prompt,
answer, or case payloads.  The CLI remains fail-closed because the formal host,
source, checkpoint, freshness, and split-admission proof schemas are not frozen.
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
RUNNER_PATH = HERE / "run_evaluation_v1.py"
ADAPTER_PATH = HERE / "long_context_evaluation_adapter_v2.py"
POLICY_SCHEMA = "scale72-long-context-evaluation-case-policy/v1"
ROW_SCHEMA = "scale72-long-context-evaluation-run/v1"
ADAPTER_SCHEMA = "scale72-long-context-evaluation-adapter/v2"
AUDIT_SCHEMA = "independent-scale72-long-context-evaluation/v1"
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
SPLITS = {"development": 64, "final": 64}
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


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    policy = json.loads(path.read_bytes())
    require(
        policy.get("schema") == POLICY_SCHEMA
        and policy.get("outcomes_seen") is False
        and tuple(policy.get("lengths", ())) == BUDGETS
        and tuple(policy.get("mapper_configurations", ())) == CHECKPOINTS
        and policy.get("splits") == SPLITS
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


def expected_row_sequence() -> tuple[tuple[str, int, int, str, int | None, int], ...]:
    return tuple(
        (checkpoint, budget, base, arm, repeat, order_index)
        for checkpoint in CHECKPOINTS
        for budget in BUDGETS
        for base in range(64)
        for arm, repeat, order_index in _row_schedule(base)
    )


def expected_row_keys() -> set[tuple[str, int, int, str, int | None, int]]:
    return set(expected_row_sequence())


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


def _validate_output(
    output: Mapping[str, Any], *, row: Mapping[str, Any], case: Mapping[str, Any], tokenizer: Any
) -> dict[str, Any]:
    arm = row["arm"]
    require(set(output) == OUTPUT_KEYS, "adapter raw output fields differ")
    require(output["schema_version"] == ADAPTER_SCHEMA and output["arm"] == arm,
            "adapter schema/arm differs")
    generated = output["generated_ids"]
    with_terminal = output["generated_ids_with_terminal"]
    eos = output["eos_token_ids"]
    terminal = output["terminal_token_id"]
    require(_ints(generated) and _ints(with_terminal) and _ints(eos) and bool(eos),
            "generated/EOS token ids differ")
    require(len(eos) == len(set(eos)) and all(item >= 0 for item in eos), "EOS ids differ")
    require(all(item not in eos for item in generated), "generated ids include an unseparated EOS")
    terminated = output["terminated"]
    require(isinstance(terminated, bool), "termination flag differs")
    if terminated:
        require(isinstance(terminal, int) and not isinstance(terminal, bool) and terminal in eos,
                "terminal token is not an allowed EOS")
        require(with_terminal == generated + [terminal], "terminal EOS trace differs")
    else:
        require(terminal is None and with_terminal == generated, "nonterminal trace differs")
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
        and receipt.get("case_id_sha256") == _sha_text(case["id"])
        and isinstance(receipt.get("generation"), int)
        and receipt["generation"] > 0
        and receipt.get("scope") == "adapter_case_state",
        "cold metadata receipt differs",
    )
    require(
        isinstance(output["receiver_placement"], Mapping)
        and _is_sha(output["receiver_placement_sha256"])
        and _hash_json(output["receiver_placement"]) == output["receiver_placement_sha256"],
        "receiver placement hash differs",
    )
    require(output["requested_max_new_tokens"] == case["max_new_tokens"],
            "decode-position budget differs")
    for field in (
        "source_tokens", "target_prefix_tokens", "suffix_tokens", "prefix_cache_tokens",
        "target_input_tokens", "first_result_cache_tokens", "final_cache_tokens",
    ):
        require(isinstance(output[field], int) and not isinstance(output[field], bool) and output[field] >= 0,
                f"token geometry differs: {field}")
    require(
        output["target_prefix_tokens"] == case["target_prefix_tokens"]
        and output["suffix_tokens"] == case["selected_suffix_tokens"]
        and output["target_prefix_tokens"] + output["suffix_tokens"]
        + output["requested_max_new_tokens"] == case["selected_target_total_tokens"]
        and case["selected_target_total_tokens"] <= row["budget"],
        "selected-question target-token geometry differs",
    )
    require(_ints(output["target_forward_lengths"]) and bool(output["target_forward_lengths"]),
            "target forward geometry differs")
    require(output["timing_mode"] in {"end_to_end_noninstrumented", "instrumented_breakdown"},
            "timing mode differs")
    if arm in PAIRED_ARMS:
        require(output["timing_mode"] == "end_to_end_noninstrumented" and output["stage_ms"] is None,
                "paired timing must be noninstrumented")
    if arm in TRANSFER_ARMS:
        require(output["source_prefill_performed"] is True and output["fresh_source_prefill"] is True,
                "transfer row lacks fresh source prefill")
    else:
        require(output["source_prefill_performed"] is False and output["fresh_source_prefill"] is None,
                "native/control row source-prefill semantics differ")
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


def audit_rows(
    rows: Sequence[Mapping[str, Any]],
    cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    *,
    split: str,
) -> dict[str, Any]:
    """Validate and summarize one complete split without exporting case payloads."""

    load_policy()
    case_by_index = validate_cases(cases_by_budget, split=split)
    require(len(rows) == EXPECTED_ROWS, "raw-row count differs")
    expected = expected_row_keys()
    expected_sequence = expected_row_sequence()
    observed: set[tuple[str, int, int, str, int | None, int]] = set()
    observed_sequence: list[tuple[str, int, int, str, int | None, int]] = []
    base_identities: dict[int, str] = {}
    case_identities: set[str] = set()
    placements: set[str] = set()
    provenance_by_configuration: dict[str, Mapping[str, Any]] = {}
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    paired: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}
    expected_policy_sha256 = sha(POLICY_PATH)
    expected_adapter_sha256 = sha(ADAPTER_PATH)

    for row in rows:
        require(isinstance(row, Mapping) and set(row) == ROW_KEYS, "raw-row fields differ")
        require(row["schema_version"] == ROW_SCHEMA and row["split"] == split,
                "raw-row schema/split differs")
        checkpoint, budget, base, arm, repeat, order_index = (
            row["checkpoint_configuration"], row["budget"], row["base_index"],
            row["arm"], row["paired_repeat"], row["order_index"],
        )
        require(checkpoint in CHECKPOINTS and budget in BUDGETS
                and isinstance(base, int) and not isinstance(base, bool) and 0 <= base < 64,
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
        previous_provenance = provenance_by_configuration.setdefault(checkpoint, row["provenance"])
        require(previous_provenance == row["provenance"],
                "provenance changed within a checkpoint configuration")
        output = row["adapter_output"]
        require(isinstance(output, Mapping) and "case" not in output,
                "raw row contains private case identity")
        record = _validate_output(output, row=row, case=case, tokenizer=tokenizer)
        placements.add(record["placement"])
        grouped[(checkpoint, budget, arm)].append(record)
        if arm in PAIRED_ARMS:
            paired[(checkpoint, budget, base, arm, repeat)] = record

    require(observed == expected, "raw-row matrix is incomplete")
    require(tuple(observed_sequence) == expected_sequence, "raw-row order differs")
    require(len(base_identities) == 64 and len(case_identities) == 320 and len(placements) == 1,
            "shared case identity or receiver placement differs")

    quality = []
    for checkpoint in CHECKPOINTS:
        for budget in BUDGETS:
            for arm in PAIRED_ARMS + CONTROLS:
                records = grouped[(checkpoint, budget, arm)]
                expected_count = 64 * (3 if arm in PAIRED_ARMS else 1)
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
                for base in range(64):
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
                    "paired_rows": 64 * 3,
                    "exact_output_parity_count": exact,
                    "exact_output_parity_rate": exact / (64 * 3),
                })
                latency.append({
                    "checkpoint_configuration": checkpoint,
                    "evaluation_budget": budget,
                    "arm": arm,
                    "cluster_unit": "base_index",
                    "base_clusters": 64,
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
        "logical_cases": 64 * 5 * 6,
        "unique_row_keys": len(observed),
        "row_order_verified": True,
        "shared_base_identities": len(base_identities),
        "budget_specific_case_identities": len(case_identities),
        "quality_is_descriptive": True,
        "quality_gate_applied": False,
        "all_questions_or_contexts_claim": False,
        "formal_admission_verified": False,
        "quality": quality,
        "paired_output_parity": parity,
        "paired_latency_base_clusters": latency,
        "source_sha256": {
            "policy": sha(POLICY_PATH),
            "runner": sha(RUNNER_PATH),
            "adapter": sha(ADAPTER_PATH),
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
