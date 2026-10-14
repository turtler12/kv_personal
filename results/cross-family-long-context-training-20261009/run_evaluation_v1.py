#!/usr/bin/env python3
"""Fail-closed local orchestration for the frozen long-context evaluation matrix.

This runner freezes row identity, raw-result handling, and checkpoint mechanics.
It deliberately has no admission schema for capacity, numerical qualification,
training lineage, and full freshness evidence. ``run`` therefore cannot load a
model, private case, or checkpoint until a reviewed successor supplies one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
POLICY_PATH = HERE / "EVALUATION-CASE-POLICY-v1.json"
ADAPTER_PATH = HERE / "long_context_evaluation_adapter_v2.py"
SCHEMA = "scale72-long-context-evaluation-run/v1"
POLICY_SCHEMA = "scale72-long-context-evaluation-case-policy/v1"
ADAPTER_SCHEMA = "scale72-long-context-evaluation-adapter/v2"
TRAINING_SCHEMA = "scale72-long-context-training-run/v4"
PARENT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
CHECKPOINT_CONFIGURATIONS = (
    "untouched-parent", "train-8192", "train-16384", "train-32768", "train-49152", "train-65536",
)
BUDGETS = (8192, 16384, 32768, 49152, 65536)
MODE_BASES = {"smoke": 2, "development": 64, "final": 64}
PAIRED_ARMS = ("native", "dense", "sparse")
CONTROLS = ("split_native", "wrong_source", "wrong_native", "source_zero", "target_zero", "no_context")
PREREQUISITE_HASHES = {
    "evaluation_policy_sha256", "evaluation_adapter_sha256", "runtime_source_sha256",
    "source_inventory_sha256", "model_inventory_sha256", "target_runtime_config_sha256",
    "full_freshness_attestation_sha256", "training_lineage_sha256", "capacity_proof_sha256",
    "qualification_proof_sha256", "case_lock_sha256", "parent_checkpoint_sha256",
    "checkpoint_sha256",
    "evaluation_case_projection_sha256", "evaluation_case_materialization_done_sha256",
    "selected_private_cases_sha256",
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MissingAdmissionGate(RuntimeError):
    """Raised before private cases, models, checkpoints, or CUDA are touched."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    policy = json.loads(path.read_bytes())
    require(
        policy.get("schema") == POLICY_SCHEMA and policy.get("outcomes_seen") is False,
        "evaluation policy schema/outcome state differs",
    )
    require(
        tuple(policy.get("lengths", ())) == BUDGETS
        and tuple(policy.get("mapper_configurations", ())) == CHECKPOINT_CONFIGURATIONS
        and policy.get("splits") == {"development": 64, "final": 64}
        and policy.get("shared_bases_across_lengths_and_arms") is True
        and policy.get("paired_modes") == list(PAIRED_ARMS)
        and policy.get("paired_repeats") == 3
        and policy.get("controls_once") == list(CONTROLS)
        and policy.get("rows_per_case") == 15
        and policy.get("raw_rows_per_split") == 28800
        and policy.get("all_questions_or_all_contexts_quality_claim") is False,
        "frozen evaluation policy contract differs",
    )
    return policy


def rotated_order(repeat: int, base_index: int) -> tuple[str, ...]:
    require(repeat in (0, 1, 2) and isinstance(base_index, int) and not isinstance(base_index, bool)
            and base_index >= 0, "paired rotation inputs differ")
    offset = (repeat + base_index) % len(PAIRED_ARMS)
    return PAIRED_ARMS[offset:] + PAIRED_ARMS[:offset]


def row_schedule(base_index: int) -> tuple[tuple[str, int | None, int], ...]:
    paired = tuple(
        (arm, repeat, order_index)
        for repeat in range(3)
        for order_index, arm in enumerate(rotated_order(repeat, base_index))
    )
    return paired + tuple((arm, None, len(PAIRED_ARMS) + index) for index, arm in enumerate(CONTROLS))


def matrix(mode: str) -> list[dict[str, Any]]:
    require(mode in MODE_BASES, "unknown evaluation mode")
    return [
        {
            "checkpoint_configuration": checkpoint,
            "budget": budget,
            "base_index": base_index,
            "arm": arm,
            "paired_repeat": repeat,
            "order_index": order_index,
        }
        for checkpoint in CHECKPOINT_CONFIGURATIONS
        for budget in BUDGETS
        for base_index in range(MODE_BASES[mode])
        for arm, repeat, order_index in row_schedule(base_index)
    ]


def planned_rows(mode: str) -> int:
    require(mode in MODE_BASES, "unknown evaluation mode")
    return len(CHECKPOINT_CONFIGURATIONS) * len(BUDGETS) * MODE_BASES[mode] * len(row_schedule(0))


def verify_checkpoint_configuration(configuration: Mapping[str, Any]) -> None:
    """Bind all five fixed final overlays plus the untouched parent.

    This inventory intentionally contains no score, rank, or fallback field, so
    development/final results cannot select a checkpoint through this boundary.
    The checkpoint bytes themselves are separately checked by
    :func:`load_residual_overlay` before application.
    """

    require(set(configuration) == set(CHECKPOINT_CONFIGURATIONS), "checkpoint configuration inventory differs")
    parent = configuration["untouched-parent"]
    require(
        isinstance(parent, Mapping)
        and set(parent) == {"kind", "parent_checkpoint", "parent_checkpoint_sha256"}
        and parent.get("kind") == "untouched-parent"
        and isinstance(parent.get("parent_checkpoint"), str)
        and bool(parent["parent_checkpoint"])
        and parent.get("parent_checkpoint_sha256") == PARENT_SHA256,
        "untouched parent checkpoint binding differs",
    )
    for budget in BUDGETS:
        record = configuration[f"train-{budget}"]
        require(
            isinstance(record, Mapping)
            and set(record)
            == {
                "kind", "checkpoint", "checkpoint_sha256", "parent_checkpoint_sha256",
                "training_proof_sha256", "budget", "update",
            }
            and record.get("kind") == "residual-overlay"
            and isinstance(record.get("checkpoint"), str)
            and bool(record["checkpoint"])
            and all(is_sha256(record.get(field)) for field in ("checkpoint_sha256", "training_proof_sha256"))
            and record.get("parent_checkpoint_sha256") == PARENT_SHA256
            and record.get("budget") == budget
            and record.get("update") == 64,
            f"checkpoint record binding differs: train-{budget}",
        )


def load_residual_overlay(path: Path, *, expected_sha256: str, budget: int) -> Mapping[str, Any]:
    """Read a fixed, residual-only training-v4 checkpoint on CPU.

    This is intentionally separate from admission and is only callable by a
    future admitted executor. It cannot silently load a full mapper or a
    checkpoint derived from a different parent.
    """

    require(budget in BUDGETS and is_sha256(expected_sha256) and path.is_file(), "overlay path/hash differs")
    require(sha(path) == expected_sha256, "residual checkpoint SHA256 differs")
    import torch  # Local import keeps planning and policy checks torch-free.

    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(
        isinstance(payload, Mapping)
        and set(payload) == {"schema_version", "parent_sha256", "update", "budget", "state_dict"}
        and payload.get("schema_version") == TRAINING_SCHEMA
        and payload.get("parent_sha256") == PARENT_SHA256
        and payload.get("update") == 64
        and payload.get("budget") == budget,
        "residual checkpoint metadata differs",
    )
    state = payload["state_dict"]
    require(isinstance(state, Mapping) and set(state) == {"down", "up"}, "checkpoint is not residual-only")
    for name, tensor in state.items():
        require(
            isinstance(tensor, torch.Tensor)
            and tensor.device.type == "cpu"
            and tensor.is_floating_point()
            and bool(torch.isfinite(tensor).all()),
            f"residual checkpoint tensor differs: {name}",
        )
    return payload


def held_out_lock_payload(
    *, split: str, cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]]
) -> dict[str, Any]:
    """Bind 64 shared bases and every budget-specific private case by hash."""

    require(split in MODE_BASES and set(cases_by_budget) == set(BUDGETS),
            "held-out split/budget inventory differs")
    rows: list[dict[str, Any]] = []
    shared_bases: list[str] | None = None
    case_hashes: set[str] = set()
    for budget in BUDGETS:
        cases = cases_by_budget[budget]
        require(len(cases) == MODE_BASES[split], "held-out split/count differs")
        bases: list[str] = []
        for base_index, case in enumerate(cases):
            require(
                case.get("budget") == budget
                and case.get("base_index") == base_index
                and all(isinstance(case.get(field), str) and case[field] for field in (
                    "base_id", "id", "prepared_case_id_sha256", "prepared_case_sha256",
                    "selected_question_sha256",
                ))
                and all(is_sha256(case[field]) for field in (
                    "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256",
                )),
                "held-out budget-specific case fields differ",
            )
            base_hash = hashlib.sha256(case["base_id"].encode()).hexdigest()
            case_hash = hashlib.sha256(case["id"].encode()).hexdigest()
            require(case_hash == case["prepared_case_id_sha256"] and case_hash not in case_hashes,
                    "held-out case identity/hash differs")
            case_hashes.add(case_hash)
            bases.append(base_hash)
            rows.append({
                "budget": budget,
                "base_index": base_index,
                "base_id_sha256": base_hash,
                "case_id_sha256": case_hash,
                "prepared_case_id_sha256": case["prepared_case_id_sha256"],
                "prepared_case_sha256": case["prepared_case_sha256"],
                "selected_question_sha256": case["selected_question_sha256"],
            })
        if shared_bases is None:
            shared_bases = bases
        require(bases == shared_bases and len(set(bases)) == len(bases),
                "held-out shared bases differ across budgets")
    payload = {
        "schema_version": SCHEMA,
        "kind": "held-out-case-lock",
        "split": split,
        "base_count": MODE_BASES[split],
        "budgets": list(BUDGETS),
        "rows": rows,
    }
    payload["rows_sha256"] = hash_json(rows)
    return payload


def lock_held_out_cases(
    path: Path, *, split: str, cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]]
) -> dict[str, Any]:
    """Write a one-time, hash-only lock for the frozen original-case selection."""

    if path.exists():
        raise FileExistsError(path)
    require(path.parent.is_dir(), "held-out lock parent must exist")
    payload = held_out_lock_payload(split=split, cases_by_budget=cases_by_budget)
    with path.open("x") as stream:
        stream.write(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    path.chmod(0o400)
    return payload


def verify_locked_case(
    lock: Mapping[str, Any], *, split: str, budget: int, base_index: int, case: Mapping[str, Any]
) -> None:
    """Bind a scheduled row to one exact budget-specific private case."""

    expected = {"schema_version", "kind", "split", "base_count", "budgets", "rows", "rows_sha256"}
    require(
        set(lock) == expected
        and lock.get("schema_version") == SCHEMA
        and lock.get("kind") == "held-out-case-lock"
        and lock.get("split") == split
        and lock.get("base_count") == MODE_BASES.get(split)
        and lock.get("budgets") == list(BUDGETS)
        and isinstance(lock.get("rows"), list)
        and len(lock["rows"]) == len(BUDGETS) * MODE_BASES[split]
        and lock.get("rows_sha256") == hash_json(lock["rows"]),
        "held-out lock schema differs",
    )
    require(budget in BUDGETS and 0 <= base_index < MODE_BASES[split], "held-out row index differs")
    record = lock["rows"][BUDGETS.index(budget) * MODE_BASES[split] + base_index]
    require(
        record.get("budget") == budget
        and record.get("base_index") == base_index
        and hashlib.sha256(str(case.get("base_id", "")).encode()).hexdigest() == record.get("base_id_sha256")
        and hashlib.sha256(str(case.get("id", "")).encode()).hexdigest() == record.get("case_id_sha256")
        and all(case.get(field) == record.get(field) for field in (
            "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256",
        )),
        "case identity does not match held-out lock",
    )


def verify_provenance(provenance: Mapping[str, Any]) -> None:
    """Require every raw row to carry the frozen evidence hash graph."""

    require(set(provenance) == PREREQUISITE_HASHES, "evaluation provenance fields differ")
    require(all(is_sha256(value) for value in provenance.values()), "evaluation provenance hash differs")
    require(provenance["evaluation_policy_sha256"] == sha(POLICY_PATH), "evaluation policy hash differs")
    require(provenance["evaluation_adapter_sha256"] == sha(ADAPTER_PATH), "evaluation adapter-v2 hash differs")
    require(provenance["parent_checkpoint_sha256"] == PARENT_SHA256, "parent checkpoint hash differs")


def require_admission_contract(contract: Mapping[str, Any] | None) -> None:
    """Keep the scaffold non-executable until reviewed evidence schemas are frozen."""

    if contract is None:
        raise MissingAdmissionGate(
            "evaluation admission lacks canonical qualification, public-capacity, training-lineage, and freshness proof contracts"
        )
    raise MissingAdmissionGate(
        "evaluation admission contract schema is not frozen; refusing unreviewed proof interpretation"
    )


def validate_adapter_output(value: Mapping[str, Any], *, arm: str) -> None:
    """Require adapter-v2's exact generated IDs and terminal EOS convention."""

    required = {
        "schema_version", "case", "arm", "generated_ids", "generated_ids_with_terminal", "terminal_token_id",
        "eos_token_ids", "terminated", "finite_logits", "answer", "correct", "counterfactual_correct",
        "receiver_placement_sha256",
    }
    require(
        required <= set(value)
        and value.get("schema_version") == ADAPTER_SCHEMA
        and value.get("arm") == arm
        and value.get("finite_logits") is True,
        "adapter-v2 output schema/arm differs",
    )
    generated, terminal, eos = value["generated_ids"], value["terminal_token_id"], value["eos_token_ids"]
    with_terminal = value["generated_ids_with_terminal"]
    require(
        isinstance(generated, list)
        and isinstance(with_terminal, list)
        and all(isinstance(item, int) for item in generated + with_terminal)
        and isinstance(eos, list)
        and bool(eos)
        and all(isinstance(item, int) for item in eos),
        "adapter token output differs",
    )
    if value["terminated"] is True:
        require(
            isinstance(terminal, int) and terminal in eos and with_terminal == generated + [terminal],
            "adapter terminal EOS differs",
        )
    else:
        require(terminal is None and with_terminal == generated and all(item not in eos for item in generated), "adapter nonterminal EOS differs")


def make_row(
    *,
    split: str,
    schedule_item: Mapping[str, Any],
    case: Mapping[str, Any],
    output: Mapping[str, Any],
    provenance: Mapping[str, Any],
    held_out_lock: Mapping[str, Any],
) -> dict[str, Any]:
    """Store exact output/EOS values while retaining only hashes of private case IDs."""

    require(isinstance(case.get("base_id"), str) and case["base_id"], "held-out case base id differs")
    require(isinstance(case.get("id"), str) and case["id"], "held-out case id differs")
    arm, repeat, order_index = (
        schedule_item.get("arm"), schedule_item.get("paired_repeat"), schedule_item.get("order_index")
    )
    require(
        (arm in PAIRED_ARMS and repeat in (0, 1, 2) and order_index in (0, 1, 2))
        or (arm in CONTROLS and repeat is None and order_index == len(PAIRED_ARMS) + CONTROLS.index(arm)),
        "scheduled arm/repeat/order differs",
    )
    require(
        case.get("budget") == schedule_item.get("budget")
        and case.get("base_index") == schedule_item.get("base_index")
        and all(is_sha256(case.get(field)) for field in (
            "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256",
        )),
        "scheduled budget-specific case differs",
    )
    validate_adapter_output(output, arm=str(schedule_item["arm"]))
    require(output.get("case") == case["id"], "adapter output case differs from scheduled case")
    verify_provenance(provenance)
    verify_locked_case(
        held_out_lock, split=split, budget=int(schedule_item["budget"]),
        base_index=int(schedule_item["base_index"]), case=case,
    )
    require(provenance["case_lock_sha256"] == hash_json(held_out_lock), "case lock hash differs")
    raw_output = {key: value for key, value in output.items() if key != "case"}
    return {
        "schema_version": SCHEMA,
        "split": split,
        "checkpoint_configuration": schedule_item["checkpoint_configuration"],
        "budget": schedule_item["budget"],
        "base_index": schedule_item["base_index"],
        "arm": schedule_item["arm"],
        "paired_repeat": schedule_item["paired_repeat"],
        "order_index": schedule_item["order_index"],
        "base_id_sha256": hashlib.sha256(case["base_id"].encode()).hexdigest(),
        "case_id_sha256": hashlib.sha256(case["id"].encode()).hexdigest(),
        "prepared_case_id_sha256": case["prepared_case_id_sha256"],
        "prepared_case_sha256": case["prepared_case_sha256"],
        "selected_question_sha256": case["selected_question_sha256"],
        "provenance": dict(provenance),
        "adapter_output": raw_output,
    }


def write_raw_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    """Write raw JSONL once; aggregation and checkpoint selection are absent."""

    if path.exists():
        raise FileExistsError(path)
    require(path.parent.is_dir(), "raw evaluation output parent must exist")
    count = 0
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    require(count > 0, "raw evaluation rows must be nonempty")
    path.chmod(0o400)
    return sha(path)


def run(*, mode: str, output: Path, admission_contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Do no private/model/checkpoint work until a real proof contract is reviewed."""

    load_policy()
    require(mode in MODE_BASES, "unknown evaluation mode")
    require(output.absolute() == output.resolve() and not output.exists(), "new absolute output is required")
    require_admission_contract(admission_contract)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(MODE_BASES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(mode=args.mode, output=args.output)


if __name__ == "__main__":
    main()
