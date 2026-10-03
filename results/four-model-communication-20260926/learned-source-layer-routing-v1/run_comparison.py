"""Validate a retrieved routing run and publish its frozen CPU comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
DEFAULT_COMPARATOR = HERE / "compare_routing.py"
PARENT_SHA256 = "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
PARENT_BYTES = 392_226_317
PREPARED_SHA256 = "c91e70ee123c45261399769d6a3d0459f919b2e109c20db66ae082c946b5c6a6"
PROTOCOL_SHA256 = "1ea4ff95bece1988befe00b76fd4b83d80a3aba88432a96806f4fc8025819939"
PROTOCOL_BYTES = 8_011
COMPARATOR_SHA256 = "e3ab0f5d23dc86a67323e8d25d5d6f86f96e87bd29b5613b2492129641398e23"
COMPARATOR_BYTES = 31_065
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
ROLES = ("parent", "fixed", "routed")
ARMS = ("fixed", "routed")
RELEASE_FIELDS = {
    "schema", "host_scope", "protocol_sha256", "run_pid", "monitor_pid",
    "returncode", "driver_running", "run_process_absent", "monitor_process_absent",
    "allocated_after_cublas_clear", "reserved_after_cleanup", "strict_zero_cleanup",
    "gpu_lane_released", "lock_device", "lock_inode", "lock_free",
    "quality_certified", "evidence_unix",
}
TEACHER_RECEIPT_FIELDS = {
    "schema", "host_scope", "protocol_sha256", "teacher_index_sha256",
    "references", "records", "all_regular_files", "all_hashes_match",
    "all_sizes_match", "quality_certified", "evidence_unix",
}


class ComparisonPublishError(ValueError):
    """Retrieved execution evidence is incomplete, stale, or inconsistent."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonPublishError(f"required regular file missing: {path}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)}


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonPublishError(f"required regular file missing: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ComparisonPublishError(f"JSON object required: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonPublishError(f"required regular file missing: {path}")
    rows = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ComparisonPublishError(f"JSONL object required: {path}:{index}")
        rows.append(value)
    return rows


def load_comparator(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("frozen_routing_comparator", path)
    if spec is None or spec.loader is None:
        raise ComparisonPublishError("frozen comparator cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "compare_routing", None)):
        raise ComparisonPublishError("frozen comparator API missing")
    return module


def _finite_time(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _lifecycle(
    run_root: Path,
    protocol_path: Path,
    exit_path: Path,
    release_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_sha = sha256(protocol_path)
    if (run_root / "FAILED.json").exists() or (run_root / "FAILED.json").is_symlink():
        raise ComparisonPublishError("FAILED evidence coexists with completed run")
    run = read_json(run_root / "RUN.json")
    done = read_json(run_root / "DONE.json")
    result = read_json(run_root / "result.json")
    execution = read_json(run_root / "execution-result.json")
    exited = read_json(exit_path)
    release = read_json(release_path)
    cleanup = result.get("final_cleanup")
    if (
        run.get("pid") != done.get("pid")
        or run.get("protocol_sha256") != protocol_sha
        or done.get("protocol_sha256") != protocol_sha
        or done.get("result_sha256") != sha256(run_root / "result.json")
        or done.get("quality_certified") is not False
        or done.get("promotion_allowed") is not False
        or exited.get("pid") != done.get("pid")
        or exited.get("protocol_sha256") != protocol_sha
        or exited.get("returncode") != 0
        or exited.get("driver_running") is not False
        or exited.get("error") is not None
        or not isinstance(cleanup, Mapping)
        or cleanup.get("allocated_after_cublas_clear") != 0
        or cleanup.get("reserved_after_cleanup") != 0
        or {key: value for key, value in result.items() if key != "final_cleanup"} != execution
    ):
        raise ComparisonPublishError("run lifecycle, result hash, or cleanup changed")
    if not isinstance(release, Mapping) or set(release) != RELEASE_FIELDS:
        raise ComparisonPublishError("training release fields changed")
    if (
        release.get("schema") != "learned-source-layer-routing-training-release/v1"
        or release.get("host_scope") != "remote_execution_host"
        or release.get("protocol_sha256") != protocol_sha
        or release.get("run_pid") != done.get("pid")
        or release.get("monitor_pid") != exited.get("monitor_pid")
        or release.get("returncode") != 0
        or release.get("driver_running") is not False
        or release.get("run_process_absent") is not True
        or release.get("monitor_process_absent") is not True
        or release.get("allocated_after_cublas_clear") != 0
        or release.get("reserved_after_cleanup") != 0
        or release.get("strict_zero_cleanup") is not True
        or release.get("gpu_lane_released") is not True
        or release.get("lock_device") != 64_769
        or release.get("lock_inode") != 19_190_451
        or release.get("lock_free") is not True
        or release.get("quality_certified") is not False
        or not _finite_time(release.get("evidence_unix"))
    ):
        raise ComparisonPublishError("host-scoped training release changed")
    return result, execution, release


def _protocol_inputs(
    protocol_path: Path,
    contract_path: Path,
    prepared_path: Path,
    comparator_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = read_json(protocol_path)
    contract = read_json(contract_path)
    prepared = read_json(prepared_path)
    comparator = binding(comparator_path)
    inputs = protocol.get("inputs")
    if (
        sha256(protocol_path) != PROTOCOL_SHA256
        or protocol_path.stat().st_size != PROTOCOL_BYTES
        or comparator["sha256"] != COMPARATOR_SHA256
        or comparator["bytes"] != COMPARATOR_BYTES
        or protocol.get("schema") != "learned-source-layer-routing-training-protocol/v1"
        or protocol.get("expected_recipient_forwards") != 2_832
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or not isinstance(inputs, Mapping)
        or inputs.get("decision_contract", {}).get("sha256") != sha256(contract_path)
        or inputs.get("prepared", {}).get("sha256") != sha256(prepared_path)
        or inputs.get("parent_checkpoint", {}).get("sha256") != PARENT_SHA256
        or contract.get("schema") != "learned-source-layer-routing-decision-contract/v1"
        or contract.get("status") != "FROZEN"
        or contract.get("prepared_binding", {}).get("prepared_sha256") != PREPARED_SHA256
        or contract.get("lifecycle", {}).get("quality_certified") is not False
        or contract.get("lifecycle", {}).get("promotion_allowed") is not False
        or prepared.get("schema") != "learned-source-layer-routing-prepared/v1"
        or prepared.get("prepared_sha256") != PREPARED_SHA256
        or len(prepared.get("pairs", [])) != 64
        or len(prepared.get("directions", [])) != 128
    ):
        raise ComparisonPublishError("frozen protocol, contract, prepared, or comparator changed")
    return protocol, contract, prepared, comparator


def _runtime_plan(run_root: Path, protocol: Mapping[str, Any], protocol_path: Path) -> None:
    plan = read_json(run_root / "runtime-plan.json")
    bindings = plan.get("bindings")
    paired = plan.get("paired_source_training")
    protocol_binding = bindings.get("protocol") if isinstance(bindings, Mapping) else None
    checkpoint = bindings.get("checkpoint") if isinstance(bindings, Mapping) else None
    decision = bindings.get("routing_decision_contract") if isinstance(bindings, Mapping) else None
    expected_protocol = binding(protocol_path)
    if (
        not isinstance(bindings, Mapping)
        or not isinstance(paired, Mapping)
        or not isinstance(protocol_binding, Mapping)
        or protocol_binding.get("sha256") != expected_protocol["sha256"]
        or protocol_binding.get("bytes") != expected_protocol["bytes"]
        or checkpoint != protocol["inputs"]["parent_checkpoint"]
        or decision != protocol["inputs"]["decision_contract"]
        or plan.get("training_allowed") is not True
        or paired != {
            "experiment": "learned-source-layer-routing",
            "updates_per_arm": 128,
            "expected_recipient_forwards": 2_832,
            "seed": 2_026_093_001,
            "protocol_sha256": PROTOCOL_SHA256,
            "prepared_sha256": PREPARED_SHA256,
        }
        or not isinstance(plan.get("plan_sha256"), str)
    ):
        raise ComparisonPublishError("runtime plan bindings changed")
    claimed = plan["plan_sha256"]
    without_hash = dict(plan)
    without_hash.pop("plan_sha256")
    if claimed != canonical_sha256(without_hash):
        raise ComparisonPublishError("runtime plan canonical hash changed")


def _optimizer(value: Any, arm: str) -> None:
    if not isinstance(value, Mapping):
        raise ComparisonPublishError(f"{arm} optimizer audit missing")
    groups = value.get("parameter_groups")
    names = ["base_adapter"] + (["source_layer_router"] if arm == "routed" else [])
    if (
        set(value) != {
            "name", "eps", "foreach", "base_lr", "base_weight_decay",
            "router_lr", "router_weight_decay", "parameter_groups",
        }
        or value.get("name") != "AdamW"
        or value.get("eps") != 1e-6
        or value.get("foreach") is not False
        or value.get("base_lr") != 3e-5
        or value.get("base_weight_decay") != 0.01
        or not isinstance(groups, list)
        or [group.get("name") for group in groups if isinstance(group, Mapping)] != names
        or len(groups) != len(names)
        or any(
            not isinstance(group, Mapping)
            or set(group) != {"name", "lr", "weight_decay", "parameter_count"}
            or isinstance(group.get("parameter_count"), bool)
            or not isinstance(group.get("parameter_count"), int)
            or group["parameter_count"] <= 0
            for group in groups
        )
        or groups[0].get("lr") != 3e-5
        or groups[0].get("weight_decay") != 0.01
    ):
        raise ComparisonPublishError(f"{arm} optimizer audit changed")
    if arm == "fixed" and (
        value.get("router_lr") is not None or value.get("router_weight_decay") is not None
    ):
        raise ComparisonPublishError("fixed optimizer unexpectedly includes router settings")
    if arm == "routed" and (
        value.get("router_lr") != 3e-3 or value.get("router_weight_decay") != 0.0
        or groups[1].get("lr") != 3e-3
        or groups[1].get("weight_decay") != 0.0
        or groups[1].get("parameter_count") != 1_152
    ):
        raise ComparisonPublishError("routed optimizer audit changed")


def _checkpoint(
    value: Any,
    arm: str,
    run_root: Path,
) -> bool:
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "bytes", "schema", "step", "arm",
        "parent_checkpoint_sha256", "source_identity", "target_identity",
    }:
        raise ComparisonPublishError(f"{arm} checkpoint binding fields changed")
    if (
        value.get("schema") != "learned-source-layer-routing-endpoint/v1"
        or value.get("step") != 128
        or value.get("arm") != arm
        or value.get("parent_checkpoint_sha256") != PARENT_SHA256
        or value.get("source_identity") != SOURCE_IDENTITY
        or value.get("target_identity") != TARGET_IDENTITY
        or not isinstance(value.get("sha256"), str)
        or len(value["sha256"]) != 64
        or not isinstance(value.get("bytes"), int)
        or value["bytes"] <= 0
    ):
        raise ComparisonPublishError(f"{arm} checkpoint binding changed")
    local = run_root / arm / "endpoint.pt"
    if not local.exists():
        return False
    if local.is_symlink() or local.stat().st_size != value["bytes"] or sha256(local) != value["sha256"]:
        raise ComparisonPublishError(f"retrieved {arm} checkpoint bytes differ from binding")
    return True


def _initial_replay(stage: Mapping[str, Any], result: Mapping[str, Any], arm: str) -> None:
    replay = stage.get("initial_replay")
    augmented = result.get("initial_replay", {}).get(arm)
    if not isinstance(replay, Mapping) or not isinstance(augmented, Mapping):
        raise ComparisonPublishError(f"{arm} initial replay crosslink changed")
    rows = replay.get("rows")
    augmented_rows = augmented.get("rows")
    if (
        replay.get("directions") != 8
        or replay.get("cache_exact") is not True
        or {key: augmented.get(key) for key in ("directions", "cache_exact")} != {
            "directions": 8, "cache_exact": True,
        }
        or not isinstance(rows, list)
        or len(rows) != 8
        or not isinstance(augmented_rows, list)
        or len(augmented_rows) != 8
        or any(
            not isinstance(row, Mapping)
            or set(row) != {
                "direction_id", "cache_exact", "candidate_own_nll",
                "parent_replay_deferred_until_postfreeze_diagnostic",
            }
            or row.get("cache_exact") is not True
            or row.get("parent_replay_deferred_until_postfreeze_diagnostic") is not True
            or not _finite_number(row.get("candidate_own_nll"))
            for row in rows
        )
        or any(
            not isinstance(row, Mapping)
            or not isinstance(base, Mapping)
            or set(row) != set(base) | {"parent_own_nll", "absolute_nll_delta"}
            or {key: row.get(key) for key in base} != dict(base)
            or not _finite_number(row.get("parent_own_nll"))
            or not _finite_number(row.get("absolute_nll_delta"))
            or abs(float(row["candidate_own_nll"]) - float(row["parent_own_nll"])) > 1e-5
            or abs(float(row["absolute_nll_delta"]) - abs(
                float(row["candidate_own_nll"]) - float(row["parent_own_nll"])
            )) > 1e-12
            for base, row in zip(rows, augmented_rows, strict=True)
        )
    ):
        raise ComparisonPublishError(f"{arm} initial replay evidence changed")


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _stage_evidence(
    run_root: Path,
    result: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Mapping[str, Any]], bool]:
    training = result.get("training")
    if not isinstance(training, Mapping) or set(training) != set(ARMS):
        raise ComparisonPublishError("result training arms changed")
    rows: dict[str, list[dict[str, Any]]] = {}
    audits: dict[str, Mapping[str, Any]] = {}
    physical = True
    for arm in ARMS:
        stage = read_json(run_root / arm / "stage-result.json")
        rows[arm] = read_jsonl(run_root / arm / "training.jsonl")
        body = {
            key: value for key, value in stage.items()
            if key not in {"schema", "arm", "initial_replay", "quality_certified", "promotion_allowed"}
        }
        if (
            stage.get("schema") != "learned-source-layer-routing-training-stage-result/v1"
            or stage.get("arm") != arm
            or stage.get("quality_certified") is not False
            or stage.get("promotion_allowed") is not False
            or body != training[arm]
            or stage.get("updates") != 128
            or stage.get("teacher_forwards") != 256
            or stage.get("mapped_forwards") != 512
            or stage.get("fresh_optimizer") is not True
            or len(rows[arm]) != 128
            or stage.get("adapter_before") == stage.get("adapter_after")
            or not isinstance(stage.get("adapter_after"), Mapping)
            or not isinstance(stage.get("parent_parameter_manifest"), Mapping)
        ):
            raise ComparisonPublishError(f"{arm} stage evidence changed")
        _optimizer(stage.get("optimizer"), arm)
        _initial_replay(stage, result, arm)
        route = stage.get("route_audit")
        if not isinstance(route, Mapping):
            raise ComparisonPublishError(f"{arm} route audit missing")
        audits[arm] = route
        physical = _checkpoint(stage.get("checkpoint"), arm, run_root) and physical
    if training["fixed"].get("parent_parameter_manifest") != training["routed"].get("parent_parameter_manifest"):
        raise ComparisonPublishError("fresh arms did not share the same parent manifest")
    parent = protocol.get("inputs", {}).get("parent_checkpoint", {})
    if parent.get("sha256") != PARENT_SHA256:
        raise ComparisonPublishError("parent endpoint binding changed")
    return rows, audits, physical


def _capture_verification(result: Mapping[str, Any], prepared: Mapping[str, Any]) -> None:
    evidence = result.get("capture_verification")
    raw_bytes = prepared.get("source_capture_contract", {}).get("raw_source_capture_bytes")
    capture_sizes = [
        math.prod(variant["source_geometry"]["content_shape"]) * 4
        for pair in prepared["pairs"] for variant in pair["variants"].values()
    ]
    if evidence != {
        "captures": 128,
        "cases": 64,
        "raw_content_bytes": raw_bytes,
        "maximum_one_capture_bytes": max(capture_sizes),
        "maximum_open_pairs": 1,
    }:
        raise ComparisonPublishError("capture verification changed")


def _expected_purposes(prepared: Mapping[str, Any]) -> list[str]:
    initial_ids = []
    for category in ("comparison", "lookup", "prose", "relation"):
        case_id = next(
            row["case_id"] for row in prepared["pairs"]
            if row["split"] == "optimization" and row["category"] == category
        )
        initial_ids.extend((f"{case_id}:original", f"{case_id}:counterfactual"))
    values = []
    for arm in ARMS:
        values.extend(f"initial:{arm}:{direction_id}:own" for direction_id in initial_ids)
        values.extend(
            f"step-{step:05d}:{variant}:{source_role}"
            for step in range(1, 129)
            for variant in ("original", "counterfactual")
            for source_role in ("own", "crossed")
        )
    values.extend(
        f"diagnostic:{role}:{row['case_id']}:{row['variant']}:{source_role}"
        for role in ROLES for row in prepared["directions"]
        for source_role in ("own", "crossed", "sourcezero")
    )
    return values


def _journal(run_root: Path, prepared: Mapping[str, Any]) -> None:
    rows = read_jsonl(run_root / "mapped-forward-journal.jsonl")
    expected = _expected_purposes(prepared)
    fields = {
        "execution_id", "purpose", "input_tokens", "input_ids_sha256", "input_ids",
        "case_id", "variant", "cache_length", "cache_present", "sourcezero_before_adapter",
    }
    if (
        len(rows) != 2_192
        or [row.get("purpose") for row in rows] != expected
        or any(
            set(row) != fields
            or row.get("execution_id") != row.get("purpose")
            or row.get("cache_present") is not True
            or not isinstance(row.get("input_ids"), list)
            or row.get("input_tokens") != len(row["input_ids"])
            or row.get("input_tokens") != _journal_geometry(row["purpose"], prepared)[0]
            or row.get("cache_length") != _journal_geometry(row["purpose"], prepared)[1]
            or not isinstance(row.get("input_ids_sha256"), str)
            or row["input_ids_sha256"] != canonical_sha256([row["input_ids"]])
            or row.get("sourcezero_before_adapter") is not row["purpose"].endswith(":sourcezero")
            or row.get("case_id") != _journal_identity(row["purpose"], prepared)[0]
            or row.get("variant") != _journal_identity(row["purpose"], prepared)[1]
            for row in rows
        )
        or sum(row["sourcezero_before_adapter"] is True for row in rows) != 384
    ):
        raise ComparisonPublishError("mapped forward journal changed")


def _journal_identity(purpose: str, prepared: Mapping[str, Any]) -> tuple[str, str]:
    fields = purpose.split(":")
    if fields[0].startswith("step-"):
        case_id = prepared["schedules"]["fixed"][int(fields[0][5:]) - 1]
        return str(case_id), fields[1]
    return fields[2], fields[3]


def _journal_geometry(purpose: str, prepared: Mapping[str, Any]) -> tuple[int, int]:
    case_id, variant = _journal_identity(purpose, prepared)
    pair = next(row for row in prepared["pairs"] if row["case_id"] == case_id)
    geometry = pair["variants"][variant]
    input_tokens = (
        geometry["target_geometry"]["suffix_ids"]["count"]
        + geometry["answer_boundary"]["count"]
    )
    return input_tokens, geometry["target_geometry"]["prefix_ids"]["count"]


def _teacher_references(
    run_root: Path,
    prepared: Mapping[str, Any],
    receipt_path: Path,
) -> bool:
    index_path = run_root / "diagnostic" / "teacher-index.json"
    index = read_json(index_path)
    receipt = read_json(receipt_path)
    records = index.get("records")
    receipt_records = receipt.get("records")
    expected = [
        (f"{pair['case_id']}:{variant}:teacher", pair["variants"][variant])
        for pair in prepared["pairs"] for variant in ("original", "counterfactual")
    ]
    if (
        set(index) != {
            "schema", "references", "records", "shared_across_checkpoint_roles",
            "quality_certified",
        }
        or index.get("schema") != "learned-source-layer-routing-teacher-references/v1"
        or index.get("references") != 128
        or index.get("shared_across_checkpoint_roles") != list(ROLES)
        or index.get("quality_certified") is not False
        or not isinstance(records, Mapping)
        or set(records) != {key for key, _variant in expected}
        or set(receipt) != TEACHER_RECEIPT_FIELDS
        or receipt.get("schema") != "learned-source-layer-routing-teacher-reference-verification/v1"
        or receipt.get("host_scope") != "remote_execution_host"
        or receipt.get("protocol_sha256") != PROTOCOL_SHA256
        or receipt.get("teacher_index_sha256") != sha256(index_path)
        or receipt.get("references") != 128
        or receipt.get("all_regular_files") is not True
        or receipt.get("all_hashes_match") is not True
        or receipt.get("all_sizes_match") is not True
        or receipt.get("quality_certified") is not False
        or not _finite_time(receipt.get("evidence_unix"))
        or not isinstance(receipt_records, Mapping)
        or set(receipt_records) != set(records)
    ):
        raise ComparisonPublishError("teacher reference index or remote verification changed")
    physical = True
    vocab_sizes = set()
    for ordinal, (key, variant) in enumerate(expected):
        record = records[key]
        verified = receipt_records[key]
        expected_tokens = variant["answer_boundary"]["count"] + 1
        if (
            not isinstance(record, Mapping)
            or set(record) != {"path", "sha256", "bytes", "shape", "dtype"}
            or Path(str(record.get("path", ""))).parent.name != "teacher-references"
            or Path(str(record.get("path", ""))).name != f"{ordinal:03d}.pt"
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in record["sha256"])
            or isinstance(record.get("bytes"), bool)
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] <= 0
            or not isinstance(record.get("shape"), list)
            or len(record["shape"]) != 3
            or record["shape"][:2] != [1, expected_tokens]
            or isinstance(record["shape"][2], bool)
            or not isinstance(record["shape"][2], int)
            or record["shape"][2] <= 0
            or record.get("dtype") != "torch.float32"
            or verified != {
                "path": record["path"], "sha256": record["sha256"],
                "bytes": record["bytes"], "regular_file": True,
                "hash_match": True, "size_match": True,
            }
        ):
            raise ComparisonPublishError("teacher reference record changed")
        vocab_sizes.add(record["shape"][2])
        local = run_root / "diagnostic" / "teacher-references" / f"{ordinal:03d}.pt"
        if local.exists() or local.is_symlink():
            if (
                not local.is_file() or local.is_symlink()
                or local.stat().st_size != record["bytes"]
                or sha256(local) != record["sha256"]
            ):
                raise ComparisonPublishError("retrieved teacher reference differs from index")
        else:
            physical = False
    if len(vocab_sizes) != 1:
        raise ComparisonPublishError("teacher reference vocabulary geometry changed")
    return physical


def _diagnostic_evidence(
    run_root: Path,
    result: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    summary = read_json(run_root / "diagnostic" / "diagnostic-summary.json")
    rows = read_jsonl(run_root / "diagnostic" / "diagnostic.jsonl")
    if summary != result.get("diagnostic"):
        raise ComparisonPublishError("diagnostic summary differs from execution result")
    evidence = summary.get("endpoint_evidence")
    if (
        summary.get("schema") != "learned-source-layer-routing-diagnostic/v1"
        or summary.get("rows") != 384
        or summary.get("directions") != 128
        or summary.get("checkpoint_roles") != list(ROLES)
        or summary.get("rows_by_role") != {role: 128 for role in ROLES}
        or summary.get("teacher_references") != 128
        or summary.get("teacher_forwards") != 128
        or summary.get("mapped_forwards") != 1_152
        or summary.get("mapped_forwards_per_direction_role") != 3
        or summary.get("internal_validation_read_after_endpoints_fixed") is not True
        or summary.get("quality_certified") is not False
        or summary.get("promotion_allowed") is not False
        or len(rows) != 384
        or not isinstance(evidence, Mapping)
        or set(evidence) != set(ROLES)
    ):
        raise ComparisonPublishError("diagnostic denominator or lifecycle changed")
    by_role = {role: [row for row in rows if row.get("checkpoint_role") == role] for role in ROLES}
    if any(len(value) != 128 for value in by_role.values()):
        raise ComparisonPublishError("diagnostic role denominator changed")
    if sum(row.get("physical_source_zero_before_adapter") is True for row in rows) != 384:
        raise ComparisonPublishError("physical source-zero denominator changed")
    training = result["training"]
    for role in ROLES:
        record = evidence[role]
        expected_step = 116 if role == "parent" else 128
        expected_arm = "broad" if role == "parent" else role
        expected_sha = (
            protocol["inputs"]["parent_checkpoint"]["sha256"]
            if role == "parent" else training[role]["checkpoint"]["sha256"]
        )
        expected_manifest = (
            record.get("parameter_manifest")
            if role == "parent" else training[role]["adapter_after"]
        )
        if (
            not isinstance(record, Mapping)
            or set(record) != {"fixed", "role", "step", "arm", "sha256", "parameter_manifest"}
            or record.get("fixed") is not True
            or record.get("role") != role
            or record.get("step") != expected_step
            or record.get("arm") != expected_arm
            or record.get("sha256") != expected_sha
            or not isinstance(record.get("parameter_manifest"), Mapping)
            or record.get("parameter_manifest") != expected_manifest
        ):
            raise ComparisonPublishError(f"{role} endpoint diagnostic evidence changed")
    return by_role


def _result_invariants(result: Mapping[str, Any]) -> None:
    audit = result.get("forward_audit")
    expected = {
        "forward_calls": 2_832, "teacher_training_calls": 640,
        "mapped_training_calls": 1_024, "mapped_evaluation_calls": 1_168,
        "native_evaluation_calls": 0, "cached_gradient_calls": 1_024,
        "cached_evaluation_calls": 1_168, "uncached_calls": 640,
        "mapped_hook_rows": 2_192, "sourcezero_rows": 384,
        "cache_connected_tensors": 65_536, "cache_total_tensors": 65_536,
    }
    if (
        result.get("schema") != "learned-source-layer-routing-recipient-study/v1"
        or result.get("prepared_sha256") != PREPARED_SHA256
        or result.get("recipient_unchanged") is not True
        or result.get("source_tensors_verified_immutable_per_forward") is not True
        or not isinstance(result.get("recipient_parameter_manifest"), Mapping)
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or not isinstance(audit, Mapping)
        or any(audit.get(key) != value for key, value in expected.items())
    ):
        raise ComparisonPublishError("execution result forward or preservation evidence changed")


def publish_comparison(
    run_root: Path,
    protocol_path: Path,
    contract_path: Path,
    prepared_path: Path,
    exit_path: Path,
    release_path: Path,
    teacher_receipt_path: Path,
    output_path: Path,
    *,
    comparator_path: Path = DEFAULT_COMPARATOR,
) -> dict[str, Any]:
    """Validate one retrieved run and exclusively publish its frozen comparison."""

    if output_path.exists() or output_path.is_symlink():
        raise ComparisonPublishError("comparison output already exists")
    protocol, contract, prepared, comparator_binding = _protocol_inputs(
        protocol_path, contract_path, prepared_path, comparator_path
    )
    _runtime_plan(run_root, protocol, protocol_path)
    result, _execution, release = _lifecycle(
        run_root, protocol_path, exit_path, release_path
    )
    _result_invariants(result)
    _capture_verification(result, prepared)
    _journal(run_root, prepared)
    teacher_references_retrieved = _teacher_references(
        run_root, prepared, teacher_receipt_path
    )
    training_rows, route_audits, endpoints_retrieved = _stage_evidence(
        run_root, result, protocol
    )
    diagnostics = _diagnostic_evidence(run_root, result, protocol)
    comparator = load_comparator(comparator_path)
    comparison = comparator.compare_routing(
        contract,
        diagnostics["parent"], diagnostics["fixed"], diagnostics["routed"],
        training_rows["fixed"], training_rows["routed"],
        route_audits["fixed"], route_audits["routed"], prepared,
    )
    if comparison.get("classification") not in contract.get("classifications", []):
        raise ComparisonPublishError("comparator returned an unknown classification")
    files = {
        "protocol": protocol_path, "contract": contract_path, "prepared": prepared_path,
        "comparator": comparator_path, "run": run_root / "RUN.json",
        "runtime_plan": run_root / "runtime-plan.json", "result": run_root / "result.json",
        "execution_result": run_root / "execution-result.json", "done": run_root / "DONE.json",
        "exit": exit_path, "release": release_path,
        "teacher_reference_verification": teacher_receipt_path,
        "fixed_stage": run_root / "fixed" / "stage-result.json",
        "fixed_training": run_root / "fixed" / "training.jsonl",
        "routed_stage": run_root / "routed" / "stage-result.json",
        "routed_training": run_root / "routed" / "training.jsonl",
        "diagnostic_summary": run_root / "diagnostic" / "diagnostic-summary.json",
        "diagnostic_rows": run_root / "diagnostic" / "diagnostic.jsonl",
        "teacher_index": run_root / "diagnostic" / "teacher-index.json",
        "mapped_forward_journal": run_root / "mapped-forward-journal.jsonl",
    }
    report = {
        "schema": "learned-source-layer-routing-mechanism-comparison/v1",
        "classification": comparison["classification"],
        "comparison": comparison,
        "bindings": {name: binding(path) for name, path in files.items()},
        "frozen_comparator": comparator_binding,
        "execution_validation": {
            "training_rows": 256, "training_rows_by_arm": {arm: 128 for arm in ARMS},
            "diagnostic_rows": 384, "diagnostic_rows_by_role": {role: 128 for role in ROLES},
            "physical_source_zero_rows": 384, "recipient_forwards": 2_832,
            "endpoint_manifests_unchanged_during_diagnostics": True,
            "endpoint_bindings_crosslinked": True,
            "physical_endpoint_files_retrieved": endpoints_retrieved,
            "physical_teacher_reference_files_retrieved": teacher_references_retrieved,
            "strict_zero_cleanup": True, "remote_owned_processes_absent": True,
            "release_host_scope": release["host_scope"],
        },
        "internal_validation_retired": True,
        "execution_independent_acceptance_pending": True,
        "quality_certified": False,
        "promotion_allowed": False,
        "dev_evaluation_allowed": False,
        "heldout_evaluation_allowed": False,
        "limitations": [
            "Remote process absence is consumed from bound host-scoped release evidence; remote PID values are not probed on the publisher host.",
            "Endpoint checkpoint bytes remain remote unless present in the retrieved run root; their logical bindings and remote-verified hashes remain crosslinked either way.",
            "Teacher tensor bytes remain remote unless present in the retrieved run root; every index record is crosslinked to host-scoped regular-file, size, and SHA-256 verification evidence.",
            "This publication is not independent execution acceptance and does not authorize quality, promotion, DEV, or heldout evaluation.",
        ],
    }
    descriptor = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--exit", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--teacher-reference-verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparator", type=Path, default=DEFAULT_COMPARATOR)
    args = parser.parse_args()
    report = publish_comparison(
        args.run_root, args.protocol, args.contract, args.prepared,
        args.exit, args.release, args.teacher_reference_verification,
        args.output, comparator_path=args.comparator,
    )
    print(json.dumps({
        "classification": report["classification"],
        "quality_certified": False,
        "execution_independent_acceptance_pending": True,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
