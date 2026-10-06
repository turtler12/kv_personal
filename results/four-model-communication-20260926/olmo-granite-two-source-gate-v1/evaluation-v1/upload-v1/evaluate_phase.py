"""Frozen evaluation-only phase for the OLMo2-to-Granite two-source scalar gate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "olmo-granite-two-source-gate-evaluation-config/v1"
RESULT_SCHEMA = "olmo-granite-two-source-gate-evaluation-result/v1"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
SOURCE_IDENTITY = (
    "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
)
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
LABELS = ("contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl")
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
    "exact_zero_gate",
)
HELPERS = set(HELPER_IMPORT_ORDER)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "fresh_dev_cases",
    "fresh_dev_acceptance",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    "contemporaneous_primary_pure_kl_checkpoint",
    "contemporaneous_primary_pure_kl_metadata",
    "two_source_scalar_gate_pure_kl_checkpoint",
    "two_source_scalar_gate_pure_kl_metadata",
    "seeded_untrained_checkpoint",
    "seeded_untrained_metadata",
    "seeded_untrained_control_proof",
    "accepted_target_model_manifest",
    "checkpoint_stat_identities",
    "secondary_mapping",
    "comparator",
    "manifest",
    "plan",
    "prospective_inputs",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "parity",
    "tensor_budget",
    "flags",
}


class EvaluationPhaseError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise EvaluationPhaseError(f"nonregular input: {path}")
        chunks = []
        while True:
            block = os.read(descriptor, 8 << 20)
            if not block:
                break
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise EvaluationPhaseError(f"input changed during read: {path}")
        return raw
    finally:
        os.close(descriptor)


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
        or sha256(p) != value["sha256"]
    ):
        raise EvaluationPhaseError(f"bound input changed: {p}")
    return p


def checked_snapshot(value: Any) -> tuple[Path, bytes]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute():
        raise EvaluationPhaseError(f"bound input path changed: {path}")
    raw = read_regular(path)
    if len(raw) != value["bytes"] or hashlib.sha256(raw).hexdigest() != value["sha256"]:
        raise EvaluationPhaseError(f"bound input changed: {path}")
    return path, raw


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
    ):
        raise EvaluationPhaseError(f"bound file identity changed: {p}")
    return p


def stat_identity(p: Path) -> dict[str, Any]:
    s = p.stat()
    return {
        "path": str(p),
        "bytes": s.st_size,
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
    }


def load_torch_same_fd(
    path: Path, expected_stat: Mapping[str, Any], torch: Any
) -> Mapping[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = None
    try:
        before = os.fstat(descriptor)
        observed = {
            "path": str(path),
            "bytes": before.st_size,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
        }
        if observed != expected_stat:
            raise EvaluationPhaseError("historical tensor stat identity changed")
        stream = os.fdopen(descriptor, "rb", closefd=False)
        value = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(item: os.stat_result) -> tuple[int, int, int, int]:
            return (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise EvaluationPhaseError("historical tensor changed during load")
        if not isinstance(value, Mapping):
            raise EvaluationPhaseError("historical tensor payload changed")
        return value
    finally:
        if stream is not None:
            stream.close()
        os.close(descriptor)


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as f:
        f.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def load_module(name: str, path: Path, raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise EvaluationPhaseError(f"cannot prepare helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    snapshots = {
        name: checked_snapshot(config["helpers"][name]) for name in HELPER_IMPORT_ORDER
    }
    paths = {name: value[0] for name, value in snapshots.items()}
    for parent in reversed(list(dict.fromkeys(str(p.parent) for p in paths.values()))):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(name, paths[name], snapshots[name][1])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise EvaluationPhaseError(
                f"helper import resolved outside binding: {name}"
            )
    return modules


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, value in FLAGS.items():
        if record.get(key) is not value:
            raise EvaluationPhaseError(f"{label} {key} changed")


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def read_bound(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    _, raw = checked_snapshot(config[name])
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise EvaluationPhaseError(f"{name} metadata is not an object")
    return value


def validate_acceptance(
    config: Mapping[str, Any], prefix: str, schema_prefix: str, verdict: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    accepted = read_bound(config, prefix + "_acceptance")
    result = read_bound(config, prefix + "_result")
    physical = read_bound(config, prefix + "_physical_closure")
    if (
        accepted.get("schema") != schema_prefix + "-independent-acceptance/v1"
        or accepted.get("verdict") != verdict
        or accepted.get("approved") is not True
        or accepted.get("config_sha256") != result.get("config_sha256")
        or not same_content(accepted.get("result"), config[prefix + "_result"])
        or not same_content(
            accepted.get("physical_closure"), config[prefix + "_physical_closure"]
        )
        or physical.get("schema") != schema_prefix + "-physical-closure/v1"
        or physical.get("config", {}).get("sha256") != result.get("config_sha256")
        or not same_content(physical.get("result"), config[prefix + "_result"])
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("contains_tensors") is not False
    ):
        raise EvaluationPhaseError(f"{prefix} lacks accepted physical closure")
    for value in (accepted, result, physical):
        _false(value, prefix)
    return result, physical


def validate_checkpoint_metadata(
    config: Mapping[str, Any],
    key: str,
    metadata_key: str,
    schema: str,
    label: str,
    objective: str | None,
) -> dict[str, Any]:
    metadata = read_bound(config, metadata_key)
    keys = {
        "schema",
        "label",
        "step",
        "dimensions",
        "mapping",
        "seed",
        "checkpoint",
        "adapter_manifest",
        *FLAGS,
    }
    if objective is None:
        keys.add("mapping_values")
    else:
        keys.add("objective")
    if (
        set(metadata) != keys
        or metadata.get("schema") != schema
        or metadata.get("label") != label
        or metadata.get("step") != (0 if objective is None else 2048)
        or metadata.get("checkpoint") != config[key]
        or metadata.get("dimensions") != DIMENSIONS
        or metadata.get("mapping") != "primary_monotone"
        or metadata.get("seed") != SEED
        or (objective is not None and metadata.get("objective") != objective)
        or (
            objective is None
            and (
                not isinstance(metadata.get("mapping_values"), list)
                or len(metadata["mapping_values"]) != 40
                or any(
                    type(value) is not int or not 0 <= value < 32
                    for value in metadata["mapping_values"]
                )
            )
        )
    ):
        raise EvaluationPhaseError(f"{metadata_key} lineage changed")
    _false(metadata, metadata_key)
    return metadata


def validate_paired_endpoint_metadata(
    config: Mapping[str, Any], arm: str
) -> dict[str, Any]:
    if arm not in LABELS:
        raise EvaluationPhaseError("paired endpoint arm changed")
    key = f"{arm}_checkpoint"
    value = read_bound(config, f"{arm}_metadata")
    expected_keys = {
        "schema",
        "label",
        "arm",
        "step",
        "dimensions",
        "mapping",
        "seed",
        "objective",
        "checkpoint",
        "adapter_manifest",
        *FLAGS,
    }
    if (
        set(value) != expected_keys
        or value.get("schema")
        != "olmo-granite-two-source-gate-paired-training-checkpoint/v1"
        or value.get("label") != f"{arm}_endpoint_02048"
        or value.get("arm") != arm
        or value.get("step") != 2048
        or value.get("dimensions") != DIMENSIONS
        or value.get("mapping") != "primary_monotone"
        or value.get("seed") != SEED
        or value.get("objective") != "pure_kl"
        or value.get("checkpoint") != config[key]
    ):
        raise EvaluationPhaseError(f"{arm} endpoint metadata changed")
    _false(value, f"{arm} endpoint")
    return value


def validate_recovery_contract(
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    training_acceptance = read_bound(config, "training_acceptance")
    training = read_bound(config, "training_result")
    training_physical = read_bound(config, "training_physical_closure")
    arms = list(LABELS)
    recovery_acceptance_keys = {
        "schema",
        "verdict",
        "approved",
        "config_sha256",
        "result",
        "physical_closure",
        "recovery_scope",
        "original_phase_accepted",
        "post_treatment_model_manifest_available",
        *FLAGS,
    }
    recovery_result_keys = {
        "schema",
        "config_sha256",
        "original_phase_returncode",
        "original_phase_accepted",
        "endpoint_integrity_verified",
        "training_updates_verified",
        "post_treatment_model_manifest_available",
        "recovery_scope",
        "arm_order",
        "updates_per_arm",
        "total_updates",
        "endpoints",
        "original_failure",
        "metadata_validation",
        "inspection",
        "source_files_statted",
        "historical_tensor_hashes",
        "new_endpoint_collector_hashes",
        "strict_zero_cleanups",
        *FLAGS,
    }
    recovery_physical_keys = {
        "schema",
        "result",
        "inspection",
        "request",
        "source_stats_sha256",
        "historical_checkpoint_stats",
        "endpoints",
        "endpoint_stats",
        "source_files_statted",
        "historical_tensor_hashes",
        "new_endpoint_collector_hashes",
        "strict_zero_cleanups",
        "task_pids_absent",
        "original_lock_released",
        "protected_pid_present",
        "inspection_process_reaped",
        *FLAGS,
    }
    original_config_sha = (
        "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb"
    )
    recovery_scope = "endpoints_for_predeclared_evaluation"
    if (
        set(training_acceptance) != recovery_acceptance_keys
        or training_acceptance.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-acceptance/v1"
        or training_acceptance.get("verdict")
        != "ACCEPT_SAVED_PAIRED_ENDPOINTS_FOR_PREDECLARED_EVALUATION"
        or training_acceptance.get("approved") is not True
        or training_acceptance.get("config_sha256") != original_config_sha
        or training_acceptance.get("recovery_scope") != recovery_scope
        or training_acceptance.get("original_phase_accepted") is not False
        or training_acceptance.get("post_treatment_model_manifest_available")
        is not False
        or not same_content(
            training_acceptance.get("result"), config["training_result"]
        )
        or not same_content(
            training_acceptance.get("physical_closure"),
            config["training_physical_closure"],
        )
        or set(training) != recovery_result_keys
        or training.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-result/v1"
        or training.get("config_sha256") != original_config_sha
        or training.get("original_phase_returncode") != 1
        or training.get("original_phase_accepted") is not False
        or training.get("endpoint_integrity_verified") is not True
        or training.get("training_updates_verified") is not True
        or training.get("post_treatment_model_manifest_available") is not False
        or training.get("recovery_scope") != recovery_scope
        or training.get("arm_order") != arms
        or training.get("updates_per_arm") != 2048
        or training.get("total_updates") != 4096
        or training.get("source_files_statted") != 2048
        or training.get("historical_tensor_hashes") != 0
        or training.get("new_endpoint_collector_hashes") != 2
        or training.get("strict_zero_cleanups") != 2
        or set(training_physical) != recovery_physical_keys
        or training_physical.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-physical/v1"
        or not same_content(training_physical.get("result"), config["training_result"])
        or training_physical.get("source_files_statted") != 2048
        or training_physical.get("historical_tensor_hashes") != 0
        or training_physical.get("new_endpoint_collector_hashes") != 2
        or training_physical.get("strict_zero_cleanups") != 2
        or training_physical.get("task_pids_absent") != [529411, 529412]
        or training_physical.get("original_lock_released") is not True
        or training_physical.get("protected_pid_present") != 68068
        or training_physical.get("inspection_process_reaped") is not True
    ):
        raise EvaluationPhaseError("accepted endpoint recovery changed")

    return training_acceptance, training, training_physical


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    data = read_bound(config, "fresh_dev_cases")
    fresh = read_bound(config, "fresh_dev_acceptance")
    approval = read_bound(config, "plan_approval")
    prospective = read_bound(config, "prospective_inputs")
    rows = data.get("cases")
    ids = data.get("case_ids")
    if (
        data.get("schema") != "olmo-granite-two-source-gate-fresh-dev-preparation/v1"
        or not isinstance(rows, list)
        or not isinstance(ids, list)
        or len(rows) != 64
        or [row.get("id") for row in rows] != ids
        or len(set(ids)) != 64
        or len({row.get("article_sha256") for row in rows}) != 64
        or any(row.get("study_split") != "candidate_validation" for row in rows)
        or data.get("case_ids_sha256") != canonical(ids)
        or any(
            sum(
                row.get("prefix_bucket") == bucket
                and row.get("granite_prefix_quantile_stratum") == quartile
                for row in rows
            )
            != 8
            for bucket in ("approximately-256", "approximately-512")
            for quartile in ("q1", "q2", "q3", "q4")
        )
        or fresh.get("schema")
        != "olmo-granite-two-source-gate-fresh-dev-independent-acceptance/v1"
        or fresh.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or fresh.get("approved") is not True
        or fresh.get("final_dev_frozen") is not True
        or fresh.get("cases") != 64
        or fresh.get("ordered_case_ids_sha256") != data.get("case_ids_sha256")
        or not same_content(fresh.get("candidate"), config["fresh_dev_cases"])
        or approval.get("schema") != "olmo-granite-two-source-gate-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
        or approval.get("approved") is not True
        or not same_content(approval.get("plan"), config["plan"])
        or not same_content(
            approval.get("prospective_inputs"), config["prospective_inputs"]
        )
        or prospective.get("schema")
        != "olmo-granite-two-source-gate-prospective-inputs/v1"
        or prospective.get("flags") != FLAGS
    ):
        raise EvaluationPhaseError("fixed fresh DEV or plan acceptance changed")

    manifest = read_bound(config, "source_manifest")
    source_rows = manifest.get("records")
    if (
        manifest.get("schema")
        != "olmo-granite-two-source-gate-source-combined-manifest/v1"
        or not isinstance(source_rows, list)
        or len(source_rows) != 64
        or [row.get("case_id") for row in source_rows] != ids
        or manifest.get("training_cases") != 0
        or manifest.get("dev_cases") != 64
        or manifest.get("new_cases") != 64
        or manifest.get("reused_cases") != 0
        or any(row.get("study_split") != "candidate_validation" for row in source_rows)
    ):
        raise EvaluationPhaseError("fresh DEV source manifest changed")
    source_by_id = {row["case_id"]: row for row in source_rows}
    for row in source_rows:
        if stat_identity(stat_check(row["file"])) != row.get("stat_identity"):
            raise EvaluationPhaseError("fresh DEV source stat identity changed")

    capture_acceptance = read_bound(config, "capture_acceptance")
    capture = read_bound(config, "capture_result")
    capture_physical = read_bound(config, "capture_physical_closure")
    acceptance_keys = {
        "schema",
        "verdict",
        "approved",
        "config_sha256",
        "result",
        "physical_closure",
        *FLAGS,
    }
    if (
        set(capture_acceptance) != acceptance_keys
        or capture_acceptance.get("schema")
        != "olmo-granite-two-source-gate-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict")
        != "ACCEPT_VALID_TWO_SOURCE_GATE_SOURCE_CAPTURE"
        or capture_acceptance.get("approved") is not True
        or capture.get("schema")
        != "olmo-granite-two-source-gate-source-capture-result/v1"
        or capture_physical.get("schema")
        != "olmo-granite-two-source-gate-source-capture-physical-closure/v1"
        or capture_physical.get("verdict")
        != "PASS_TWO_SOURCE_GATE_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_acceptance.get("config_sha256") != capture.get("config_sha256")
        or not same_content(capture_acceptance.get("result"), config["capture_result"])
        or not same_content(
            capture_acceptance.get("physical_closure"),
            config["capture_physical_closure"],
        )
        or capture.get("total_cases") != 64
        or capture.get("new_cases") != 64
        or capture.get("reused_cases") != 0
        or capture.get("source_only") is not True
        or capture.get("recipient_forward_performed") is not False
        or capture.get("dev_continuation_or_target_forward_performed") is not False
        or not same_content(capture.get("fresh_dev_cases"), config["fresh_dev_cases"])
        or not same_content(capture.get("combined_manifest"), config["source_manifest"])
        or capture_physical.get("new_tensor_bindings")
        != [row["file"] for row in source_rows]
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("historical_files_rehashed") != 0
        or capture_physical.get("strict_zero_cleanup") is not True
        or capture_physical.get("contains_tensors") is not False
    ):
        raise EvaluationPhaseError("accepted fresh DEV source capture changed")

    training_acceptance, training, training_physical = validate_recovery_contract(
        config
    )
    arms = list(LABELS)

    metadata: dict[str, dict[str, Any]] = {}
    for arm in LABELS:
        metadata[arm] = validate_paired_endpoint_metadata(config, arm)
    seeded = validate_checkpoint_metadata(
        config,
        "seeded_untrained_checkpoint",
        "seeded_untrained_metadata",
        "olmo-granite-selected-layer-initialization-checkpoint/v1",
        "seeded-untrained",
        None,
    )
    metadata["seeded_untrained"] = seeded
    recovered = training.get("endpoints")
    endpoints = training_physical.get("endpoints")
    endpoint_stats = training_physical.get("endpoint_stats")
    if (
        not isinstance(recovered, Mapping)
        or set(recovered) != set(arms)
        or not isinstance(endpoints, Mapping)
        or set(endpoints) != set(arms)
        or not isinstance(endpoint_stats, Mapping)
        or set(endpoint_stats) != set(arms)
        or any(
            not isinstance(recovered[arm], Mapping)
            or set(recovered[arm]) != {"checkpoint", "metadata", "stat_identity"}
            or recovered[arm]["checkpoint"] != config[f"{arm}_checkpoint"]
            or recovered[arm]["metadata"] != config[f"{arm}_metadata"]
            or recovered[arm]["stat_identity"] != endpoint_stats[arm]
            or endpoints[arm] != config[f"{arm}_checkpoint"]
            for arm in arms
        )
    ):
        raise EvaluationPhaseError("paired endpoint crosslink changed")

    secondary = config.get("secondary_mapping")
    primary = seeded.get("mapping_values")
    if (
        not isinstance(secondary, list)
        or len(secondary) != 40
        or any(type(value) is not int or not 0 <= value < 32 for value in secondary)
        or not isinstance(primary, list)
        or any(secondary[index] in {0, primary[index]} for index in range(40))
    ):
        raise EvaluationPhaseError("secondary mapping changed")
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    indexed = {row["id"]: row for row in rows}
    if (
        not isinstance(donors, dict)
        or set(donors) != set(ids)
        or not isinstance(evidence, list)
        or len(evidence) != 64
    ):
        raise EvaluationPhaseError("wrong-source plan changed")
    for case_id, row in zip(ids, evidence, strict=True):
        donor = donors[case_id]
        if (
            row.get("case_id") != case_id
            or row.get("donor_case_id") != donor
            or donor == case_id
            or indexed[donor]["prefix_bucket"] != indexed[case_id]["prefix_bucket"]
            or indexed[donor]["article_sha256"] == indexed[case_id]["article_sha256"]
        ):
            raise EvaluationPhaseError("wrong-source evidence changed")

    proof = read_bound(config, "seeded_untrained_control_proof")
    if (
        proof.get("schema") != "olmo-granite-selected-layer-seeded-control-proof/v1"
        or proof.get("mapping") != "primary_monotone"
        or proof.get("seed") != SEED
        or proof.get("dimensions") != DIMENSIONS
        or proof.get("pre_initialization_state_equal") is not True
        or proof.get("storage_aliased") is not False
        or proof.get("original_normalization_preserved") is not True
    ):
        raise EvaluationPhaseError("mapping-matched seeded control proof changed")
    _false(proof, "seeded control proof")

    keys = (*LABELS, "seeded_untrained")
    anchor = read_bound(config, "checkpoint_stat_identities")
    anchored = anchor.get("files")
    config_keys = [f"{name}_checkpoint" for name in keys]
    if (
        set(anchor)
        != {
            "schema",
            "training_physical_closure_sha256",
            "historical_files_hashed",
            "files",
            *FLAGS,
        }
        or anchor.get("schema")
        != "olmo-granite-two-source-gate-evaluation-checkpoint-stat-anchors/v1"
        or anchor.get("training_physical_closure_sha256")
        != config["training_physical_closure"]["sha256"]
        or anchor.get("historical_files_hashed") != 0
        or not isinstance(anchored, list)
        or len(anchored) != 3
        or [row.get("path") for row in anchored]
        != [config[key]["path"] for key in config_keys]
    ):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    checkpoint_stats = dict(zip(config_keys, anchored, strict=True))
    for key in config_keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("current checkpoint stat identity changed")

    model_manifest = read_bound(config, "accepted_target_model_manifest")
    if (
        config["accepted_target_model_manifest"].get("sha256")
        != "0129e6f9d75761bc2b893310238ce43d06aa8e346608b517a15ade6b7a6ebcb3"
    ):
        raise EvaluationPhaseError("accepted Granite model manifest changed")
    for label, record in (
        ("fresh DEV data", data),
        ("fresh DEV acceptance", fresh),
        ("capture acceptance", capture_acceptance),
        ("capture result", capture),
        ("capture physical", capture_physical),
        ("training acceptance", training_acceptance),
        ("training result", training),
        ("training physical", training_physical),
        ("plan approval", approval),
        ("prospective inputs", prospective),
        ("source manifest", manifest),
    ):
        _false(record, label)
    return {
        "data": data,
        "dev": rows,
        "source_by_id": source_by_id,
        "donor": donors,
        "metadata": metadata,
        "accepted_model_manifest": model_manifest,
        "checkpoint_stats": checkpoint_stats,
        "secondary_mapping": secondary,
    }


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str, raw: bytes | None = None
) -> dict[str, Any]:
    if raw is None:
        raw = read_regular(path)
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or hashlib.sha256(raw).hexdigest() != claimed
    ):
        raise EvaluationPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
    ):
        raise EvaluationPhaseError("fixed evaluation contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
    }:
        raise EvaluationPhaseError("helper/code inventory changed")
    if (
        config["helpers"]["exact_zero_gate"].get("sha256")
        != "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65"
        or config["comparator"].get("sha256")
        != "08219ee6d2c24a4875b34b0b3ec03bdd92339af0d2c500b469e221b63d6fc731"
        or config["plan"].get("sha256")
        != "658ac801300392103fcc6450eb878397c0bf692919ff73f557957867e8613368"
        or config["prospective_inputs"].get("sha256")
        != "04903ac0fecb4d0c79d4310a8768465e662bdf6784c52e596f2e2c1b1162b8c1"
    ):
        raise EvaluationPhaseError("reviewed evaluation code or plan changed")
    for record in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["fresh_dev_cases"],
        config["fresh_dev_acceptance"],
        config["capture_acceptance"],
        config["capture_result"],
        config["capture_physical_closure"],
        config["source_manifest"],
        config["training_acceptance"],
        config["training_result"],
        config["training_physical_closure"],
        config["contemporaneous_primary_pure_kl_metadata"],
        config["two_source_scalar_gate_pure_kl_metadata"],
        config["seeded_untrained_metadata"],
        config["seeded_untrained_control_proof"],
        config["accepted_target_model_manifest"],
        config["checkpoint_stat_identities"],
        config["comparator"],
        config["manifest"],
        config["plan"],
        config["prospective_inputs"],
        config["plan_approval"],
    ]:
        check(record)
    for name in (
        "contemporaneous_primary_pure_kl_checkpoint",
        "two_source_scalar_gate_pure_kl_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/evaluation-v1/attempt-v1"
    ):
        raise EvaluationPhaseError("evaluation output root changed")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 30718008,
    }:
        raise EvaluationPhaseError("lock contract changed")
    if config.get("models") != {
        "source": {
            "identity": SOURCE_IDENTITY,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "identity": TARGET_IDENTITY,
            "artifact_manifest_sha256": TARGET_ARTIFACT,
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }:
        raise EvaluationPhaseError("model contract changed")
    if config.get("parity") != {
        "kl_maximum": 1e-5,
        "nll_delta_maximum": 1e-4,
        "argmax_matches": 64,
    }:
        raise EvaluationPhaseError("parity contract changed")
    if config.get("tensor_budget") != {
        "native_reference_bytes_maximum": 1 << 30,
        "metadata_bytes_maximum": 256 << 20,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("tensor budget changed")
    return validate_prerequisites(config)


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    p = stat_check(record["file"])
    before = stat_identity(p)
    if before != record.get("stat_identity"):
        raise EvaluationPhaseError("source stat identity changed")
    payload = load_torch_same_fd(p, before, torch)
    expected = "olmo-granite-two-source-gate-source-capture/v1"
    source = payload.get("source")
    if source is None:
        raise EvaluationPhaseError("source payload changed")
    if (
        payload.get("schema") != expected
        or payload.get("case_id") != record.get("case_id")
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise EvaluationPhaseError("source payload changed")
    return payload


def same_manifest_after_cpu_to_cuda(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> bool:
    manifest_keys = {"tensor_count", "finite", "tensors", "manifest_sha256"}
    tensor_keys = {
        "name",
        "shape",
        "count",
        "dtype",
        "device",
        "native_sha256",
        "finite",
    }
    if set(expected) != manifest_keys or set(observed) != manifest_keys:
        return False
    expected_count = expected.get("tensor_count")
    observed_count = observed.get("tensor_count")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or isinstance(observed_count, bool)
        or not isinstance(observed_count, int)
    ):
        return False
    expected_core = {key: expected[key] for key in manifest_keys - {"manifest_sha256"}}
    observed_core = {key: observed[key] for key in manifest_keys - {"manifest_sha256"}}
    if (
        expected.get("manifest_sha256") != canonical(expected_core)
        or observed.get("manifest_sha256") != canonical(observed_core)
        or expected_count != observed_count
        or expected.get("finite") is not True
        or observed.get("finite") is not True
        or not isinstance(expected.get("tensors"), list)
        or not isinstance(observed.get("tensors"), list)
        or len(expected["tensors"]) != expected_count
        or len(observed["tensors"]) != observed_count
    ):
        return False
    for expected_row, observed_row in zip(
        expected["tensors"], observed["tensors"], strict=True
    ):
        if (
            not isinstance(expected_row, Mapping)
            or not isinstance(observed_row, Mapping)
            or set(expected_row) != tensor_keys
            or set(observed_row) != tensor_keys
            or expected_row.get("device") != "cpu"
            or observed_row.get("device") != "cuda"
            or {key: expected_row[key] for key in tensor_keys - {"device"}}
            != {key: observed_row[key] for key in tensor_keys - {"device"}}
        ):
            return False
    return True


def load_adapter(
    config: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
    expected_stat: Mapping[str, Any],
) -> Any:
    key, metadata_key = {
        "contemporaneous_primary_pure_kl": (
            "contemporaneous_primary_pure_kl_checkpoint",
            "contemporaneous_primary_pure_kl_metadata",
        ),
        "two_source_scalar_gate_pure_kl": (
            "two_source_scalar_gate_pure_kl_checkpoint",
            "two_source_scalar_gate_pure_kl_metadata",
        ),
        "seeded_untrained": (
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
        ),
    }[label]
    base_class = mods["selected_layer_training"].mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter, "primary_monotone", torch
    )
    adapter_class = (
        gated_adapter_class(base_class, torch, mods["exact_zero_gate"])
        if label == "two_source_scalar_gate_pure_kl"
        else base_class
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    if label == "two_source_scalar_gate_pure_kl":
        adapter.install_gate(config["secondary_mapping"])
    checkpoint_path = stat_check(config[key])
    before_stat = stat_identity(checkpoint_path)
    if before_stat != expected_stat:
        raise EvaluationPhaseError(f"{label} checkpoint stat identity changed")
    payload = load_torch_same_fd(checkpoint_path, before_stat, torch)
    expected_schema, expected_label, expected_step, expected_objective = {
        "contemporaneous_primary_pure_kl": (
            "olmo-granite-two-source-gate-paired-training-checkpoint/v1",
            "contemporaneous_primary_pure_kl_endpoint_02048",
            2048,
            "pure_kl",
        ),
        "two_source_scalar_gate_pure_kl": (
            "olmo-granite-two-source-gate-paired-training-checkpoint/v1",
            "two_source_scalar_gate_pure_kl_endpoint_02048",
            2048,
            "pure_kl",
        ),
        "seeded_untrained": (
            "olmo-granite-selected-layer-initialization-checkpoint/v1",
            "seeded-untrained",
            0,
            None,
        ),
    }[label]
    if (
        payload.get("schema") != expected_schema
        or payload.get("label") != expected_label
        or payload.get("step") != expected_step
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "primary_monotone"
        or payload.get("seed") != SEED
        or (label in LABELS and payload.get("arm") != label)
        or (
            expected_objective is not None
            and payload.get("objective") != expected_objective
        )
        or (expected_objective is None and "objective" in payload)
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    metadata = read_bound(config, metadata_key)
    observed_manifest = mods["fit_probe"]._manifest(torch, roster, adapter)
    manifest_matches = (
        same_manifest_after_cpu_to_cuda(metadata["adapter_manifest"], observed_manifest)
        if label == "seeded_untrained"
        else observed_manifest == metadata["adapter_manifest"]
    )
    if not manifest_matches:
        raise EvaluationPhaseError(f"{label} adapter manifest changed")
    return adapter


def gated_adapter_class(base: Any, torch: Any, exact_zero_gate: Any) -> Any:
    class TwoSourceScalarGateAdapter(base):
        def install_gate(self, secondary: list[int]) -> None:
            if hasattr(self, "alpha") or len(secondary) != 40:
                raise EvaluationPhaseError("gate installation changed")
            self.register_buffer(
                "secondary_selected",
                torch.tensor(
                    secondary, dtype=self.selected.dtype, device=self.selected.device
                ),
            )
            self.register_parameter(
                "alpha",
                torch.nn.Parameter(
                    torch.zeros(40, dtype=torch.float32, device=self.selected.device)
                ),
            )

        def features(self, source: Any) -> Any:
            if (
                source.requires_grad
                or source.dtype != torch.float32
                or source.ndim != 3
                or source.shape[0] != self.dimensions["source_layers"]
                or source.shape[-1] != self.dimensions["source_width"]
                or tuple(self.alpha.shape) != (40,)
                or self.alpha.dtype != torch.float32
            ):
                raise EvaluationPhaseError("frozen-source/gate geometry changed")
            gated = exact_zero_gate.exact_zero_blend(
                source,
                self.selected,
                self.secondary_selected,
                self.alpha,
                layer_dim=0,
            )
            anchor = source[:1].expand(len(self.selected), -1, -1)
            return torch.cat((gated, anchor), -1)

    return TwoSourceScalarGateAdapter


def native_references(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
) -> dict[str, Any]:
    refs = {}
    written = 0
    for index, case in enumerate(inputs["dev"]):
        rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
        logits = None
        cpu = None
        try:
            logits = mods["transfer_runtime"].continuation_logits(
                runtime, rendered, purpose="frozen_native_full"
            )
            proof = mods["continuation_scoring"].validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_full",
            )
            cpu = logits.detach().float().cpu()
            if (
                cpu.ndim != 3
                or list(cpu.shape[:2]) != [1, 64]
                or int(cpu.shape[2]) != 49159
                or int(runtime.model.config.vocab_size) != 49159
                or not bool(torch.isfinite(cpu).all())
                or len(rendered["target_ids"]) != 64
            ):
                raise EvaluationPhaseError("native reference logits changed")
            estimated = int(cpu.numel() * cpu.element_size()) + (2 << 20)
            if (
                written + estimated
                > config["tensor_budget"]["native_reference_bytes_maximum"]
                or shutil.disk_usage(out).free
                < estimated + config["tensor_budget"]["disk_reserve_bytes"]
            ):
                raise EvaluationPhaseError("native reference tensor budget changed")
            path = out / f"{index:02d}.pt"
            with path.open("xb") as stream:
                torch.save(
                    {
                        "schema": "olmo-granite-two-source-gate-native-reference/v1",
                        "case_id": case["id"],
                        "article_sha256": case["article_sha256"],
                        "logits": cpu,
                        "target_ids": rendered["target_ids"],
                        "trace": list(runtime.trace),
                        "execution_proof": proof,
                    },
                    stream,
                )
            file = binding(path)
            written += file["bytes"]
            refs[case["id"]] = {
                "file": file,
                "logits": cpu,
                "target_ids_sha256": canonical(rendered["target_ids"]),
                "trace": list(runtime.trace),
                "execution_proof": proof,
                "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
            }
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config,
                    mods["resource_guard"],
                    torch,
                    f"native-reference-{index + 1}",
                ),
            )
        finally:
            logits = cpu = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if written > config["tensor_budget"]["native_reference_bytes_maximum"]:
        raise EvaluationPhaseError("native reference bytes changed")
    manifest = {
        "schema": "olmo-granite-two-source-gate-native-reference-manifest/v1",
        "records": [
            {
                "case_id": case["id"],
                **{x: y for x, y in refs[case["id"]].items() if x != "logits"},
            }
            for case in inputs["dev"]
        ],
        "files": 64,
        "bytes": written,
        **FLAGS,
    }
    manifest_binding = write(out / "references.json", manifest)
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "olmo-granite-two-source-gate-native-references-frozen/v1",
            "manifest": manifest_binding,
            "cases": 64,
            "bytes": written,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest_binding, "freeze": freeze}


def normalized_row(raw: Mapping[str, Any], bucket: str) -> dict[str, Any]:
    native = raw["arms"]["native_cached"]
    parity = native["parity"]
    native_metrics = native["metrics"]
    if (
        parity.get("passed") is not True
        or abs(parity.get("kl", float("inf"))) > 1e-5
        or abs(parity.get("nll_delta", float("inf"))) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise EvaluationPhaseError("native parity changed")
    arms = {
        "native_cached": {
            "kl": native_metrics["kl_native_to_arm"],
            "nll_delta": native_metrics["nll_delta"],
            "evidence": {
                key: value
                for key, value in native.items()
                if key not in {"metrics", "parity"}
            },
        }
    }
    for name in (
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        item = raw["arms"][name]
        metrics = item["metrics"]
        kl = metrics["kl_native_to_arm"]
        nll = metrics["nll_delta"]
        if (
            isinstance(kl, bool)
            or isinstance(nll, bool)
            or not isinstance(kl, (int, float))
            or not isinstance(nll, (int, float))
            or not math.isfinite(kl)
            or not math.isfinite(nll)
            or kl < -1e-5
        ):
            raise EvaluationPhaseError("evaluation metric changed")
        arms[name] = {
            "kl": kl,
            "nll_delta": nll,
            "evidence": {k: v for k, v in item.items() if k != "metrics"},
        }
    return {
        "case_id": raw["case_id"],
        "article_sha256": raw["article_sha256"],
        "bucket": bucket,
        "parity": parity,
        "arms": arms,
        **FLAGS,
    }


def evaluate_candidate(
    label: str,
    adapter: Any,
    untrained: Any,
    runtime: Any,
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    refs: Mapping[str, Any],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> dict[str, Any]:
    rows = []
    path = out / f"{label}-measurements.jsonl"
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = write(out / f"{label}-adapter-before.json", before)
    for index, case in enumerate(inputs["dev"]):
        correct = wrong = None
        try:
            correct = load_source(inputs["source_by_id"][case["id"]], torch)
            wrong_id = inputs["donor"][case["id"]]
            wrong = load_source(inputs["source_by_id"][wrong_id], torch)
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                {"cases": inputs["dev"]},
                {},
                {case["id"]: correct, wrong_id: wrong},
                refs,
                adapter,
                untrained,
                wrong_id,
                config,
                mods,
                torch,
            )
            row = normalized_row(raw, case["prefix_bucket"])
            row["candidate"] = label
            row["granite_prefix_quantile_stratum"] = case[
                "granite_prefix_quantile_stratum"
            ]
            row["native_reference"] = dict(refs[case["id"]]["file"])
            row["candidate_mapping"] = (
                "primary_monotone_plus_scalar_gate"
                if label == "two_source_scalar_gate_pure_kl"
                else "primary_monotone"
            )
            row["seeded_control_mapping"] = "primary_monotone"
            row["seeded_control_checkpoint"] = dict(
                config["seeded_untrained_checkpoint"]
            )
            append(path, row)
            rows.append(row)
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config, mods["resource_guard"], torch, f"case-{label}-{index + 1}"
                ),
            )
        finally:
            correct = wrong = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    after = mods["fit_probe"]._manifest(torch, roster, adapter)
    if after != before:
        raise EvaluationPhaseError(f"{label} adapter changed during evaluation")
    after_binding = write(out / f"{label}-adapter-after.json", after)
    return {
        "label": label,
        "rows": 64,
        "measurements": binding(path),
        "adapter_before": before_binding,
        "adapter_after": after_binding,
        "adapter_frozen": True,
        "evaluation_seconds": time.perf_counter() - started,
        "case_ids": [r["case_id"] for r in rows],
        **FLAGS,
    }


def evaluate_all_candidates(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    native_rows: Mapping[str, Any],
    evaluation: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    results: dict[str, Any] = {}
    untrained = load_adapter(
        config,
        "seeded_untrained",
        mods,
        torch,
        roster,
        inputs["checkpoint_stats"]["seeded_untrained_checkpoint"],
    )
    untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
    untrained_before_binding = write(
        evaluation / "seeded-untrained-before.json", untrained_before
    )
    for label in LABELS:
        adapter = load_adapter(
            config,
            label,
            mods,
            torch,
            roster,
            inputs["checkpoint_stats"][f"{label}_checkpoint"],
        )
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, mods["resource_guard"], torch, f"candidate-{label}-loaded"
            ),
        )
        results[label] = evaluate_candidate(
            label,
            adapter,
            untrained,
            runtime,
            config,
            inputs,
            native_rows,
            evaluation,
            mods,
            torch,
            resources,
            roster,
        )
        adapter.to("cpu")
        adapter = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, mods["resource_guard"], torch, f"candidate-{label}-complete"
            ),
        )
    untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
    if untrained_after != untrained_before:
        raise EvaluationPhaseError("mapping-matched seeded control changed")
    untrained_after_binding = write(
        evaluation / "seeded-untrained-after.json", untrained_after
    )
    untrained.to("cpu")
    control = {
        "mapping": "primary_monotone",
        "checkpoint": dict(config["seeded_untrained_checkpoint"]),
        "before": untrained_before_binding,
        "after": untrained_after_binding,
        "frozen": True,
        **FLAGS,
    }
    return results, control


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw_config = read_regular(config_path)
    config = json.loads(raw_config)
    inputs = validate_config(config, config_path, claimed, raw_config)
    if output != Path(str(config["output_root"])) / "run-v1":
        raise EvaluationPhaseError("evaluation output path changed")
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-two-source-gate-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config)
    guard = mods["resource_guard"]
    admission = guard.resources(dict(config), admission=True)
    if admission["free_disk_bytes"] < sum(config["tensor_budget"].values()):
        raise EvaluationPhaseError(
            "native reference budget would consume the disk reserve"
        )
    write(
        run / "admission.json",
        {"schema": "olmo-granite-two-source-gate-evaluation-admission/v1", **admission},
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise EvaluationPhaseError("CUDA environment changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-two-source-gate-evaluation-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = run / "resources.jsonl"
    native_dir = run / "native"
    native_dir.mkdir()
    evaluation = run / "evaluation"
    evaluation.mkdir()
    runtime = adapter = untrained = None
    primary = None
    checkpoint_before = {
        name: stat_identity(stat_check(config[name]))
        for name in (
            "contemporaneous_primary_pure_kl_checkpoint",
            "two_source_scalar_gate_pure_kl_checkpoint",
            "seeded_untrained_checkpoint",
        )
    }
    if checkpoint_before != inputs["checkpoint_stats"]:
        raise EvaluationPhaseError("accepted checkpoint stat anchors changed")
    try:
        roster = mods["roster_runtime"]
        manifest = read_bound(config, "manifest")
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=mods["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        if (
            runtime.identity != TARGET_IDENTITY
            or runtime.model_artifacts_sha256 != TARGET_ARTIFACT
        ):
            raise EvaluationPhaseError("Granite identity changed")
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_model_manifest"]:
            raise EvaluationPhaseError("accepted Granite model manifest changed")
        write(run / "model-before.json", model_before)
        append(
            resources,
            mods["fit_probe"].resource_row(config, guard, torch, "target-model-loaded"),
        )
        native = native_references(
            config, inputs, runtime, native_dir, mods, torch, resources
        )
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, guard, torch, "native-references-frozen"
            ),
        )
        results, control = evaluate_all_candidates(
            config,
            inputs,
            runtime,
            native["rows"],
            evaluation,
            mods,
            torch,
            resources,
            roster,
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise EvaluationPhaseError("Granite model changed")
        append(
            resources, mods["fit_probe"].resource_row(config, guard, torch, "completed")
        )
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        checkpoint_after = {
            name: stat_identity(stat_check(config[name])) for name in checkpoint_before
        }
        if checkpoint_after != checkpoint_before:
            raise EvaluationPhaseError("checkpoint identity changed during evaluation")
        checkpoint_identities = write(
            run / "checkpoint-identities.json",
            {
                "schema": "olmo-granite-two-source-gate-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-two-source-gate-evaluation-tensor-inventory/v1",
                "records": [
                    {"case_id": case["id"], "file": native["rows"][case["id"]]["file"]}
                    for case in inputs["dev"]
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in native["rows"].values()),
                **FLAGS,
            },
        )
        metadata_bytes = sum(
            path.stat().st_size
            for path in run.rglob("*")
            if path.is_file() and path.suffix != ".pt"
        )
        if metadata_bytes > config["tensor_budget"]["metadata_bytes_maximum"]:
            raise EvaluationPhaseError("evaluation metadata budget changed")
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "native_references": native["manifest"],
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": checkpoint_identities,
            "seeded_control": control,
            "evaluations": results,
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluation_rows": 128,
            "training_performed": False,
            "dev_evaluation_performed": True,
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "olmo-granite-two-source-gate-evaluation-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": rb,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        try:
            write(
                run / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        for value in (adapter, untrained):
            if value is not None:
                try:
                    value.to("cpu")
                except BaseException:
                    pass
        adapter = untrained = None
        gc.collect()
        if runtime is not None:
            try:
                mods["fit_probe"]._cleanup(
                    torch,
                    mods["roster_runtime"],
                    runtime,
                    run / "cleanup-error-state.json",
                )
            except BaseException as cleanup_error:
                try:
                    write(
                        run / "cleanup-error.json",
                        {
                            "error_type": type(cleanup_error).__name__,
                            "error_message": str(cleanup_error),
                            "primary_error": type(primary).__name__
                            if primary
                            else None,
                            **FLAGS,
                        },
                    )
                except BaseException:
                    pass


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    raw_config = read_regular(config_path)
    config = json.loads(raw_config)
    validate_config(config, config_path, claimed, raw_config)
    imported = sorted(load_helpers(config))
    import torch

    if torch.cuda.is_initialized():
        raise EvaluationPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-two-source-gate-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "tensor_values_loaded": 0,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {x: signal.getsignal(x) for x in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise EvaluationPhaseError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if a.validate_only:
        print(json.dumps(validate_only(a.config, a.config_sha256), sort_keys=True))
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(a.config, a.config_sha256, a.output)
    except BaseException as error:
        if a.output.is_dir() and not (a.output / "FAILED.json").exists():
            try:
                write(
                    a.output / "FAILED.json",
                    {
                        "schema": "olmo-granite-two-source-gate-evaluation-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": a.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise
    finally:
        restore_signal_handlers(previous)


if __name__ == "__main__":
    main()
