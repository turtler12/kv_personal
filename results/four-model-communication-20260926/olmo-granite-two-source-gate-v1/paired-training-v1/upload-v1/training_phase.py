"""Fixed one-epoch OLMo2-to-Granite adapter training phase."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import stat
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "olmo-granite-two-source-gate-paired-training-config/v1"
RESULT_SCHEMA = "olmo-granite-two-source-gate-paired-training-result/v1"
UPDATES = 2048
SCHEDULE_SHA256 = "ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65"
TIMEOUT = 7200
INNER_TIMEOUT = 6960
SEED = 2026100222
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
PARAMETERS = 194_908_160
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
BIT_PRESERVATION_SHA256 = {
    "bit_preservation_amendment": "cc9f00ea1aab9a714ff68928d3232b3cadef5b4c4510ea2771140427b8cd7380",
    "bit_preservation_approval": "3c3f7b05d74ce86ba923c8d6b79d396c059317714da5d12515db5d64c851dd7f",
    "bit_preservation_diagnostic_acceptance": "f95476ce2fa8674753fa144385377c00e62b7699dea6aef92c2c1e6da4fc02bc",
    "bit_preservation_diagnostic_result": "789970ea37eb4f8d4b9bd73636d41be6f40e01e73d829706b6cd722bf5c7e6dc",
    "bit_preservation_diagnostic_physical_closure": "9bdf2e3f30c7e78ba8fe2cbbbf1faa4a8346cbe8b25ed49eee6556829c8b2b20",
    "original_exact_zero_gate": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b",
}
RECOMPUTE_SHA256 = {
    "memory_amendment": "8246ed6e775a377445657842986265862405037f45e212ed88f019c678b2eff7",
    "memory_approval": "29443712e3527650aa1810b340c7e0b0787c2aff1385541fcf4592d030a1d180",
    "memory_failure": "005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c",
    "original_exact_zero_gate": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b",
    "exact_zero_gate": "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65",
}
ALLOCATOR42_SHA256 = {
    "allocator_amendment": "e55e3d833266451d52fb68690a2b9f7b454cf6a7ef22889d7bb04198a82d1c8d",
    "allocator_approval": "7a3a8586ebac906d5bdf8f8b2d3ecd2cde04a9c421ec1e567287b3e5a6a93a2b",
    "allocator_failure": "87ff44f6afc9e1d112999ee0334195d7aa51c6725def921f2d521abc0df1e01e",
    "allocator_raw_failure": "b40c771bf0d552d6beb631091ccd1de42efffadffc12daddb1e3f78da68e5805",
}
HELPERS = {
    "resource_guard",
    "roster_runtime",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "exact_zero_gate",
}
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "exact_zero_gate",
)
TOP_KEYS = {
    "schema",
    "predecessor_config",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "data_readiness",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "initialization_acceptance",
    "initialization_result",
    "initialization_physical_closure",
    "initialized_checkpoint",
    "initialized_checkpoint_metadata",
    "initialized_adapter_manifest",
    "seeded_control_checkpoint",
    "seeded_control_metadata",
    "seeded_control_proof",
    "fresh_dev_acceptance",
    "fresh_dev_cases",
    "prospective_inputs",
    "primary_mapping",
    "manifest",
    "plan",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "training",
    "tensor_budget",
    "flags",
    "feasibility_resource_amendment",
    "feasibility_resource_amendment_review",
    "calibration_result",
    "secondary_mapping",
    "bit_preservation_amendment",
    "bit_preservation_approval",
    "bit_preservation_diagnostic_acceptance",
    "bit_preservation_diagnostic_result",
    "bit_preservation_diagnostic_physical_closure",
    "memory_amendment",
    "memory_approval",
    "memory_failure",
    "original_exact_zero_gate",
    "allocator_amendment",
    "allocator_approval",
    "allocator_failure",
    "allocator_raw_failure",
    "paired_resource_amendment",
    "paired_resource_review",
    "feasibility_acceptance",
    "feasibility_result",
    "feasibility_physical_closure",
}


class PairedTrainingError(RuntimeError):
    pass


TrainingPhaseError = PairedTrainingError


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        raise PairedTrainingError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise PairedTrainingError(f"bound input changed: {path}")
    return path


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise PairedTrainingError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
    ):
        raise PairedTrainingError(f"bound file identity changed: {path}")
    return path


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.stat()
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def same_content_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def load_helpers(
    config: Mapping[str, Any],
    snapshots: Mapping[str, tuple[Path, bytes]] | None = None,
) -> dict[str, Any]:
    verified = dict(snapshots or {})
    paths: dict[str, Path] = {}
    raw_helpers: dict[str, bytes] = {}
    for name in HELPER_IMPORT_ORDER:
        record = config["helpers"][name]
        key = str(record["path"])
        if key not in verified:
            verified[key] = read_bound(record)
        paths[name], raw_helpers[name] = verified[key]
    for parent in reversed(
        list(dict.fromkeys(str(path.parent) for path in paths.values()))
    ):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules: dict[str, Any] = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module_bytes(name, paths[name], raw_helpers[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise PairedTrainingError(f"helper import resolved outside binding: {name}")
    return modules


def schedule(training_order: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if len(training_order) != UPDATES:
        raise PairedTrainingError("TRAIN order must contain exactly 2048 cases")
    rows = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(training_order, 1)
    ]
    if len({row["case_id"] for row in rows}) != UPDATES:
        raise PairedTrainingError("TRAIN schedule must contain 2048 unique cases")
    return rows


def validate_fixed_schedule(
    rows: Sequence[Mapping[str, Any]],
    prospective: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    fixed = prospective.get("fixed_training")
    accepted = prospective.get("accepted_evidence_bindings", {}).get(
        "accepted_training_source_manifest"
    )
    if (
        prospective.get("schema")
        != "olmo-granite-two-source-gate-prospective-inputs/v1"
        or not isinstance(fixed, Mapping)
        or fixed.get("schedule_sha256") != SCHEDULE_SHA256
        or canonical(rows) != SCHEDULE_SHA256
        or not same_content_binding(accepted, source_manifest)
        or fixed.get("updates") != UPDATES
        or fixed.get("cases") != UPDATES
        or fixed.get("epochs") != 1
        or fixed.get("seed") != SEED
        or fixed.get("scored_tokens") != 64
        or fixed.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "foreach": False,
            "clip_norm": 1.0,
        }
        or config["training"]["objective"] != "pure_kl"
    ):
        raise PairedTrainingError("accepted TRAIN schedule or optimizer changed")


def validate_prospective_timeouts(
    config: Mapping[str, Any], prospective: Mapping[str, Any]
) -> None:
    bounds = prospective.get("resources", {})
    if config.get("timeout_seconds") != bounds.get(
        "paired_training_timeout_seconds"
    ) or config.get("inner_timeout_seconds") != bounds.get(
        "paired_training_inner_timeout_seconds"
    ):
        raise PairedTrainingError("prospective training timeout bounds changed")


def validate_file_inventory(
    config: Mapping[str, Any],
) -> dict[str, tuple[Path, bytes]]:
    metadata = [
        *config["helpers"].values(),
        *config["code"].values(),
        *(
            config[key]
            for key in (
                "data",
                "data_readiness",
                "capture_acceptance",
                "capture_result",
                "capture_physical_closure",
                "source_manifest",
                "initialization_acceptance",
                "initialization_result",
                "initialization_physical_closure",
                "initialized_checkpoint_metadata",
                "initialized_adapter_manifest",
                "seeded_control_metadata",
                "seeded_control_proof",
                "fresh_dev_acceptance",
                "fresh_dev_cases",
                "prospective_inputs",
                "manifest",
                "plan",
                "plan_approval",
                "predecessor_config",
                "feasibility_resource_amendment",
                "feasibility_resource_amendment_review",
                "calibration_result",
                "bit_preservation_amendment",
                "bit_preservation_approval",
                "bit_preservation_diagnostic_acceptance",
                "bit_preservation_diagnostic_result",
                "bit_preservation_diagnostic_physical_closure",
                "memory_amendment",
                "memory_approval",
                "memory_failure",
                "original_exact_zero_gate",
                "allocator_amendment",
                "allocator_approval",
                "allocator_failure",
                "allocator_raw_failure",
                "paired_resource_amendment",
                "paired_resource_review",
                "feasibility_acceptance",
                "feasibility_result",
                "feasibility_physical_closure",
            )
        ),
    ]
    snapshots: dict[str, tuple[Path, bytes]] = {}
    for record in metadata:
        key = str(record["path"])
        observed = read_bound(record)
        if key in snapshots and snapshots[key][1] != observed[1]:
            raise PairedTrainingError("duplicate bound path changed during snapshot")
        snapshots[key] = observed
    stat_check(config["initialized_checkpoint"])
    stat_check(config["seeded_control_checkpoint"])
    return snapshots


def snapshot_json(
    record: Mapping[str, Any], snapshots: Mapping[str, tuple[Path, bytes]]
) -> Any:
    key = str(record["path"])
    if key not in snapshots:
        raise PairedTrainingError(f"bound JSON was not snapshotted: {key}")
    try:
        return json.loads(snapshots[key][1])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PairedTrainingError(f"bound JSON changed: {key}") from error


def validate_initialization_lineage(
    result: Mapping[str, Any],
    report: Mapping[str, Any],
    proof: Mapping[str, Any],
    initialized_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    mapping = config["primary_mapping"]
    case_ids = report.get("case_ids")
    declarations = report.get("declarations")
    reports = report.get("reports")
    if (
        report.get("schema") != "olmo-granite-selected-layer-initialization-report/v1"
        or not same_content_binding(
            report.get("seeded_control_proof"), config.get("seeded_control_proof")
        )
        or not isinstance(case_ids, list)
        or len(case_ids) != 16
        or report.get("case_ids_sha256") != canonical(case_ids)
        or report.get("mapping") != mapping
        or report.get("mapping_sha256") != canonical(mapping)
        or report.get("layers") != 40
        or report.get("ridge") != 0.01
        or report.get("maximum_tokens") != 16384
        or not isinstance(declarations, list)
        or len(declarations) != 16
        or [row.get("case_id") for row in declarations] != case_ids
        or not isinstance(reports, list)
        or len(reports) != 40
        or [row.get("layer") for row in reports] != list(range(40))
        or report.get("adapter_manifest") != initialized_manifest
    ):
        raise PairedTrainingError("map-specific initializer report changed")
    if (
        proof.get("schema") != "olmo-granite-selected-layer-seeded-control-proof/v1"
        or proof.get("dimensions") != DIMENSIONS
        or proof.get("mapping") != "primary_monotone"
        or proof.get("mapping_sha256") != canonical(mapping)
        or proof.get("seed") != SEED
        or proof.get("pre_initialization_state_equal") is not True
        or proof.get("storage_aliased") is not False
        or proof.get("original_normalization_preserved") is not True
        or not isinstance(proof.get("state_rows"), int)
    ):
        raise PairedTrainingError("mapping-matched seeded control proof changed")
    for label, record in (
        ("initializer report", report),
        ("seeded control proof", proof),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise PairedTrainingError(f"{label} {key} changed")


def read_bound(value: Any) -> tuple[Path, bytes]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise PairedTrainingError("file binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute():
        raise PairedTrainingError(f"bound input changed: {path}")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise PairedTrainingError(f"bound input changed: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise PairedTrainingError(f"bound input changed: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        before_identity = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )
        after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        current_identity = (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        )
        if (
            before_identity != after_identity
            or after_identity != current_identity
            or len(raw) != after.st_size
            or len(raw) != value["bytes"]
            or hashlib.sha256(raw).hexdigest() != value["sha256"]
        ):
            raise PairedTrainingError(f"bound input changed: {path}")
    finally:
        os.close(descriptor)
    return path, raw


def read_config_snapshot(path: Path, claimed: str) -> bytes:
    if not path.is_absolute():
        path = path.resolve()
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise PairedTrainingError("config contract or SHA changed") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise PairedTrainingError("config contract or SHA changed")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            != (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
            or len(raw) != after.st_size
            or hashlib.sha256(raw).hexdigest() != claimed
        ):
            raise PairedTrainingError("config contract or SHA changed")
        return raw
    finally:
        os.close(descriptor)


def load_module_bytes(name: str, path: Path, raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise PairedTrainingError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def snapshot_bit_preservation_inputs(
    config: Mapping[str, Any], snapshots: Mapping[str, tuple[Path, bytes]]
) -> dict[str, Any]:
    raw_inputs: dict[str, bytes] = {}
    paths: dict[str, Path] = {}
    for key, expected_sha256 in BIT_PRESERVATION_SHA256.items():
        record = (
            config["original_exact_zero_gate"]
            if key == "original_exact_zero_gate"
            else config[key]
        )
        if not isinstance(record, Mapping) or record.get("sha256") != expected_sha256:
            raise PairedTrainingError("pinned bit-preservation input changed")
        paths[key], raw_inputs[key] = snapshots[str(record["path"])]
    return {
        "approval": json.loads(raw_inputs["bit_preservation_approval"]),
        "acceptance": json.loads(raw_inputs["bit_preservation_diagnostic_acceptance"]),
        "result": json.loads(raw_inputs["bit_preservation_diagnostic_result"]),
        "closure": json.loads(
            raw_inputs["bit_preservation_diagnostic_physical_closure"]
        ),
        "exact_zero_gate": load_module_bytes(
            "two_source_gate_exact_zero_gate",
            paths["original_exact_zero_gate"],
            raw_inputs["original_exact_zero_gate"],
        ),
    }


def snapshot_recompute_inputs(
    config: Mapping[str, Any], snapshots: Mapping[str, tuple[Path, bytes]]
) -> dict[str, Any]:
    raw_inputs: dict[str, bytes] = {}
    paths: dict[str, Path] = {}
    for key, expected_sha256 in RECOMPUTE_SHA256.items():
        record = (
            config["helpers"]["exact_zero_gate"]
            if key == "exact_zero_gate"
            else config[key]
        )
        if not isinstance(record, Mapping) or record.get("sha256") != expected_sha256:
            raise PairedTrainingError("pinned recompute input changed")
        paths[key], raw_inputs[key] = snapshots[str(record["path"])]
    approval = json.loads(raw_inputs["memory_approval"])
    failure = json.loads(raw_inputs["memory_failure"])
    if (
        approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-recompute-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_FOUR_PROBE_RECOMPUTE_FEASIBILITY"
        or approval.get("approved") is not True
        or approval.get("scope")
        != "Original four isolated feasibility probes only, eight forward/backward passes and four disposable updates; no paired training or qualification."
        or not same_content_binding(
            approval.get("amendment"), config["memory_amendment"]
        )
        or not same_content_binding(approval.get("failure"), config["memory_failure"])
        or not same_content_binding(
            approval.get("original_exact_zero_gate"), config["original_exact_zero_gate"]
        )
        or not same_content_binding(
            approval.get("exact_zero_gate"), config["helpers"]["exact_zero_gate"]
        )
        or failure.get("schema")
        != "olmo-granite-two-source-gate-feasibility-bit-preserving-memory-failure-evidence/v1"
        or failure.get("failure_occurred_during_unwritten_stage")
        != "probe-2-moments-resident-pass-complete"
        or failure.get("completed_probe_receipts") != 1
        or failure.get("strict_zero") is not True
        or any(approval.get(key) is not False for key in FLAGS)
        or any(failure.get(key) is not False for key in FLAGS)
    ):
        raise PairedTrainingError("approved recompute lineage changed")
    return {
        "exact_zero_gate": load_module_bytes(
            "two_source_gate_recompute_exact_zero_gate",
            paths["exact_zero_gate"],
            raw_inputs["exact_zero_gate"],
        )
    }


def snapshot_allocator42_inputs(
    config: Mapping[str, Any], snapshots: Mapping[str, tuple[Path, bytes]]
) -> None:
    raw_inputs: dict[str, bytes] = {}
    for key, expected_sha256 in ALLOCATOR42_SHA256.items():
        record = config[key]
        if not isinstance(record, Mapping) or record.get("sha256") != expected_sha256:
            raise PairedTrainingError("pinned allocator42 input changed")
        _, raw_inputs[key] = snapshots[str(record["path"])]
    approval = json.loads(raw_inputs["allocator_approval"])
    failure = json.loads(raw_inputs["allocator_failure"])
    raw_failure = json.loads(raw_inputs["allocator_raw_failure"])
    if (
        approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_FOUR_PROBE_ALLOCATOR42_FEASIBILITY"
        or approval.get("approved") is not True
        or not same_content_binding(
            approval.get("amendment"), config["allocator_amendment"]
        )
        or not same_content_binding(
            approval.get("failure"), config["allocator_failure"]
        )
        or not same_content_binding(
            approval.get("raw_failure"), config["allocator_raw_failure"]
        )
        or approval.get("allocator_limit_bytes") != 42 << 30
        or approval.get("process_ceiling_bytes") != 43 << 30
        or failure.get("schema")
        != "olmo-granite-two-source-gate-recompute-memory-failure-evidence/v1"
        or failure.get("completed_probe_receipts") != 1
        or not isinstance(failure.get("pre_cap_observations"), dict)
        or len(failure["pre_cap_observations"]) != 2
        or failure.get("lock_released") is not True
        or failure.get("task_pids_absent") != [525872, 525873]
        or failure.get("tensor_files_hashed") != 0
        or failure.get("tensor_files_copied") != 0
        or raw_failure.get("lock_released") is not True
        or raw_failure.get("task_pids_absent") != [525872, 525873]
        or raw_failure.get("tensor_files_hashed") != 0
        or raw_failure.get("tensor_files_copied") != 0
        or any(approval.get(key) is not False for key in FLAGS)
        or any(failure.get(key) is not False for key in FLAGS)
    ):
        raise PairedTrainingError("approved allocator42 lineage changed")


def validate_bit_preservation_lineage(
    config: Mapping[str, Any],
    approval: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    result: Mapping[str, Any],
    closure: Mapping[str, Any],
) -> None:
    if (
        approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-bit-preserving-plan-review/v1"
        or approval.get("verdict")
        != "APPROVE_FIXED_FOUR_PROBE_BIT_PRESERVING_FEASIBILITY"
        or approval.get("approved") is not True
        or not same_content_binding(
            approval.get("amendment"), config["bit_preservation_amendment"]
        )
        or not same_content_binding(
            approval.get("exact_zero_gate"), config["original_exact_zero_gate"]
        )
        or not same_content_binding(
            approval.get("diagnostic_acceptance"),
            config["bit_preservation_diagnostic_acceptance"],
        )
        or not same_content_binding(
            approval.get("diagnostic_result"),
            config["bit_preservation_diagnostic_result"],
        )
        or not same_content_binding(
            approval.get("diagnostic_closure"),
            config["bit_preservation_diagnostic_physical_closure"],
        )
        or acceptance.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-bit-preserving-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_ALPHA_ZERO_BIT_PRESERVING_DIAGNOSTIC"
        or acceptance.get("approved") is not True
        or acceptance.get("strict_identity_gate_passed") is not True
        or acceptance.get("legacy_control_comparisons_exact") != 18
        or acceptance.get("fresh_tensor_comparisons_exact") != 97
        or acceptance.get("alpha_gradient_norm") != 7.302493095397949
        or acceptance.get("forward_backward_passes") != 2
        or acceptance.get("strict_zero_cleanups") != 2
        or acceptance.get("historical_tensor_files_rehashed") != 0
        or acceptance.get("new_tensor_files") != 0
        or not same_content_binding(
            acceptance.get("result"), config["bit_preservation_diagnostic_result"]
        )
        or not same_content_binding(
            acceptance.get("physical_closure"),
            config["bit_preservation_diagnostic_physical_closure"],
        )
        or result.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-result/v1"
        or result.get("forward_backward_passes") != 2
        or result.get("optimizer_steps") != 0
        or result.get("endpoints_written") != 0
        or result.get("strict_zero_each_arm") is not True
        or result.get("training_performed") is not False
        or result.get("evaluation_performed") is not False
        or closure.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-bit-preserving-physical-closure/v1"
        or closure.get("verdict") != "PASS_ALPHA_ZERO_BIT_PRESERVING_PHYSICAL_CLOSURE"
        or closure.get("strict_zero_cleanups") != 2
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("new_tensor_files") != 0
        or not same_content_binding(
            closure.get("result"), config["bit_preservation_diagnostic_result"]
        )
        or any(approval.get(key) is not False for key in FLAGS)
        or any(acceptance.get(key) is not False for key in FLAGS)
        or any(result.get(key) is not False for key in FLAGS)
        or any(closure.get(key) is not False for key in FLAGS)
    ):
        raise PairedTrainingError("accepted bit-preservation lineage changed")


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, expected in FLAGS.items():
        if record.get(key) is not expected:
            raise PairedTrainingError(f"{label} {key} changed")


def replay_secondary(matrix: Any, primary: Sequence[int]) -> list[int]:
    if (
        not isinstance(matrix, list)
        or len(matrix) != 32
        or any(not isinstance(row, list) or len(row) != 40 for row in matrix)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for row in matrix
            for value in row
        )
    ):
        raise PairedTrainingError("calibration score matrix changed")
    return [
        max(
            (source for source in range(1, 32) if source != primary[target]),
            key=lambda source: (float(matrix[source][target]), -source),
        )
        for target in range(40)
    ]


def validate_source_physical_records(
    records: Sequence[Mapping[str, Any]], physical: Mapping[str, Any]
) -> None:
    reused_stats = physical.get("reused_stat_identities")
    new_bindings = physical.get("new_tensor_bindings")
    if not isinstance(reused_stats, list) or not isinstance(new_bindings, list):
        raise PairedTrainingError("accepted source physical inventory changed")
    accepted_source_stats = {
        str(row["path"]): row
        for row in reused_stats
        if isinstance(row, Mapping) and "path" in row
    }
    accepted_new_bindings = {
        str(row["path"]): row
        for row in new_bindings
        if isinstance(row, Mapping) and "path" in row
    }
    for record in records:
        stat = record.get("stat_identity")
        file_record = record.get("file")
        accepted = (
            accepted_source_stats.get(str(stat.get("path"))) == stat
            if isinstance(stat, Mapping)
            and record.get("provenance") == "accepted_fit_reuse"
            else isinstance(file_record, Mapping)
            and accepted_new_bindings.get(str(file_record.get("path"))) == file_record
            and record.get("provenance") == "new_source_capture"
        )
        if not accepted:
            raise PairedTrainingError("probe source physical identity changed")


def validate_config(
    config: Mapping[str, Any],
    path: Path,
    claimed: str,
    raw_config: bytes | None = None,
) -> dict[str, Any]:
    if raw_config is None:
        _, raw_config = read_bound(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": claimed}
        )
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or hashlib.sha256(raw_config).hexdigest() != claimed
    ):
        raise PairedTrainingError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
        or config.get("training")
        != {
            "arms": [
                "contemporaneous_primary_pure_kl",
                "two_source_scalar_gate_pure_kl",
            ],
            "updates_per_arm": 2048,
            "total_updates": 4096,
            "epochs_per_arm": 1,
            "cases": 2048,
            "objective": "pure_kl",
            "scored_tokens": 64,
        }
        or config.get("tensor_budget")
        != {
            "endpoint_bytes_maximum": 1 << 30,
            "endpoint_files": 2,
            "metadata_bytes_maximum": 512 << 20,
            "disk_reserve_bytes": 30 << 30,
        }
    ):
        raise PairedTrainingError("fixed paired training contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
    }:
        raise PairedTrainingError("helper/code inventory changed")
    snapshots = validate_file_inventory(config)
    predecessor, predecessor_raw = snapshots[str(config["predecessor_config"]["path"])]
    if (
        hashlib.sha256(predecessor_raw).hexdigest()
        != "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d"
    ):
        raise PairedTrainingError("accepted pure-KL predecessor changed")
    driver, _ = snapshots[str(config["code"]["driver"]["path"])]
    if driver.resolve() != Path(__file__).resolve():
        raise PairedTrainingError("active driver is not bound")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 42 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    } or config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 30718008,
    }:
        raise PairedTrainingError("H100 resource contract changed")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/paired-training-v1/attempt-v1"
    ):
        raise PairedTrainingError("paired training output root changed")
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
        raise PairedTrainingError("model contract changed")

    data = snapshot_json(config["data"], snapshots)
    training_cases, order = data.get("training_cases"), data.get("training_order")
    if (
        not isinstance(training_cases, list)
        or not isinstance(order, list)
        or len(training_cases) != UPDATES
    ):
        raise PairedTrainingError("route TRAIN inventory changed")
    rows = schedule(order)
    indexed = {str(row["id"]): row for row in training_cases}
    prospective = snapshot_json(config["prospective_inputs"], snapshots)
    validate_fixed_schedule(rows, prospective, config["source_manifest"], config)
    validate_prospective_timeouts(config, prospective)
    if (
        len(indexed) != UPDATES
        or {row["case_id"] for row in rows} != set(indexed)
        or data.get("training_order_sha256") != canonical(order)
    ):
        raise PairedTrainingError("route TRAIN schedule changed")

    capture = snapshot_json(config["capture_result"], snapshots)
    physical = snapshot_json(config["capture_physical_closure"], snapshots)
    manifest = snapshot_json(config["source_manifest"], snapshots)
    acceptance = snapshot_json(config["capture_acceptance"], snapshots)
    if (
        capture.get("schema") != "olmo-granite-route-source-capture-result/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or acceptance.get("approved") is not True
        or physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or physical.get("historical_files_rehashed") != 0
        or physical.get("strict_zero_cleanup") is not True
        or not isinstance(manifest.get("records"), list)
        or not same_content_binding(
            capture.get("combined_manifest"), config["source_manifest"]
        )
        or not same_content_binding(acceptance.get("result"), config["capture_result"])
        or not same_content_binding(
            acceptance.get("physical_closure"), config["capture_physical_closure"]
        )
    ):
        raise PairedTrainingError("accepted source capture lineage changed")

    primary = config.get("primary_mapping")
    if (
        not isinstance(primary, list)
        or len(primary) != 40
        or canonical(primary)
        != "66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5"
    ):
        raise PairedTrainingError("primary mapping changed")
    calibration = snapshot_json(config["calibration_result"], snapshots)
    secondary = replay_secondary(calibration.get("selection_score_matrix"), primary)
    if (
        secondary != config.get("secondary_mapping")
        or canonical(secondary)
        != "bbba55a56e22905dc2ff25f22b3044569feb68accf98d88e542a698edb6c2230"
    ):
        raise PairedTrainingError("secondary mapping replay changed")

    amendment = snapshot_json(config["feasibility_resource_amendment"], snapshots)
    review = snapshot_json(config["feasibility_resource_amendment_review"], snapshots)
    if (
        amendment.get("schema")
        != "olmo-granite-two-source-gate-feasibility-resource-amendment/v1"
        or amendment.get("phase_totals")
        != {
            "isolated_probes": 4,
            "forward_backward_passes": 8,
            "optimizer_steps": 4,
            "endpoints_written": 0,
        }
        or review.get("schema")
        != "olmo-granite-two-source-gate-feasibility-resource-amendment-review/v1"
        or review.get("verdict")
        != "APPROVE_STEADY_STATE_FEASIBILITY_RESOURCE_AMENDMENT"
        or review.get("approved") is not True
        or not same_content_binding(
            review.get("amendment"), config["feasibility_resource_amendment"]
        )
    ):
        raise PairedTrainingError("feasibility amendment changed")
    paired_amendment, paired_amendment_raw = snapshots[
        str(config["paired_resource_amendment"]["path"])
    ]
    paired_review = snapshot_json(config["paired_resource_review"], snapshots)
    feasibility_acceptance = snapshot_json(config["feasibility_acceptance"], snapshots)
    if (
        hashlib.sha256(paired_amendment_raw).hexdigest()
        != "b767fb38b9642a8bb41f9701b08fc3813ef1d00fdcbeafbf457015bf21797dd5"
        or paired_review.get("schema")
        != "olmo-granite-two-source-gate-paired-resource-review/v1"
        or paired_review.get("verdict")
        != "APPROVE_PAIRED_ALLOCATOR42_RESOURCE_CONTRACT"
        or paired_review.get("approved") is not True
        or not same_content_binding(
            paired_review.get("amendment"), config["paired_resource_amendment"]
        )
        or feasibility_acceptance.get("verdict")
        != "ACCEPT_VALID_ALLOCATOR42_FEASIBILITY_PHYSICAL_EVIDENCE"
        or feasibility_acceptance.get("approved") is not True
        or not same_content_binding(
            feasibility_acceptance.get("result"), config["feasibility_result"]
        )
        or not same_content_binding(
            feasibility_acceptance.get("physical_closure"),
            config["feasibility_physical_closure"],
        )
    ):
        raise PairedTrainingError("paired resource acceptance changed")
    fresh = snapshot_json(config["fresh_dev_acceptance"], snapshots)
    fresh_cases = snapshot_json(config["fresh_dev_cases"], snapshots)
    if (
        fresh.get("schema")
        != "olmo-granite-two-source-gate-fresh-dev-independent-acceptance/v1"
        or fresh.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or fresh.get("approved") is not True
        or fresh.get("final_dev_frozen") is not True
        or fresh.get("cases") != 64
        or not same_content_binding(fresh.get("candidate"), config["fresh_dev_cases"])
        or fresh.get("ordered_case_ids_sha256") != fresh_cases.get("case_ids_sha256")
    ):
        raise PairedTrainingError("fresh DEV acceptance changed")
    plan_review = snapshot_json(config["plan_approval"], snapshots)
    if (
        plan_review.get("schema") != "olmo-granite-two-source-gate-plan-review/v1"
        or plan_review.get("verdict") != "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
        or plan_review.get("approved") is not True
        or not same_content_binding(plan_review.get("plan"), config["plan"])
        or not same_content_binding(
            plan_review.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise PairedTrainingError("plan approval changed")

    bit_inputs = snapshot_bit_preservation_inputs(config, snapshots)
    validate_bit_preservation_lineage(
        config,
        bit_inputs["approval"],
        bit_inputs["acceptance"],
        bit_inputs["result"],
        bit_inputs["closure"],
    )
    recompute_inputs = snapshot_recompute_inputs(config, snapshots)
    snapshot_allocator42_inputs(config, snapshots)

    init_acceptance = snapshot_json(config["initialization_acceptance"], snapshots)
    init_result = snapshot_json(config["initialization_result"], snapshots)
    init_physical = snapshot_json(config["initialization_physical_closure"], snapshots)
    metadata = snapshot_json(config["initialized_checkpoint_metadata"], snapshots)
    control_metadata = snapshot_json(config["seeded_control_metadata"], snapshots)
    initialized_manifest = snapshot_json(
        config["initialized_adapter_manifest"], snapshots
    )
    report_path, report_raw = read_bound(init_result["report"])
    snapshots[str(report_path)] = (report_path, report_raw)
    initialization_report = snapshot_json(init_result["report"], snapshots)
    seeded_control_proof = snapshot_json(config["seeded_control_proof"], snapshots)
    if (
        init_acceptance.get("verdict") != "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION"
        or init_acceptance.get("approved") is not True
        or init_physical.get("verdict")
        != "PASS_SELECTED_LAYER_INITIALIZATION_PHYSICAL_CLOSURE"
        or init_physical.get("historical_tensor_files_rehashed") != 0
        or init_physical.get("strict_zero_cleanup") is not True
        or metadata.get("mapping_values") != primary
        or control_metadata.get("mapping_values") != primary
        or metadata.get("adapter_manifest") != initialized_manifest
    ):
        raise PairedTrainingError("initializer lineage changed")
    validate_initialization_lineage(
        init_result,
        initialization_report,
        seeded_control_proof,
        initialized_manifest,
        config,
    )
    identities = init_physical.get("new_checkpoint_identities")
    if not isinstance(identities, list) or len(identities) != 2:
        raise PairedTrainingError("checkpoint identity inventory changed")
    checkpoint_identities = {
        str(row["path"]): {
            key: row[key] for key in ("path", "bytes", "device", "inode", "mtime_ns")
        }
        for row in identities
    }
    for key in ("initialized_checkpoint", "seeded_control_checkpoint"):
        checkpoint_path = stat_check(config[key])
        if checkpoint_identities.get(str(checkpoint_path)) != stat_identity(
            checkpoint_path
        ):
            raise PairedTrainingError("checkpoint physical identity changed")

    records = [row for row in manifest["records"] if str(row.get("case_id")) in indexed]
    if len(records) != UPDATES or {str(row.get("case_id")) for row in records} != set(
        indexed
    ):
        raise PairedTrainingError("paired TRAIN source inventory changed")
    validate_source_physical_records(records, physical)
    for record in records:
        source_path = Path(str(record["file"]["path"]))
        if (
            not source_path.is_absolute()
            or source_path.is_symlink()
            or not source_path.is_file()
            or stat_identity(source_path) != record.get("stat_identity")
        ):
            raise PairedTrainingError("TRAIN source current stat changed")
    for label, record in (
        ("capture", acceptance),
        ("capture physical", physical),
        ("initializer", init_acceptance),
        ("initializer physical", init_physical),
        ("fresh DEV", fresh),
        ("plan", plan_review),
        ("amendment review", review),
        ("paired resource review", paired_review),
        ("feasibility acceptance", feasibility_acceptance),
    ):
        _false(record, label)
    return {
        "indexed": indexed,
        "source_records": {str(row["case_id"]): row for row in records},
        "schedule": rows,
        "checkpoint_identities": checkpoint_identities,
        "initialized_manifest": initialized_manifest,
        "secondary_mapping": secondary,
        "exact_zero_gate": recompute_inputs["exact_zero_gate"],
        "manifest": snapshot_json(config["manifest"], snapshots),
        "snapshots": snapshots,
    }


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    file_record = record.get("file")
    if not isinstance(file_record, Mapping):
        raise PairedTrainingError("source capture file binding missing")
    path = Path(str(file_record.get("path")))
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = None
    stat_result = os.fstat(descriptor)
    observed_identity = {
        "path": str(path),
        "bytes": stat_result.st_size,
        "device": stat_result.st_dev,
        "inode": stat_result.st_ino,
        "mtime_ns": stat_result.st_mtime_ns,
    }
    if (
        not path.is_file()
        or path.is_symlink()
        or stat_result.st_size != file_record.get("bytes")
        or observed_identity != record.get("stat_identity")
    ):
        raise PairedTrainingError("source capture physical identity changed")
    try:
        stream = os.fdopen(descriptor, "rb", closefd=False)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if identity(stat_result) != identity(after) or identity(after) != identity(
            current
        ):
            raise PairedTrainingError("source capture changed during same-file load")
    finally:
        if stream is not None:
            stream.close()
        os.close(descriptor)
    source = payload.get("source")
    expected_schema = (
        None
        if record.get("provenance") == "accepted_fit_reuse"
        else "olmo-granite-route-source-capture/v1"
    )
    if (
        record.get("provenance") not in {"accepted_fit_reuse", "new_source_capture"}
        or payload.get("schema") != expected_schema
        or payload.get("case_id") != record.get("case_id")
        or record.get("source_model_identity") != SOURCE_IDENTITY
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise PairedTrainingError("source capture payload changed")
    return payload


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)
    if any(output.iterdir()):
        raise PairedTrainingError("launcher must provide one new empty run directory")


def load_checkpoint_same_fd(
    path: Path, accepted: Mapping[str, Any], torch: Any
) -> Mapping[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = None
    try:
        before = os.fstat(descriptor)
        stream = os.fdopen(descriptor, "rb", closefd=False)
        value = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(item: os.stat_result) -> tuple[int, int, int, int]:
            return (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or stat_identity(path) != accepted
        ):
            raise PairedTrainingError("checkpoint changed during same-file load")
        if not isinstance(value, Mapping):
            raise PairedTrainingError("checkpoint payload changed")
        return value
    finally:
        if stream is not None:
            stream.close()
        os.close(descriptor)


def optimizer_state_proof(
    optimizer: Any, adapter: Any, torch: Any, expected_step: int
) -> dict[str, Any]:
    parameters = list(adapter.parameters())
    state = optimizer.state
    if set(state) != set(parameters):
        raise PairedTrainingError("AdamW state did not materialize for every parameter")
    rows = []
    for parameter in parameters:
        item = state[parameter]
        if set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise PairedTrainingError("AdamW state fields changed")
        if tuple(item["exp_avg"].shape) != tuple(parameter.shape) or tuple(
            item["exp_avg_sq"].shape
        ) != tuple(parameter.shape):
            raise PairedTrainingError("AdamW state shape changed")
        if any(
            not bool(torch.isfinite(item[key]).all())
            for key in ("step", "exp_avg", "exp_avg_sq")
        ):
            raise PairedTrainingError("AdamW state is nonfinite")
        step = float(item["step"].item())
        if step != expected_step:
            raise PairedTrainingError("AdamW state step changed")
        rows.append(
            {
                "name": next(
                    name
                    for name, value in adapter.named_parameters()
                    if value is parameter
                ),
                "shape": list(parameter.shape),
                "step": step,
            }
        )
    return {
        "schema": "olmo-granite-route-optimizer-state/v1",
        "parameters": len(rows),
        "expected_step": expected_step,
        "rows": rows,
        **FLAGS,
    }


def gated_adapter_class(base: Any, torch: Any, exact_zero_gate: Any) -> Any:
    class TwoSourceScalarGateAdapter(base):
        def install_gate(self, secondary: Sequence[int]) -> None:
            if hasattr(self, "alpha") or len(secondary) != 40:
                raise PairedTrainingError("gate installation changed")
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
                raise PairedTrainingError(
                    "bit-preserving frozen-source/gate geometry changed"
                )
            gated = exact_zero_gate.exact_zero_blend(
                source, self.selected, self.secondary_selected, self.alpha, layer_dim=0
            )
            anchor = source[:1].expand(len(self.selected), -1, -1)
            return torch.cat((gated, anchor), -1)

    return TwoSourceScalarGateAdapter


def endpoint_change_proof(
    initialized: Mapping[str, Any], endpoint: Mapping[str, Any]
) -> dict[str, Any]:
    def structure(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (row.get("name"), row.get("shape"), row.get("dtype"), row.get("count"))

    start_rows = initialized.get("tensors")
    end_rows = endpoint.get("tensors")
    if (
        not isinstance(start_rows, list)
        or not isinstance(end_rows, list)
        or initialized.get("tensor_count") != len(end_rows)
        or initialized.get("tensor_count") != endpoint.get("tensor_count")
        or [structure(row) for row in start_rows]
        != [structure(row) for row in end_rows]
    ):
        raise PairedTrainingError("endpoint adapter structure changed")
    changed = sum(
        left.get("native_sha256") != right.get("native_sha256")
        for left, right in zip(start_rows, end_rows, strict=True)
    )
    if (
        initialized.get("manifest_sha256") == endpoint.get("manifest_sha256")
        or changed <= 0
    ):
        raise PairedTrainingError("endpoint adapter did not change")
    return {
        "schema": "olmo-granite-selected-layer-training-endpoint-change-proof/v1",
        "initialized_manifest_sha256": initialized["manifest_sha256"],
        "endpoint_manifest_sha256": endpoint["manifest_sha256"],
        "tensor_count": endpoint["tensor_count"],
        "changed_tensors": changed,
        **FLAGS,
    }


def paired_endpoint_change_proof(
    initialized: Mapping[str, Any], endpoint: Mapping[str, Any], arm: str
) -> dict[str, Any]:
    start_rows = initialized.get("tensors")
    end_rows = endpoint.get("tensors")
    if not isinstance(start_rows, list) or not isinstance(end_rows, list):
        raise PairedTrainingError("endpoint manifest rows changed")
    start = {str(row.get("name")): row for row in start_rows}
    end = {str(row.get("name")): row for row in end_rows}
    added = set(end) - set(start)
    expected_added = (
        {"alpha", "secondary_selected"}
        if arm == "two_source_scalar_gate_pure_kl"
        else set()
    )
    if set(start) - set(end) or added != expected_added:
        raise PairedTrainingError("endpoint adapter structure changed")
    changed = sum(
        start[name].get("native_sha256") != end[name].get("native_sha256")
        for name in start
    )
    if changed <= 0 or initialized.get("manifest_sha256") == endpoint.get(
        "manifest_sha256"
    ):
        raise PairedTrainingError("endpoint adapter did not change")
    return {
        "schema": "olmo-granite-two-source-gate-paired-endpoint-change-proof/v1",
        "arm": arm,
        "initialized_manifest_sha256": initialized["manifest_sha256"],
        "endpoint_manifest_sha256": endpoint["manifest_sha256"],
        "changed_base_tensors": changed,
        "added_gate_state": sorted(added),
        **FLAGS,
    }


def save_endpoint(
    adapter: Any,
    out: Path,
    arm: str,
    config: Mapping[str, Any],
    roster: Any,
    torch: Any,
) -> dict[str, Any]:
    checkpoint_path = out / f"adapter-endpoint-{arm}-02048.pt"
    state = {name: value.detach().cpu() for name, value in adapter.state_dict().items()}
    tensor_bytes = sum(
        int(value.numel() * value.element_size()) for value in state.values()
    )
    if tensor_bytes > int(config["tensor_budget"]["endpoint_bytes_maximum"]):
        raise PairedTrainingError("endpoint exceeds fixed 1 GiB tensor budget")
    if __import__("shutil").disk_usage(out).free < tensor_bytes + int(
        config["tensor_budget"]["disk_reserve_bytes"]
    ):
        raise PairedTrainingError("endpoint would consume fixed disk reserve")
    payload = {
        "schema": "olmo-granite-two-source-gate-paired-training-checkpoint/v1",
        "label": f"{arm}_endpoint_02048",
        "arm": arm,
        "step": UPDATES,
        "dimensions": DIMENSIONS,
        "mapping": "primary_monotone",
        "seed": SEED,
        "objective": "pure_kl",
        "state_dict": state,
        **FLAGS,
    }
    with checkpoint_path.open("xb") as stream:
        torch.save(payload, stream)
    metadata = {key: value for key, value in payload.items() if key != "state_dict"} | {
        "checkpoint": binding(checkpoint_path),
        "adapter_manifest": roster.parameter_manifest(torch, adapter),
    }
    write(out / f"adapter-endpoint-{arm}-02048.json", metadata)
    return metadata


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw_config = read_config_snapshot(config_path, claimed)
    config = json.loads(raw_config)
    inputs = validate_config(config, config_path, claimed, raw_config)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-two-source-gate-paired-training-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config, inputs["snapshots"])
    admission = mods["resource_guard"].resources(dict(config), admission=True)
    write(
        run / "admission.json",
        {
            "schema": "olmo-granite-two-source-gate-paired-training-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise PairedTrainingError("CUDA environment controls changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-two-source-gate-paired-training-runtime-controls/v1",
            "seed": SEED,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            "arm_order": config["training"]["arms"],
            **FLAGS,
        },
    )
    training_root = run / "training"
    training_root.mkdir()
    resources = run / "resources.jsonl"
    roster = mods["roster_runtime"]
    source_rows = inputs["source_records"]
    initialized_path = stat_check(config["initialized_checkpoint"])
    seeded_path = stat_check(config["seeded_control_checkpoint"])
    initialized_stat = inputs["checkpoint_identities"][str(initialized_path)]
    seeded_stat = inputs["checkpoint_identities"][str(seeded_path)]
    if (
        stat_identity(initialized_path) != initialized_stat
        or stat_identity(seeded_path) != seeded_stat
    ):
        raise PairedTrainingError("accepted checkpoint stat changed")
    arms: dict[str, Any] = {}
    endpoints: list[dict[str, Any]] = []
    strict_cleanups = 0
    model_reference: Mapping[str, Any] | None = None
    deadline = time.monotonic() + INNER_TIMEOUT

    for arm_index, arm in enumerate(config["training"]["arms"], start=1):
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        runtime = adapter = optimizer = None
        arm_dir = training_root / arm
        arm_dir.mkdir()
        try:
            frozen_manifest = inputs["manifest"]
            runtime = mods["selected_layer_training"].build_bf16_runtime(
                frozen_manifest["models"]["granite"],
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
                raise PairedTrainingError("Granite runtime identity changed")
            model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            if model_reference is None:
                model_reference = model_before
                write(run / "model-before.json", model_before)
            elif model_before != model_reference:
                raise PairedTrainingError("Granite model reset changed between arms")
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config,
                    mods["resource_guard"],
                    torch,
                    f"arm-{arm_index}-target-model-loaded",
                ),
            )
            base_class = mods["selected_layer_training"].mapped_adapter_class(
                mods["mesh_adapter"].PositionAwareAdapter, "primary_monotone", torch
            )
            adapter_class = (
                gated_adapter_class(base_class, torch, mods["exact_zero_gate"])
                if arm == "two_source_scalar_gate_pure_kl"
                else base_class
            )
            adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
            checkpoint = load_checkpoint_same_fd(
                initialized_path, initialized_stat, torch
            )
            if (
                checkpoint.get("label") != "initialized-primary-monotone"
                or checkpoint.get("step") != 0
                or checkpoint.get("mapping_values") != config["primary_mapping"]
            ):
                raise PairedTrainingError("map-specific initialized checkpoint changed")
            adapter.load_state_dict(checkpoint["state_dict"], strict=True)
            checkpoint = None
            adapter.to("cuda:0", dtype=torch.float32)
            if (
                mods["fit_probe"]._manifest(torch, roster, adapter)
                != inputs["initialized_manifest"]
            ):
                raise PairedTrainingError("initialized adapter manifest changed")
            if arm == "two_source_scalar_gate_pure_kl":
                adapter.install_gate(inputs["secondary_mapping"])
            optimizer = mods["train_core"].build_optimizer(adapter, torch)
            if optimizer.state:
                raise PairedTrainingError("fresh AdamW did not start empty")
            updates_path = arm_dir / "updates.jsonl"
            started = time.perf_counter()
            alpha_norms: list[float] = []
            alpha_digests: list[str] = []
            for schedule_row in inputs["schedule"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("paired training inner deadline exceeded")
                case_id = schedule_row["case_id"]
                source_payload = source = plan = None
                try:
                    case = inputs["indexed"][case_id]
                    source_payload = load_source(source_rows[case_id], torch)
                    rendered = mods["fit_probe"]._render(
                        runtime, case, mods["mesh_rendering"]
                    )
                    source = source_payload["source"].to("cuda:0")
                    plan = mods["mesh_rendering"].alignment_plan(
                        source_payload["source_geometry"],
                        rendered["geometry"],
                        device="cuda:0",
                    )
                    measured = mods["train_core"].train_step(
                        runtime,
                        adapter,
                        source,
                        plan,
                        rendered,
                        optimizer,
                        torch,
                        "pure_kl",
                    )
                    alpha = getattr(adapter, "alpha", None)
                    if alpha is not None:
                        values = alpha.detach().float().cpu().tolist()
                        norm = float(
                            torch.linalg.vector_norm(alpha.detach().float()).item()
                        )
                        if not __import__("math").isfinite(norm) or norm <= 0:
                            raise PairedTrainingError("treatment alpha update changed")
                        alpha_norms.append(norm)
                        alpha_digests.append(canonical(values))
                    append(
                        resources,
                        mods["fit_probe"].resource_row(
                            config,
                            mods["resource_guard"],
                            torch,
                            f"arm-{arm_index}-update-{schedule_row['step']}-before-barrier",
                        ),
                    )
                    append(
                        updates_path,
                        {
                            **schedule_row,
                            **measured,
                            "arm": arm,
                            "alpha_parameter_norm": alpha_norms[-1]
                            if alpha_norms
                            else None,
                            "alpha_parameter_sha256": alpha_digests[-1]
                            if alpha_digests
                            else None,
                            **FLAGS,
                        },
                    )
                    if schedule_row["step"] == 1:
                        write(
                            arm_dir / "optimizer-state-after-first-update.json",
                            optimizer_state_proof(optimizer, adapter, torch, 1),
                        )
                finally:
                    source_payload = source = plan = None
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            if arm.endswith("scalar_gate_pure_kl") and len(alpha_norms) != UPDATES:
                raise PairedTrainingError("alpha update evidence changed")
            final_optimizer = write(
                arm_dir / "optimizer-state-final.json",
                optimizer_state_proof(optimizer, adapter, torch, UPDATES),
            )
            optimizer.zero_grad(set_to_none=True)
            optimizer = None
            adapter.eval().requires_grad_(False)
            endpoint = save_endpoint(adapter, arm_dir, arm, config, roster, torch)
            endpoint_metadata = binding(arm_dir / f"adapter-endpoint-{arm}-02048.json")
            endpoint_change = write(
                arm_dir / "endpoint-change-proof.json",
                paired_endpoint_change_proof(
                    inputs["initialized_manifest"], endpoint["adapter_manifest"], arm
                ),
            )
            summary = write(
                arm_dir / "summary.json",
                {
                    "schema": "olmo-granite-two-source-gate-paired-training-arm-summary/v1",
                    "arm": arm,
                    "updates": UPDATES,
                    "cases": UPDATES,
                    "epochs": 1,
                    "objective": "pure_kl",
                    "schedule_sha256": canonical(inputs["schedule"]),
                    "updates_file": binding(updates_path),
                    "training_seconds": time.perf_counter() - started,
                    "fresh_optimizer": True,
                    "seed_reset": SEED,
                    "alpha_parameter_observations": len(alpha_norms),
                    "alpha_parameter_norm_minimum": min(alpha_norms)
                    if alpha_norms
                    else None,
                    "alpha_parameter_norm_maximum": max(alpha_norms)
                    if alpha_norms
                    else None,
                    "alpha_final_sha256": alpha_digests[-1] if alpha_digests else None,
                    "normal_gradients_validated_by_train_core": True,
                    **FLAGS,
                },
            )
            frozen = write(
                arm_dir / "ENDPOINT-FROZEN.json",
                {
                    "schema": "olmo-granite-two-source-gate-paired-training-endpoint-frozen/v1",
                    "arm": arm,
                    "endpoint": endpoint_metadata,
                    "training_summary": summary,
                    "endpoint_change_proof": endpoint_change,
                    "final_optimizer_state": final_optimizer,
                    "updates": UPDATES,
                    "evaluation_observed": False,
                    **FLAGS,
                },
            )
            endpoints.append(endpoint_metadata)
            arms[arm] = {
                "summary": summary,
                "endpoint": endpoint_metadata,
                "endpoint_frozen": frozen,
                "endpoint_change_proof": endpoint_change,
                "optimizer_state_final": final_optimizer,
                "optimizer_state_after_first_update": binding(
                    arm_dir / "optimizer-state-after-first-update.json"
                ),
            }
            if (
                stat_identity(initialized_path) != initialized_stat
                or stat_identity(seeded_path) != seeded_stat
            ):
                raise PairedTrainingError("historical checkpoint identity changed")
            after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            if after != model_reference:
                raise PairedTrainingError(
                    "Granite model changed during paired training"
                )
        finally:
            optimizer = None
            if adapter is not None:
                try:
                    adapter.to("cpu")
                except BaseException:
                    pass
            adapter = None
            gc.collect()
            if runtime is not None:
                cleanup = mods["fit_probe"]._cleanup(
                    torch, roster, runtime, run / f"cleanup-{arm}.json"
                )
                if cleanup.get("strict_zero") is not True:
                    raise PairedTrainingError("strict-zero cleanup failed")
                strict_cleanups += 1
                runtime = None
        if strict_cleanups != arm_index:
            raise PairedTrainingError("strict-zero arm boundary changed")

    append(
        resources,
        mods["fit_probe"].resource_row(
            config, mods["resource_guard"], torch, "completed"
        ),
    )
    write(run / "model-after.json", model_reference)
    identity = write(
        training_root / "initialized-checkpoint-identity.json",
        {
            "schema": "olmo-granite-two-source-gate-paired-checkpoint-identity/v1",
            "initialized": initialized_stat,
            "seeded_control": seeded_stat,
            "arms": list(arms),
            "unchanged": True,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "arm_order": config["training"]["arms"],
        "arms": arms,
        "endpoints": endpoints,
        "initialized_checkpoint_identity": identity,
        "resources": binding(resources),
        "model_before": binding(run / "model-before.json"),
        "model_after": binding(run / "model-after.json"),
        "cleanups": {arm: binding(run / f"cleanup-{arm}.json") for arm in arms},
        "strict_zero_each_arm": strict_cleanups == 2,
        "updates_per_arm": UPDATES,
        "total_updates": 2 * UPDATES,
        "training_performed": True,
        "evaluation_performed": False,
        "source_capture_reused": True,
        "fresh_optimizer_each_arm": True,
        "dev_tensor_values_loaded": 0,
        **FLAGS,
    }
    result_binding = write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-two-source-gate-paired-training-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    raw_config = read_config_snapshot(config_path, claimed)
    config = json.loads(raw_config)
    validated = validate_config(config, config_path, claimed, raw_config)
    for record in validated["source_records"].values():
        path = Path(str(record["file"]["path"]))
        if stat_identity(path) != record.get("stat_identity"):
            raise PairedTrainingError("TRAIN source stat changed")
    imported = sorted(load_helpers(config, validated["snapshots"]))
    import torch

    if torch.cuda.is_initialized():
        raise PairedTrainingError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-two-source-gate-paired-training-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": sorted(imported),
        "torch_imported": True,
        "arms_verified": 2,
        "total_updates_planned": 4096,
        "unique_source_files_statted": len(validated["source_records"]),
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {item: signal.getsignal(item) for item in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise PairedTrainingError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(
            json.dumps(validate_only(args.config, args.config_sha256), sort_keys=True)
        )
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        target = args.output / "FAILED.json"
        if args.output.is_dir() and not target.exists():
            try:
                write(
                    target,
                    {
                        "schema": "olmo-granite-two-source-gate-paired-training-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": args.config_sha256,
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
