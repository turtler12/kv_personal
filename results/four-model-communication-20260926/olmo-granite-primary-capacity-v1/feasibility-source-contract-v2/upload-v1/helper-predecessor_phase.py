"""Four isolated steady-state feasibility probes for the two-source gate study."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "olmo-granite-two-source-gate-feasibility-allocator42-config/v1"
RESULT_SCHEMA = "olmo-granite-two-source-gate-feasibility-allocator42-result/v1"
UPDATES = 2048
SCHEDULE_SHA256 = "ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65"
TIMEOUT = 900
INNER_TIMEOUT = 780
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
    "probes",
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
}
RESOURCE_STAGE_SUFFIXES = (
    "target-model-loaded",
    "initializer-loaded",
    "first-step-complete",
    "moments-resident-pass-complete",
)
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


class FeasibilityPhaseError(RuntimeError):
    pass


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
        raise FeasibilityPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise FeasibilityPhaseError(f"bound input changed: {path}")
    return path


def read_bound(value: Any) -> tuple[Path, bytes]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise FeasibilityPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute():
        raise FeasibilityPhaseError(f"bound input changed: {path}")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise FeasibilityPhaseError(f"bound input changed: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise FeasibilityPhaseError(f"bound input changed: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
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
            raise FeasibilityPhaseError(f"bound input changed: {path}")
    finally:
        os.close(descriptor)
    return path, raw


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise FeasibilityPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
    ):
        raise FeasibilityPhaseError(f"bound file identity changed: {path}")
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


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FeasibilityPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_module_bytes(name: str, path: Path, raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise FeasibilityPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def snapshot_bit_preservation_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    raw_inputs: dict[str, bytes] = {}
    paths: dict[str, Path] = {}
    for key, expected_sha256 in BIT_PRESERVATION_SHA256.items():
        record = (
            config["original_exact_zero_gate"]
            if key == "original_exact_zero_gate"
            else config[key]
        )
        if not isinstance(record, Mapping) or record.get("sha256") != expected_sha256:
            raise FeasibilityPhaseError("pinned bit-preservation input changed")
        paths[key], raw_inputs[key] = read_bound(record)
    return {
        "approval": json.loads(raw_inputs["bit_preservation_approval"]),
        "acceptance": json.loads(
            raw_inputs["bit_preservation_diagnostic_acceptance"]
        ),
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


def snapshot_recompute_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    raw_inputs: dict[str, bytes] = {}
    paths: dict[str, Path] = {}
    for key, expected_sha256 in RECOMPUTE_SHA256.items():
        record = config["helpers"]["exact_zero_gate"] if key == "exact_zero_gate" else config[key]
        if not isinstance(record, Mapping) or record.get("sha256") != expected_sha256:
            raise FeasibilityPhaseError("pinned recompute input changed")
        paths[key], raw_inputs[key] = read_bound(record)
    approval = json.loads(raw_inputs["memory_approval"])
    failure = json.loads(raw_inputs["memory_failure"])
    if (
        approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-recompute-plan-review/v1"
        or approval.get("verdict")
        != "APPROVE_FIXED_FOUR_PROBE_RECOMPUTE_FEASIBILITY"
        or approval.get("approved") is not True
        or approval.get("scope")
        != "Original four isolated feasibility probes only, eight forward/backward passes and four disposable updates; no paired training or qualification."
        or not same_content_binding(approval.get("amendment"), config["memory_amendment"])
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
        raise FeasibilityPhaseError("approved recompute lineage changed")
    return {
        "exact_zero_gate": load_module_bytes(
            "two_source_gate_recompute_exact_zero_gate",
            paths["exact_zero_gate"],
            raw_inputs["exact_zero_gate"],
        )
    }


def snapshot_allocator42_inputs(config: Mapping[str, Any]) -> None:
    raw_inputs: dict[str, bytes] = {}
    for key, expected_sha256 in ALLOCATOR42_SHA256.items():
        record = config[key]
        if not isinstance(record, Mapping) or record.get("sha256") != expected_sha256:
            raise FeasibilityPhaseError("pinned allocator42 input changed")
        _, raw_inputs[key] = read_bound(record)
    approval = json.loads(raw_inputs["allocator_approval"])
    failure = json.loads(raw_inputs["allocator_failure"])
    raw_failure = json.loads(raw_inputs["allocator_raw_failure"])
    if (
        approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-plan-review/v1"
        or approval.get("verdict")
        != "APPROVE_FIXED_FOUR_PROBE_ALLOCATOR42_FEASIBILITY"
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
        raise FeasibilityPhaseError("approved allocator42 lineage changed")


def load_helpers(config: Mapping[str, Any], exact_zero_gate: Any) -> dict[str, Any]:
    paths = {
        name: check(config["helpers"][name])
        for name in HELPER_IMPORT_ORDER
        if name != "exact_zero_gate"
    }
    for parent in reversed(
        list(dict.fromkeys(str(path.parent) for path in paths.values()))
    ):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules: dict[str, Any] = {}
    for name in HELPER_IMPORT_ORDER:
        if name == "exact_zero_gate":
            modules[name] = exact_zero_gate
            continue
        modules[name] = load_module(name, paths[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise FeasibilityPhaseError(
                f"helper import resolved outside binding: {name}"
            )
    return modules


def schedule(training_order: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if len(training_order) != UPDATES:
        raise FeasibilityPhaseError("TRAIN order must contain exactly 2048 cases")
    rows = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(training_order, 1)
    ]
    if len({row["case_id"] for row in rows}) != UPDATES:
        raise FeasibilityPhaseError("TRAIN schedule must contain 2048 unique cases")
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
    ):
        raise FeasibilityPhaseError("accepted TRAIN schedule or optimizer changed")


def validate_prospective_timeouts(
    config: Mapping[str, Any], prospective: Mapping[str, Any]
) -> None:
    feasibility = prospective.get("feasibility_before_training_approval", {})
    if config.get("timeout_seconds") != feasibility.get(
        "outer_timeout_seconds"
    ) or config.get("inner_timeout_seconds") != feasibility.get(
        "inner_timeout_seconds"
    ):
        raise FeasibilityPhaseError("prospective feasibility timeout bounds changed")


def validate_bit_preservation_lineage(
    config: Mapping[str, Any], approval: Mapping[str, Any], acceptance: Mapping[str, Any],
    result: Mapping[str, Any], closure: Mapping[str, Any],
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
        or closure.get("verdict")
        != "PASS_ALPHA_ZERO_BIT_PRESERVING_PHYSICAL_CLOSURE"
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
        raise FeasibilityPhaseError("accepted bit-preservation lineage changed")


def validate_file_inventory(config: Mapping[str, Any]) -> None:
    metadata = [
        *(value for key, value in config["helpers"].items() if key != "exact_zero_gate"),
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
            )
        ),
    ]
    for record in metadata:
        check(record)
    stat_check(config["initialized_checkpoint"])
    stat_check(config["seeded_control_checkpoint"])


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
        raise FeasibilityPhaseError("map-specific initializer report changed")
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
        raise FeasibilityPhaseError("mapping-matched seeded control proof changed")
    for label, record in (
        ("initializer report", report),
        ("seeded control proof", proof),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise FeasibilityPhaseError(f"{label} {key} changed")


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, expected in FLAGS.items():
        if record.get(key) is not expected:
            raise FeasibilityPhaseError(f"{label} {key} changed")


def finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def valid_memory_snapshot(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value)
        == {
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        }
        and all(type(item) is int and item >= 0 for item in value.values())
    )


def validate_gradient_norm(value: float, *, require_nonzero: bool, label: str) -> None:
    if not math.isfinite(value) or (require_nonzero and value <= 0) or value < 0:
        raise FeasibilityPhaseError(f"{label} gradient norm changed")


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
        raise FeasibilityPhaseError("calibration score matrix changed")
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
        raise FeasibilityPhaseError("accepted source physical inventory changed")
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
            raise FeasibilityPhaseError("probe source physical identity changed")


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise FeasibilityPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
        or config.get("training")
        != {
            "updates": 2048,
            "epochs": 1,
            "cases": 2048,
            "objective": "pure_kl",
            "scored_tokens": 64,
        }
        or config.get("tensor_budget")
        != {
            "endpoint_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        }
    ):
        raise FeasibilityPhaseError("fixed feasibility contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
    }:
        raise FeasibilityPhaseError("helper/code inventory changed")
    validate_file_inventory(config)
    predecessor = check(config["predecessor_config"])
    if (
        sha256(predecessor)
        != "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d"
    ):
        raise FeasibilityPhaseError("accepted pure-KL predecessor changed")
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise FeasibilityPhaseError("active driver is not bound")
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
        raise FeasibilityPhaseError("H100 resource contract changed")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/feasibility-allocator42-v1/attempt-v1"
    ):
        raise FeasibilityPhaseError("feasibility output root changed")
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
        raise FeasibilityPhaseError("model contract changed")

    data = json.loads(check(config["data"]).read_text())
    training_cases, order = data.get("training_cases"), data.get("training_order")
    if (
        not isinstance(training_cases, list)
        or not isinstance(order, list)
        or len(training_cases) != UPDATES
    ):
        raise FeasibilityPhaseError("route TRAIN inventory changed")
    rows = schedule(order)
    indexed = {str(row["id"]): row for row in training_cases}
    prospective = json.loads(check(config["prospective_inputs"]).read_text())
    validate_fixed_schedule(rows, prospective, config["source_manifest"], config)
    validate_prospective_timeouts(config, prospective)
    if (
        len(indexed) != UPDATES
        or {row["case_id"] for row in rows} != set(indexed)
        or data.get("training_order_sha256") != canonical(order)
    ):
        raise FeasibilityPhaseError("route TRAIN schedule changed")

    capture = json.loads(check(config["capture_result"]).read_text())
    physical = json.loads(check(config["capture_physical_closure"]).read_text())
    manifest = json.loads(check(config["source_manifest"]).read_text())
    acceptance = json.loads(check(config["capture_acceptance"]).read_text())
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
        raise FeasibilityPhaseError("accepted source capture lineage changed")

    primary = config.get("primary_mapping")
    if (
        not isinstance(primary, list)
        or len(primary) != 40
        or canonical(primary)
        != "66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5"
    ):
        raise FeasibilityPhaseError("primary mapping changed")
    calibration = json.loads(check(config["calibration_result"]).read_text())
    secondary = replay_secondary(calibration.get("selection_score_matrix"), primary)
    if (
        secondary != config.get("secondary_mapping")
        or canonical(secondary)
        != "bbba55a56e22905dc2ff25f22b3044569feb68accf98d88e542a698edb6c2230"
    ):
        raise FeasibilityPhaseError("secondary mapping replay changed")

    amendment = json.loads(check(config["feasibility_resource_amendment"]).read_text())
    review = json.loads(
        check(config["feasibility_resource_amendment_review"]).read_text()
    )
    probes = config.get("probes")
    if (
        not isinstance(probes, list)
        or amendment.get("schema")
        != "olmo-granite-two-source-gate-feasibility-resource-amendment/v1"
        or amendment.get("phase_totals")
        != {
            "isolated_probes": 4,
            "forward_backward_passes": 8,
            "optimizer_steps": 4,
            "endpoints_written": 0,
        }
        or probes != amendment.get("probe_sequence")
        or review.get("schema")
        != "olmo-granite-two-source-gate-feasibility-resource-amendment-review/v1"
        or review.get("verdict")
        != "APPROVE_STEADY_STATE_FEASIBILITY_RESOURCE_AMENDMENT"
        or review.get("approved") is not True
        or not same_content_binding(
            review.get("amendment"), config["feasibility_resource_amendment"]
        )
    ):
        raise FeasibilityPhaseError("feasibility amendment changed")
    fresh = json.loads(check(config["fresh_dev_acceptance"]).read_text())
    fresh_cases = json.loads(check(config["fresh_dev_cases"]).read_text())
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
        raise FeasibilityPhaseError("fresh DEV acceptance changed")
    plan_review = json.loads(check(config["plan_approval"]).read_text())
    if (
        plan_review.get("schema") != "olmo-granite-two-source-gate-plan-review/v1"
        or plan_review.get("verdict") != "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
        or plan_review.get("approved") is not True
        or not same_content_binding(plan_review.get("plan"), config["plan"])
        or not same_content_binding(
            plan_review.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise FeasibilityPhaseError("plan approval changed")

    bit_inputs = snapshot_bit_preservation_inputs(config)
    validate_bit_preservation_lineage(
        config,
        bit_inputs["approval"],
        bit_inputs["acceptance"],
        bit_inputs["result"],
        bit_inputs["closure"],
    )
    recompute_inputs = snapshot_recompute_inputs(config)
    snapshot_allocator42_inputs(config)

    init_acceptance = json.loads(check(config["initialization_acceptance"]).read_text())
    init_result = json.loads(check(config["initialization_result"]).read_text())
    init_physical = json.loads(
        check(config["initialization_physical_closure"]).read_text()
    )
    metadata = json.loads(check(config["initialized_checkpoint_metadata"]).read_text())
    control_metadata = json.loads(check(config["seeded_control_metadata"]).read_text())
    initialized_manifest = json.loads(
        check(config["initialized_adapter_manifest"]).read_text()
    )
    initialization_report = json.loads(check(init_result["report"]).read_text())
    seeded_control_proof = json.loads(check(config["seeded_control_proof"]).read_text())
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
        raise FeasibilityPhaseError("initializer lineage changed")
    validate_initialization_lineage(
        init_result,
        initialization_report,
        seeded_control_proof,
        initialized_manifest,
        config,
    )
    identities = init_physical.get("new_checkpoint_identities")
    if not isinstance(identities, list) or len(identities) != 2:
        raise FeasibilityPhaseError("checkpoint identity inventory changed")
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
            raise FeasibilityPhaseError("checkpoint physical identity changed")

    probe_ids = [str(row["case_id"]) for row in probes]
    unique_ids = set(probe_ids)
    if len(probes) != 4 or len(unique_ids) != 2 or not unique_ids <= set(indexed):
        raise FeasibilityPhaseError("probe cases changed")
    records = [
        row for row in manifest["records"] if str(row.get("case_id")) in unique_ids
    ]
    if len(records) != 2 or {str(row.get("case_id")) for row in records} != unique_ids:
        raise FeasibilityPhaseError("probe source inventory changed")
    validate_source_physical_records(records, physical)
    for record in records:
        source_path = Path(str(record["file"]["path"]))
        if (
            not source_path.is_absolute()
            or source_path.is_symlink()
            or not source_path.is_file()
            or stat_identity(source_path) != record.get("stat_identity")
        ):
            raise FeasibilityPhaseError("probe source current stat changed")
    for label, record in (
        ("capture", acceptance),
        ("capture physical", physical),
        ("initializer", init_acceptance),
        ("initializer physical", init_physical),
        ("fresh DEV", fresh),
        ("plan", plan_review),
        ("amendment review", review),
    ):
        _false(record, label)
    return {
        "indexed": indexed,
        "source_records": {str(row["case_id"]): row for row in records},
        "checkpoint_identities": checkpoint_identities,
        "initialized_manifest": initialized_manifest,
        "secondary_mapping": secondary,
        "probes": probes,
        "exact_zero_gate": recompute_inputs["exact_zero_gate"],
    }


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    file_record = record.get("file")
    if not isinstance(file_record, Mapping):
        raise FeasibilityPhaseError("source capture file binding missing")
    path = Path(str(file_record.get("path")))
    stat_result = path.stat()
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
        raise FeasibilityPhaseError("source capture physical identity changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if stat_identity(path) != record.get("stat_identity"):
        raise FeasibilityPhaseError("source capture changed during load")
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
        raise FeasibilityPhaseError("source capture payload changed")
    return payload


def load_initialized_checkpoint(
    path: Path,
    accepted_stat: Mapping[str, Any],
    primary_mapping: Sequence[int],
    torch: Any,
) -> Mapping[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if stat_identity(path) != accepted_stat:
        raise FeasibilityPhaseError("initialized checkpoint changed during load")
    if (
        checkpoint.get("label") != "initialized-primary-monotone"
        or checkpoint.get("step") != 0
        or checkpoint.get("mapping") != "primary_monotone"
        or checkpoint.get("mapping_values") != primary_mapping
        or not isinstance(checkpoint.get("state_dict"), Mapping)
    ):
        raise FeasibilityPhaseError("map-specific initialized checkpoint changed")
    return checkpoint


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)
    if any(output.iterdir()):
        raise FeasibilityPhaseError("launcher must provide one new empty run directory")


def optimizer_state_proof(
    optimizer: Any, adapter: Any, torch: Any, expected_step: int
) -> dict[str, Any]:
    parameters = dict(adapter.named_parameters())
    state = optimizer.state
    if set(state) != set(parameters.values()):
        raise FeasibilityPhaseError(
            "AdamW state did not materialize for every parameter"
        )
    rows = []
    for name, parameter in parameters.items():
        item = state[parameter]
        if set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise FeasibilityPhaseError("AdamW state fields changed")
        if tuple(item["exp_avg"].shape) != tuple(parameter.shape) or tuple(
            item["exp_avg_sq"].shape
        ) != tuple(parameter.shape):
            raise FeasibilityPhaseError("AdamW state shape changed")
        if any(
            not bool(torch.isfinite(item[key]).all())
            for key in ("step", "exp_avg", "exp_avg_sq")
        ):
            raise FeasibilityPhaseError("AdamW state is nonfinite")
        if not bool((item["exp_avg_sq"] >= 0).all()):
            raise FeasibilityPhaseError("AdamW second moment is negative")
        step = float(item["step"].item())
        if step != expected_step:
            raise FeasibilityPhaseError("AdamW state step changed")
        rows.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "step": step,
                "exp_avg_present": True,
                "exp_avg_sq_present": True,
                "exp_avg_finite": True,
                "exp_avg_sq_finite": True,
                "exp_avg_sq_nonnegative": True,
                "exp_avg_dtype": str(item["exp_avg"].dtype),
                "exp_avg_sq_dtype": str(item["exp_avg_sq"].dtype),
                "exp_avg_device": str(item["exp_avg"].device),
                "exp_avg_sq_device": str(item["exp_avg_sq"].device),
                "exp_avg_data_ptr": int(item["exp_avg"].data_ptr()),
                "exp_avg_sq_data_ptr": int(item["exp_avg_sq"].data_ptr()),
                "exp_avg_version": int(item["exp_avg"]._version),
                "exp_avg_sq_version": int(item["exp_avg_sq"]._version),
            }
        )
    return {
        "schema": "olmo-granite-two-source-gate-feasibility-optimizer-state/v1",
        "parameters": len(rows),
        "expected_step": expected_step,
        "fully_initialized": True,
        "rows": rows,
        **FLAGS,
    }


def tensor_digest(value: Any, torch: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + tensor.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def cache_digest(cache: Any, architectures: Any, torch: Any) -> str:
    return canonical(
        [
            tensor_digest(tensor, torch)
            for pair in architectures.cache_pairs(cache)
            for tensor in pair
        ]
    )


def memory_snapshot(torch: Any) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def nvidia_smi_sample(config: Mapping[str, Any]) -> dict[str, Any]:
    gpu_rows = list(
        csv.reader(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).splitlines(),
            skipinitialspace=True,
        )
    )
    matching = [row for row in gpu_rows if row and row[0] == config["cuda"]["gpu_uuid"]]
    if len(matching) != 1 or len(matching[0]) != 3:
        raise FeasibilityPhaseError("pre-cap GPU sample changed")
    gpu = {
        "uuid": matching[0][0],
        "free_bytes": int(matching[0][1]) << 20,
        "total_bytes": int(matching[0][2]) << 20,
    }
    app_rows = csv.reader(
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines(),
        skipinitialspace=True,
    )
    processes = [
        {"pid": int(row[1]), "used_bytes": int(row[2]) << 20}
        for row in app_rows
        if row and row[0] == config["cuda"]["gpu_uuid"] and len(row) == 3
    ]
    if len({row["pid"] for row in processes}) != len(processes):
        raise FeasibilityPhaseError("pre-cap GPU process sample changed")
    own = [row["used_bytes"] for row in processes if row["pid"] == os.getpid()]
    if len(own) != 1:
        raise FeasibilityPhaseError("pre-cap process sample changed")
    return {"gpu": gpu, "processes": processes, "own_bytes": own[0]}


def load_adapter_initializer_on_cuda(
    adapter: Any, state: Mapping[str, Any], expected: Mapping[str, Any],
    torch: Any, roster: Any, fit_probe: Any,
) -> None:
    """Verify the unchanged initializer in its accepted CUDA execution domain."""
    adapter.load_state_dict(state, strict=True)
    adapter.to("cuda:0", dtype=torch.float32)
    if fit_probe._manifest(torch, roster, adapter) != expected:
        raise FeasibilityPhaseError("strict initialized adapter load changed")


def gated_adapter_class(base: Any, torch: Any, exact_zero_gate: Any) -> Any:
    class TwoSourceScalarGateAdapter(base):
        def install_gate(self, secondary: Sequence[int]) -> None:
            if hasattr(self, "alpha") or len(secondary) != 40:
                raise FeasibilityPhaseError("gate installation changed")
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
                raise FeasibilityPhaseError(
                    "bit-preserving frozen-source/gate geometry changed"
                )
            gated = exact_zero_gate.exact_zero_blend(
                source, self.selected, self.secondary_selected, self.alpha, layer_dim=0
            )
            anchor = source[:1].expand(len(self.selected), -1, -1)
            return torch.cat((gated, anchor), -1)

    return TwoSourceScalarGateAdapter


def _set_forward(runtime: Any, purpose: str, prefix_tokens: int) -> None:
    runtime.trace.clear()
    runtime._native_prefix_length = prefix_tokens
    runtime._forward_purpose = purpose


def _clear_forward(runtime: Any) -> None:
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None


def forward_backward_pass(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
    *,
    collect_identity: bool,
) -> dict[str, Any]:
    scoring, architectures = mods["continuation_scoring"], mods["mesh_architectures"]
    prefix = list(rendered["prefix_ids"])
    continuation = list(rendered["continuation_ids"])
    targets = list(rendered["target_ids"])
    if (
        not prefix
        or len(continuation) != 65
        or continuation[1:] != targets
        or len(targets) != 64
    ):
        raise FeasibilityPhaseError("natural continuation contract changed")
    if source.requires_grad or not bool(torch.isfinite(source).all()):
        raise FeasibilityPhaseError("source must remain frozen and finite")
    if runtime.model.training or any(
        p.requires_grad for p in runtime.model.parameters()
    ):
        raise FeasibilityPhaseError("recipient model must remain frozen")
    runtime.model.zero_grad(set_to_none=True)
    _set_forward(runtime, "two_source_gate_feasibility_teacher", len(prefix))
    try:
        with torch.no_grad():
            teacher = runtime.model(
                input_ids=runtime.ids(prefix + continuation[:-1]),
                use_cache=True,
                logits_to_keep=64,
            )
    finally:
        _clear_forward(runtime)
    teacher_trace = list(runtime.trace)
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose="two_source_gate_feasibility_teacher",
    )
    teacher_logits = teacher.logits[:, -64:].detach().float()
    del teacher

    identity: dict[str, str] = {}
    features = adapter.features(source)
    if collect_identity:
        identity["feature"] = tensor_digest(features, torch)
    normalized = (features.float() - adapter.x_mean) / adapter.x_scale
    del features
    if collect_identity:
        identity["normalized_feature"] = tensor_digest(normalized, torch)
    encoded = torch.bmm(normalized, adapter.encoder)
    del normalized
    if collect_identity:
        identity["encoded_latent"] = tensor_digest(encoded, torch)
    aligned = adapter.align_latent(encoded, plan)
    del encoded
    if collect_identity:
        identity["aligned_latent"] = tensor_digest(aligned, torch)
    decoded = adapter.decode(aligned)
    del aligned
    if collect_identity:
        identity["decoded_content"] = tensor_digest(decoded, torch)
    mapped_cache = architectures.content_to_cache(decoded, runtime.model)
    del decoded
    if collect_identity:
        identity["mapped_cache"] = cache_digest(mapped_cache, architectures, torch)
    _set_forward(runtime, "two_source_gate_feasibility_mapped", 0)
    try:
        mapped = runtime.model(
            input_ids=runtime.ids(continuation[:-1]),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=64,
        )
    finally:
        _clear_forward(runtime)
    mapped_trace = list(runtime.trace)
    mapped_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose="two_source_gate_feasibility_mapped",
    )
    logits = mapped.logits[:, -64:].float()
    labels = runtime.ids(targets)
    kl = (
        torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        )
        / 64
    )
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )
    if (
        not kl.requires_grad
        or not bool(torch.isfinite(kl))
        or not bool(torch.isfinite(nll))
    ):
        raise FeasibilityPhaseError("pure-KL feasibility loss changed")
    if collect_identity:
        identity.update(
            {
                "logits": tensor_digest(logits, torch),
                "kl": canonical(float(kl.detach().cpu().item())),
                "nll": canonical(float(nll.detach().cpu().item())),
            }
        )
    kl.backward()
    if source.grad is not None or any(
        p.grad is not None for p in runtime.model.parameters()
    ):
        raise FeasibilityPhaseError("frozen source or recipient received gradients")
    gradients: dict[str, str] = {}
    gradient_names: set[str] = set()
    normal_gradient_squared_norm = 0.0
    for name, parameter in adapter.named_parameters():
        if name == "alpha" or parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise FeasibilityPhaseError("normal parameter gradient is nonfinite")
        gradient_names.add(name)
        if collect_identity:
            gradients[name] = tensor_digest(parameter.grad, torch)
        normal_gradient_squared_norm += float(
            torch.sum(parameter.grad.detach().float().square()).cpu().item()
        )
    normal_names = {name for name, _ in adapter.named_parameters() if name != "alpha"}
    if gradient_names != normal_names:
        raise FeasibilityPhaseError("normal parameter gradients are incomplete")
    normal_gradient_norm = math.sqrt(normal_gradient_squared_norm)
    validate_gradient_norm(
        normal_gradient_norm,
        require_nonzero=collect_identity,
        label="normal parameter",
    )
    alpha = getattr(adapter, "alpha", None)
    alpha_gradient = {"present": False, "finite": True, "norm": 0.0}
    if alpha is not None:
        if alpha.grad is None or not bool(torch.isfinite(alpha.grad).all()):
            raise FeasibilityPhaseError("alpha gradient is absent or nonfinite")
        norm = float(torch.linalg.vector_norm(alpha.grad.detach().float()).item())
        validate_gradient_norm(norm, require_nonzero=collect_identity, label="alpha")
        alpha_gradient = {"present": True, "finite": True, "norm": norm}
    return {
        "identity_digests": identity,
        "normal_gradient_digests": gradients,
        "normal_gradient_norm": normal_gradient_norm,
        "alpha_gradient": alpha_gradient,
        "loss": float(kl.detach().cpu().item()),
        "nll": float(nll.detach().cpu().item()),
        "teacher_trace": teacher_trace,
        "teacher_proof": teacher_proof,
        "mapped_trace": mapped_trace,
        "mapped_proof": mapped_proof,
    }


def parameter_versions(adapter: Any) -> dict[str, int]:
    return {name: int(value._version) for name, value in adapter.named_parameters()}


def resource_stage(probe: int, suffix: str) -> str:
    if probe not in range(1, 5) or suffix not in RESOURCE_STAGE_SUFFIXES:
        raise FeasibilityPhaseError("resource stage changed")
    return f"probe-{probe}-{suffix}"


def validate_probe_receipt(
    value: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    expected_keys = {
        "probe",
        "arm",
        "extreme",
        "training_step",
        "case_id",
        "olmo2_prefix_tokens",
        "granite_prefix_tokens",
    }
    required = expected_keys | {
        "schema",
        "source_stat",
        "initialized_checkpoint_stat",
        "seeded_control_checkpoint_stat",
        "secondary_mapping_sha256",
        "first_pass",
        "moments_resident_pass",
        "optimizer_state",
        "source_only",
        "recipient_frozen",
        "source_frozen",
        *FLAGS,
    }
    if (
        set(expected) != expected_keys
        or set(value) != required
        or any(value.get(key) != expected[key] for key in expected_keys)
        or value.get("schema") != "olmo-granite-two-source-gate-feasibility-probe/v1"
        or value.get("source_only") is not True
        or value.get("recipient_frozen") is not True
        or value.get("source_frozen") is not True
        or not isinstance(value.get("secondary_mapping_sha256"), str)
        or len(value["secondary_mapping_sha256"]) != 64
    ):
        raise FeasibilityPhaseError("probe receipt identity changed")
    _false(value, "probe receipt")
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if any(
        not isinstance(value.get(key), Mapping) or set(value[key]) != stat_keys
        for key in (
            "source_stat",
            "initialized_checkpoint_stat",
            "seeded_control_checkpoint_stat",
        )
    ):
        raise FeasibilityPhaseError("probe stat receipt changed")
    first = value.get("first_pass")
    first_keys = {
        "schema",
        "identity_digests",
        "normal_gradient_digests",
        "normal_gradient_norm",
        "alpha_gradient",
        "loss",
        "nll",
        "teacher_trace",
        "teacher_proof",
        "mapped_trace",
        "mapped_proof",
        "identity_matches_control",
        "normal_gradients_match_control",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_applied",
        "forward_backward_passes",
        "optimizer_steps",
        "peak_before_step",
    }
    if (
        not isinstance(first, Mapping)
        or set(first) != first_keys
        or first.get("schema")
        != "olmo-granite-two-source-gate-feasibility-first-pass/v1"
        or set(first.get("identity_digests", {}))
        != {
            "feature",
            "normalized_feature",
            "encoded_latent",
            "aligned_latent",
            "decoded_content",
            "mapped_cache",
            "logits",
            "kl",
            "nll",
        }
        or any(
            not isinstance(item, str) or len(item) != 64
            for item in first["identity_digests"].values()
        )
        or not isinstance(first.get("normal_gradient_digests"), Mapping)
        or not first["normal_gradient_digests"]
        or any(
            not isinstance(item, str) or len(item) != 64
            for item in first["normal_gradient_digests"].values()
        )
        or not all(
            finite_number(first.get(key))
            for key in ("normal_gradient_norm", "loss", "nll", "pre_clip_grad_norm")
        )
        or first["normal_gradient_norm"] <= 0
        or first.get("clip_norm") != 1.0
        or type(first.get("clip_applied")) is not bool
        or first.get("forward_backward_passes") != 1
        or first.get("optimizer_steps") != 1
        or first.get("identity_matches_control") is not True
        or first.get("normal_gradients_match_control") is not True
        or not valid_memory_snapshot(first.get("peak_before_step"))
        or not isinstance(first.get("teacher_trace"), list)
        or not first["teacher_trace"]
        or not isinstance(first.get("teacher_proof"), Mapping)
        or not isinstance(first.get("mapped_trace"), list)
        or not first["mapped_trace"]
        or not isinstance(first.get("mapped_proof"), Mapping)
    ):
        raise FeasibilityPhaseError("first-pass receipt changed")
    alpha = first.get("alpha_gradient")
    treatment = expected["arm"] == "two_source_scalar_gate_pure_kl"
    if (
        not isinstance(alpha, Mapping)
        or set(alpha) != {"present", "finite", "norm"}
        or alpha.get("present") is not treatment
        or alpha.get("finite") is not True
        or not finite_number(alpha.get("norm"))
        or (alpha["norm"] > 0) is not treatment
    ):
        raise FeasibilityPhaseError("alpha gradient receipt changed")
    moments = value.get("moments_resident_pass")
    if (
        not isinstance(moments, Mapping)
        or set(moments)
        != {
            "schema",
            "loss",
            "nll",
            "finite_gradients",
            "parameter_versions_unchanged",
            "optimizer_state_unchanged",
            "adamw_step",
            "forward_backward_passes",
            "optimizer_steps",
            "peak_with_moments",
        }
        or moments.get("schema")
        != "olmo-granite-two-source-gate-feasibility-moments-resident-pass/v1"
        or not finite_number(moments.get("loss"))
        or not finite_number(moments.get("nll"))
        or moments.get("finite_gradients") is not True
        or moments.get("parameter_versions_unchanged") is not True
        or moments.get("optimizer_state_unchanged") is not True
        or moments.get("adamw_step") != 1
        or moments.get("forward_backward_passes") != 1
        or moments.get("optimizer_steps") != 0
        or not valid_memory_snapshot(moments.get("peak_with_moments"))
    ):
        raise FeasibilityPhaseError("moments-resident receipt changed")
    optimizer = value.get("optimizer_state")
    if (
        not isinstance(optimizer, Mapping)
        or optimizer.get("schema")
        != "olmo-granite-two-source-gate-feasibility-optimizer-state/v1"
        or optimizer.get("fully_initialized") is not True
        or optimizer.get("expected_step") != 1
        or type(optimizer.get("parameters")) is not int
        or optimizer["parameters"] <= 0
        or not isinstance(optimizer.get("rows"), list)
        or len(optimizer["rows"]) != optimizer["parameters"]
    ):
        raise FeasibilityPhaseError("optimizer receipt changed")
    _false(optimizer, "optimizer receipt")
    optimizer_row_keys = {
        "name",
        "shape",
        "step",
        "exp_avg_present",
        "exp_avg_sq_present",
        "exp_avg_finite",
        "exp_avg_sq_finite",
        "exp_avg_sq_nonnegative",
        "exp_avg_dtype",
        "exp_avg_sq_dtype",
        "exp_avg_device",
        "exp_avg_sq_device",
        "exp_avg_data_ptr",
        "exp_avg_sq_data_ptr",
        "exp_avg_version",
        "exp_avg_sq_version",
    }
    names: set[str] = set()
    for row in optimizer["rows"]:
        if (
            not isinstance(row, Mapping)
            or set(row) != optimizer_row_keys
            or not isinstance(row.get("name"), str)
            or row["name"] in names
            or not isinstance(row.get("shape"), list)
            or row.get("step") != 1.0
            or any(
                row.get(key) is not True
                for key in (
                    "exp_avg_present",
                    "exp_avg_sq_present",
                    "exp_avg_finite",
                    "exp_avg_sq_finite",
                    "exp_avg_sq_nonnegative",
                )
            )
        ):
            raise FeasibilityPhaseError("optimizer state row changed")
        names.add(row["name"])


def validate_cleanup_receipt(value: Mapping[str, Any], probe: int) -> None:
    if probe not in range(1, 5) or value != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise FeasibilityPhaseError("per-probe strict-zero cleanup changed")


def validate_resource_receipts(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any], pid: int
) -> None:
    expected = [
        resource_stage(probe, suffix)
        for probe in range(1, 5)
        for suffix in RESOURCE_STAGE_SUFFIXES
    ]
    if [row.get("stage") for row in rows] != expected:
        raise FeasibilityPhaseError("resource stage order changed")
    cuda = config["cuda"]
    keys = {
        "stage",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    for row in rows:
        processes = row.get("processes")
        if (
            set(row) != keys
            or not isinstance(processes, list)
            or {item.get("pid") for item in processes} != {cuda["protected_pid"], pid}
            or row.get("own_bytes")
            != sum(
                item.get("used_bytes", 0)
                for item in processes
                if item.get("pid") == pid
            )
            or row.get("gpu", {}).get("uuid") != cuda["gpu_uuid"]
            or row.get("host_memory", {}).get("available_bytes", 0)
            < cuda["minimum_host_available_bytes"]
            or row.get("host_memory", {}).get(
                "process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1
            )
            > cuda["process_rss_ceiling_bytes"]
            or row.get("free_disk_bytes", 0) < cuda["disk_reserve_bytes"]
            or row.get("own_bytes", cuda["process_ceiling_bytes"] + 1)
            > cuda["process_ceiling_bytes"]
            or any(
                row.get(key, cuda["allocator_limit_bytes"] + 1)
                > cuda["allocator_limit_bytes"]
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
        ):
            raise FeasibilityPhaseError("resource cap or owner isolation changed")


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    if output != Path(str(config["output_root"])) / "run-v1":
        raise FeasibilityPhaseError("output path differs from frozen config")
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-two-source-gate-feasibility-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
            **FLAGS,
        },
    )
    mods = load_helpers(config, inputs["exact_zero_gate"])
    admission = mods["resource_guard"].resources(dict(config), admission=True)
    write(
        run / "admission.json",
        {
            "schema": "olmo-granite-two-source-gate-feasibility-admission/v1",
            **admission,
            **FLAGS,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise FeasibilityPhaseError("CUDA environment controls changed")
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
    runtime_controls = write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-two-source-gate-feasibility-runtime-controls/v1",
            "seed": SEED,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            **FLAGS,
        },
    )
    probes_dir, cleanups_dir = run / "probes", run / "cleanups"
    observations_dir = run / "pre-cap-observations"
    probes_dir.mkdir()
    cleanups_dir.mkdir()
    observations_dir.mkdir()
    resources_path = run / "resources.jsonl"
    probe_bindings, cleanup_bindings, observation_bindings = [], [], []
    resource_rows: list[dict[str, Any]] = []
    controls: dict[str, dict[str, Any]] = {}
    for probe in inputs["probes"]:
        number, arm, extreme = (
            int(probe["probe"]),
            str(probe["arm"]),
            str(probe["extreme"]),
        )
        runtime = adapter = optimizer = source_payload = source = plan = None
        parameters = first = second = optimizer_state = state_after = None
        cleanup_path = cleanups_dir / f"probe-{number:02d}.json"
        try:
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            torch.cuda.reset_peak_memory_stats()
            roster = mods["roster_runtime"]
            frozen_manifest = json.loads(check(config["manifest"]).read_text())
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
                raise FeasibilityPhaseError("Granite runtime identity changed")
            model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            resource = mods["fit_probe"].resource_row(
                config,
                mods["resource_guard"],
                torch,
                resource_stage(number, "target-model-loaded"),
            )
            append(resources_path, resource)
            resource_rows.append(resource)
            mapped = mods["selected_layer_training"].mapped_adapter_class(
                mods["mesh_adapter"].PositionAwareAdapter, "primary_monotone", torch
            )
            adapter_class = (
                gated_adapter_class(mapped, torch, mods["exact_zero_gate"])
                if arm == "two_source_scalar_gate_pure_kl"
                else mapped
            )
            adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
            initialized_path = stat_check(config["initialized_checkpoint"])
            initialized_stat = stat_identity(initialized_path)
            seeded_path = stat_check(config["seeded_control_checkpoint"])
            seeded_stat = stat_identity(seeded_path)
            if (
                inputs["checkpoint_identities"].get(str(initialized_path))
                != initialized_stat
                or inputs["checkpoint_identities"].get(str(seeded_path)) != seeded_stat
            ):
                raise FeasibilityPhaseError("initializer checkpoint stat changed")
            checkpoint = load_initialized_checkpoint(
                initialized_path,
                initialized_stat,
                config["primary_mapping"],
                torch,
            )
            load_adapter_initializer_on_cuda(
                adapter, checkpoint["state_dict"], inputs["initialized_manifest"],
                torch, roster, mods["fit_probe"],
            )
            checkpoint = None
            if arm == "two_source_scalar_gate_pure_kl":
                adapter.install_gate(inputs["secondary_mapping"])
            elif arm != "contemporaneous_primary_pure_kl":
                raise FeasibilityPhaseError("unknown feasibility arm")
            optimizer = mods["train_core"].build_optimizer(adapter, torch)
            if optimizer.state:
                raise FeasibilityPhaseError("fresh AdamW did not start empty")
            resource = mods["fit_probe"].resource_row(
                config,
                mods["resource_guard"],
                torch,
                resource_stage(number, "initializer-loaded"),
            )
            append(resources_path, resource)
            resource_rows.append(resource)
            case_id = str(probe["case_id"])
            source_record = inputs["source_records"][case_id]
            source_stat = source_record.get("stat_identity")
            if not isinstance(source_stat, Mapping):
                raise FeasibilityPhaseError("probe source stat receipt changed")
            source_payload = load_source(source_record, torch)
            case = inputs["indexed"][case_id]
            rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
            if len(rendered["prefix_ids"]) != int(probe["granite_prefix_tokens"]):
                raise FeasibilityPhaseError("real target geometry changed")
            source = source_payload["source"].to("cuda:0")
            if int(source.shape[1]) != int(probe["olmo2_prefix_tokens"]):
                raise FeasibilityPhaseError("real source geometry changed")
            plan = mods["mesh_rendering"].alignment_plan(
                source_payload["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            optimizer.zero_grad(set_to_none=True)
            first = forward_backward_pass(
                runtime,
                adapter,
                source,
                plan,
                rendered,
                mods,
                torch,
                collect_identity=True,
            )
            first_peak = memory_snapshot(torch)
            reference = controls.get(extreme)
            if arm == "contemporaneous_primary_pure_kl":
                controls[extreme] = {
                    "identity": first["identity_digests"],
                    "gradients": first["normal_gradient_digests"],
                }
                identity_matches = gradient_matches = True
            else:
                if reference is None:
                    raise FeasibilityPhaseError("treatment preceded its control")
                identity_matches = first["identity_digests"] == reference["identity"]
                gradient_matches = (
                    first["normal_gradient_digests"] == reference["gradients"]
                )
                if not identity_matches or not gradient_matches:
                    raise FeasibilityPhaseError(
                        "alpha-zero identity or normal gradients changed"
                    )
            parameters = list(adapter.parameters())
            pre_clip = torch.nn.utils.clip_grad_norm_(
                parameters, 1.0, error_if_nonfinite=True
            )
            pre_clip_value = float(pre_clip.detach().cpu().item())
            pre_clip = None
            optimizer.step()
            optimizer_state = optimizer_state_proof(optimizer, adapter, torch, 1)
            first.update(
                {
                    "schema": "olmo-granite-two-source-gate-feasibility-first-pass/v1",
                    "identity_matches_control": identity_matches,
                    "normal_gradients_match_control": gradient_matches,
                    "pre_clip_grad_norm": pre_clip_value,
                    "clip_norm": 1.0,
                    "clip_applied": pre_clip_value > 1.0,
                    "forward_backward_passes": 1,
                    "optimizer_steps": 1,
                    "peak_before_step": first_peak,
                }
            )
            resource = mods["fit_probe"].resource_row(
                config,
                mods["resource_guard"],
                torch,
                resource_stage(number, "first-step-complete"),
            )
            append(resources_path, resource)
            resource_rows.append(resource)
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            versions = parameter_versions(adapter)
            torch.cuda.reset_peak_memory_stats()
            second = forward_backward_pass(
                runtime,
                adapter,
                source,
                plan,
                rendered,
                mods,
                torch,
                collect_identity=False,
            )
            second_peak = memory_snapshot(torch)
            unchanged = parameter_versions(adapter) == versions
            state_after = optimizer_state_proof(optimizer, adapter, torch, 1)
            if not unchanged or state_after != optimizer_state:
                raise FeasibilityPhaseError(
                    "moments-resident pass mutated parameters or optimizer"
                )
            second = {
                "schema": "olmo-granite-two-source-gate-feasibility-moments-resident-pass/v1",
                "loss": second["loss"],
                "nll": second["nll"],
                "finite_gradients": True,
                "parameter_versions_unchanged": True,
                "optimizer_state_unchanged": True,
                "adamw_step": 1,
                "forward_backward_passes": 1,
                "optimizer_steps": 0,
                "peak_with_moments": second_peak,
            }
            observation = {
                "schema": "olmo-granite-two-source-gate-feasibility-pre-cap-observation/v1",
                "probe": number,
                "arm": arm,
                "extreme": extreme,
                "case_id": str(probe["case_id"]),
                "stage": resource_stage(number, "moments-resident-pass-complete"),
                "peak_with_moments": second_peak,
                "optimizer_state": state_after,
                "parameter_versions_unchanged": True,
                "optimizer_state_unchanged": True,
                "gate_saved_state_contract": (
                    "frozen_source_reference_and_two_int64_index_vectors"
                    if arm == "two_source_scalar_gate_pure_kl"
                    else "not_applicable_control"
                ),
                "nvidia_smi": nvidia_smi_sample(config),
                "observed_unix": time.time(),
                **FLAGS,
            }
            observation_bindings.append(
                write(
                    observations_dir / f"probe-{number:02d}.json",
                    observation,
                )
            )
            resource = mods["fit_probe"].resource_row(
                config,
                mods["resource_guard"],
                torch,
                resource_stage(number, "moments-resident-pass-complete"),
            )
            append(resources_path, resource)
            resource_rows.append(resource)
            if (
                mods["fit_probe"]._manifest(torch, roster, runtime.model)
                != model_before
            ):
                raise FeasibilityPhaseError("recipient model changed")
            source_path = Path(str(source_record["file"]["path"]))
            if stat_identity(source_path) != source_stat:
                raise FeasibilityPhaseError("probe source changed during use")
            probe_row = {
                "schema": "olmo-granite-two-source-gate-feasibility-probe/v1",
                **probe,
                "source_stat": dict(source_stat),
                "initialized_checkpoint_stat": initialized_stat,
                "seeded_control_checkpoint_stat": seeded_stat,
                "secondary_mapping_sha256": canonical(inputs["secondary_mapping"]),
                "first_pass": first,
                "moments_resident_pass": second,
                "optimizer_state": optimizer_state,
                "source_only": True,
                "recipient_frozen": True,
                "source_frozen": True,
                **FLAGS,
            }
            validate_probe_receipt(probe_row, probe)
            probe_bindings.append(
                write(probes_dir / f"probe-{number:02d}.json", probe_row)
            )
        finally:
            if optimizer is not None:
                try:
                    optimizer.zero_grad(set_to_none=True)
                except BaseException:
                    pass
            optimizer = None
            parameters = first = second = optimizer_state = state_after = None
            if adapter is not None:
                try:
                    adapter.to("cpu")
                except BaseException:
                    pass
            adapter = source_payload = source = plan = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            if runtime is not None:
                cleanup = mods["fit_probe"]._cleanup(
                    torch, mods["roster_runtime"], runtime, cleanup_path
                )
                runtime = None
                validate_cleanup_receipt(cleanup, number)
                cleanup_bindings.append(binding(cleanup_path))
    if (
        len(probe_bindings) != 4
        or len(cleanup_bindings) != 4
        or len(observation_bindings) != 4
    ):
        raise FeasibilityPhaseError("probe completion count changed")
    validate_resource_receipts(resource_rows, config, os.getpid())
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "probes": probe_bindings,
        "cleanups": cleanup_bindings,
        "pre_cap_observations": observation_bindings,
        "resources": binding(resources_path),
        "admission": binding(run / "admission.json"),
        "runtime_controls": runtime_controls,
        "probe_count": 4,
        "forward_backward_passes": 8,
        "optimizer_steps": 4,
        "endpoints_written": 0,
        "training_performed": False,
        "evaluation_performed": False,
        "strict_zero_each_probe": True,
        **FLAGS,
    }
    result_binding = write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-two-source-gate-feasibility-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    imported = sorted(load_helpers(config, inputs["exact_zero_gate"]))
    import torch

    if torch.cuda.is_initialized():
        raise FeasibilityPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-two-source-gate-feasibility-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "probes_verified": len(inputs["probes"]),
        "forward_backward_passes_planned": 8,
        "optimizer_steps_planned": 4,
        "unique_source_files_statted": 2,
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {item: signal.getsignal(item) for item in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise FeasibilityPhaseError(f"received signal {signum}")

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
                        "schema": "olmo-granite-two-source-gate-feasibility-failed/v1",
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
