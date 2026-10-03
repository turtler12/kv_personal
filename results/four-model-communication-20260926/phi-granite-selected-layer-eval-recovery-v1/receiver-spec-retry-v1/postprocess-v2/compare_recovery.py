"""Composite verifier for the failed TRAIN run and evaluation-only recovery."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "phi-granite-selected-layer-eval-recovery-comparison/v1"
PROTOCOL_SCHEMA = "phi-granite-selected-layer-eval-recovery-protocol/v1"
RESULT_SCHEMA = "phi-granite-selected-layer-eval-recovery-result/v1"
PHYSICAL_SCHEMA = "phi-granite-selected-layer-failed-run-physical-closure/v1"
PHYSICAL_VERDICT = "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE"
FROZEN_COMPARATOR_SHA256 = (
    "0df723e6eb511ae72eee8973600fef386f8a2b26576c359a7db8f5239ec563de"
)
CANDIDATES = ("normalized_depth", "primary_monotone")
PROTOCOL_KEYS = {
    "schema",
    "seed",
    "timeout_seconds",
    "worker_id",
    "source_alias",
    "target_alias",
    "case_count",
    "validation_cases",
    "scored_tokens",
    "evaluation_labels",
    "evaluation_candidates",
    "evaluation_rows",
    "parity",
    "post_case_lifetime_barrier",
    "cuda",
    "lock",
    "runtime_versions",
    "output_root",
    "code",
    "postprocessor",
    "frozen_postprocessor",
    "plan",
    "original_protocol_sha256",
    "original_run_status",
    "original_protocol",
    "physical_closure",
    "original_execution",
    "manifest",
    "data",
    "native_domain_reference",
    "training_capture_index",
    "original_execution_failed",
    "original_success_synthesized",
    "source_training_reused",
    "training_performed",
    "capture_performed",
    "initialization_performed",
    "training_authorized",
    "capture_authorized",
    "initialization_authorized",
    "cohort_exposed",
    "decision_authorized",
    "decision_certified",
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
}
ORIGINAL_EXECUTION_KEYS = {
    "protocol_sha256",
    "status",
    "protocol",
    "driver",
    "run",
    "failed",
    "exit",
    "endpoints_frozen",
    "captures",
    "source_cleanup",
    "recipient_cleanup",
    "archive",
    "manifest",
    "physical_closure",
    "endpoints",
}
NON_QUALIFYING = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
RECOVERY_FLAGS = {
    "original_execution_failed": True,
    "original_success_synthesized": False,
    "source_training_reused": True,
    "training_performed": False,
    "capture_performed": False,
    "initialization_performed": False,
    "cohort_exposed": True,
    "decision_certified": False,
    **NON_QUALIFYING,
}


class RecoveryComparisonError(ValueError):
    """Raised when composite provenance or evaluation evidence is incomplete."""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def retrieved_binding(path: Path, remote_path: Path) -> dict[str, Any]:
    return {
        "path": str(remote_path),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RecoveryComparisonError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RecoveryComparisonError(f"expected JSONL objects: {path}")
            rows.append(value)
    return rows


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecoveryComparisonError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RecoveryComparisonError(f"{label} is not finite")
    return result


def _flags(value: Mapping[str, Any], expected: Mapping[str, bool], label: str) -> None:
    if any(value.get(key) is not wanted for key, wanted in expected.items()):
        raise RecoveryComparisonError(f"{label} lifecycle flags changed")


def _bound(value: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value["path"], str)
        or isinstance(value["bytes"], bool)
        or not isinstance(value["bytes"], int)
        or value["bytes"] < 0
        or not isinstance(value["sha256"], str)
        or len(value["sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in value["sha256"])
    ):
        raise RecoveryComparisonError(f"invalid binding: {label}")
    return value


def _same_binding(value: Any, path: Path, label: str) -> None:
    observed = _bound(value, label)
    actual = binding(path)
    if observed["bytes"] != actual["bytes"] or observed["sha256"] != actual["sha256"]:
        raise RecoveryComparisonError(f"binding mismatch: {label}")


def _load_frozen(path: Path) -> Any:
    if sha(path) != FROZEN_COMPARATOR_SHA256:
        raise RecoveryComparisonError("frozen H comparator changed")
    spec = importlib.util.spec_from_file_location("frozen_selected_layer_compare", path)
    if spec is None or spec.loader is None:
        raise RecoveryComparisonError("cannot load frozen H comparator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload_path(protocol_path: Path) -> Path:
    staged = protocol_path.parent / "upload-v1/cases-v1.json"
    return staged if staged.is_file() else protocol_path.parent / "cases-v1.json"


def _staged_original_consumer(protocol_path: Path) -> Path:
    staged = protocol_path.parent / "upload-v1/original_compare_results.py"
    if staged.is_file():
        return staged
    colocated = protocol_path.parent / "original_compare_results.py"
    if colocated.is_file():
        return colocated
    raise RecoveryComparisonError("staged original H comparator is absent")


def _original_consumer_binding(
    original_protocol_path: Path, manifest_binding: Any
) -> dict[str, Any]:
    manifest_path = original_protocol_path.parent / "upload-manifest-v1.json"
    _same_binding(manifest_binding, manifest_path, "original upload manifest")
    manifest = _json(manifest_path)
    files = manifest.get("files")
    if (
        manifest.get("schema") != "selected-layer-upload/v1"
        or not isinstance(files, dict)
        or "compare_results.py" not in files
    ):
        raise RecoveryComparisonError("original consumer manifest changed")
    return _bound(files["compare_results.py"], "original compare_results.py")


def _original_lifecycle(
    root: Path, protocol_sha256: str, frozen: Any
) -> dict[str, Any]:
    run = root / "run-v1"
    required = {
        "RUN": run / "RUN.json",
        "FAILED": run / "FAILED.json",
        "primary_error": run / "recipient/primary-error.json",
        "stage_error": run / "recipient/stage-error.json",
        "outer_exit": root / "exit.json",
        "launch": root / "launch.json",
        "monitor_launch": root / "monitor-launch.json",
    }
    values = {name: _json(path) for name, path in required.items()}
    for name, value in values.items():
        frozen._nonqualifying(value, f"original {name}")
    run_record, failed = values["RUN"], values["FAILED"]
    primary, stage_error, exit_record = (
        values["primary_error"],
        values["stage_error"],
        values["outer_exit"],
    )
    launch, monitor = values["launch"], values["monitor_launch"]
    pid = run_record.get("pid")
    if (
        not isinstance(pid, int)
        or isinstance(pid, bool)
        or pid <= 0
        or run_record.get("protocol_sha256") != protocol_sha256
        or failed.get("error") != "parent must be an instance of adapter_class"
        or "transfer_controls.TransferControlError" not in str(failed.get("traceback"))
        or primary.get("error_type") != "TransferControlError"
        or primary.get("error") != failed.get("error")
        or stage_error.get("error") != failed.get("error")
        or launch.get("pid") != pid
        or monitor.get("monitor_pid") != launch.get("monitor_pid")
        or exit_record.get("pid") != pid
        or exit_record.get("returncode") != 1
        or exit_record.get("timed_out") is not False
        or exit_record.get("signals_received") != []
        or exit_record.get("error") is not None
        or _finite(monitor.get("unix"), "original monitor time") <= 0
        or _finite(launch.get("started_unix"), "original launch time") <= 0
        or not (
            0
            < _finite(run_record.get("unix"), "original RUN time")
            <= _finite(exit_record.get("unix"), "original exit time")
        )
    ):
        raise RecoveryComparisonError("original failed lifecycle changed")
    forbidden = (
        run / "WORK-COMPLETE.json",
        run / "result.json",
        run / "recipient/result.json",
        run / "recipient/parameter-after.json",
        run / "recipient/source-files-after.json",
    )
    if any(path.exists() for path in forbidden):
        raise RecoveryComparisonError("original failure was rewritten as success")
    evaluation = run / "recipient/evaluation"
    if evaluation.exists() and any(evaluation.rglob("*")):
        raise RecoveryComparisonError("original run contains DEV evaluation evidence")
    if _json(run / "recipient/cleanup.json") != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise RecoveryComparisonError("original recipient cleanup changed")
    if _json(run / "source/cleanup.json") != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise RecoveryComparisonError("original source cleanup changed")
    return {
        "status": "FAILED_AFTER_TRAINING_BEFORE_DEV",
        "completed": False,
        "success_synthesized": False,
        **{name: binding(path) for name, path in required.items()},
        "recipient_cleanup": binding(run / "recipient/cleanup.json"),
        "source_cleanup": binding(run / "source/cleanup.json"),
    }


def _original_progress(
    run: Path, protocol: Mapping[str, Any], freeze_unix: float, frozen: Any
) -> dict[str, Any]:
    rows = _jsonl(run / "resource-observations.jsonl")
    expected = [("source_capture", None, index) for index in range(1, 65)] + sum(
        (
            [("initialization_teacher", None, index) for index in range(1, 17)]
            + [("initialization_solver", label, index) for index in range(1, 41)]
            + [("training", label, index) for index in range(1, 2049)]
            for label in CANDIDATES
        ),
        [],
    )
    run_pid = _json(run / "RUN.json").get("pid")
    if len(rows) != len(expected) or not isinstance(run_pid, int):
        raise RecoveryComparisonError("original pre-DEV progress inventory changed")
    for row, (stage, label, completed) in zip(rows, expected, strict=True):
        progress = row.get("progress")
        if (
            not isinstance(progress, dict)
            or progress.get("stage") != stage
            or progress.get("completed") != completed
            or (label is not None and progress.get("arm") != label)
            or (
                stage == "training"
                and not frozen._valid_barrier(
                    progress.get("post_update_memory_barrier")
                )
            )
            or _finite(row.get("unix"), "original progress time") >= freeze_unix
        ):
            raise RecoveryComparisonError("original progress or freeze order changed")
        frozen._resources(row.get("resources"), protocol, run_pid)
    return {"rows": len(rows), "binding": binding(run / "resource-observations.jsonl")}


def _training(
    run: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    frozen: Any,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Replay the frozen validator while preserving its known digest-domain mismatch.

    The producer binds the row target IDs as ``sha256(JSON(flat_ids))`` and the
    execution proof as ``sha256(JSON([flat_ids]))``.  The frozen comparator
    incorrectly compares both to the flat digest.  Validate both original
    digests first, then present a cloned compatibility view to the otherwise
    unchanged frozen TRAIN validator.  No evidence file is altered.
    """

    original_jsonl = frozen._jsonl

    def compatible(path: Path) -> list[dict[str, Any]]:
        rows = original_jsonl(path)
        if path.name != "updates.jsonl":
            return rows
        clones: list[dict[str, Any]] = []
        for row in rows:
            clone = json.loads(json.dumps(row))
            teacher = clone.get("teacher_full_prefix_proof")
            mapped = clone.get("mapped_suffix_only_proof")
            if not isinstance(teacher, dict) or not isinstance(mapped, dict):
                raise RecoveryComparisonError("TRAIN execution proof changed")
            targets = teacher.get("target_ids")
            if (
                not isinstance(targets, list)
                or len(targets) != 64
                or mapped.get("target_ids") != targets
                or row.get("target_ids_sha256") != canonical(targets)
                or teacher.get("target_ids_sha256") != canonical([targets])
                or mapped.get("target_ids_sha256") != canonical([targets])
            ):
                raise RecoveryComparisonError("TRAIN target-ID digest domains changed")
            teacher["target_ids_sha256"] = row["target_ids_sha256"]
            mapped["target_ids_sha256"] = row["target_ids_sha256"]
            clones.append(clone)
        return clones

    frozen._jsonl = compatible
    try:
        return frozen._training(run, protocol_path, protocol, payload, captures)
    finally:
        frozen._jsonl = original_jsonl


def _physical_closure(
    path: Path,
    protocol_sha256: str,
    endpoints: Mapping[str, Any],
    captures: Mapping[str, Any],
    original_root: Path,
) -> dict[str, Any]:
    value = _json(path)
    _flags(value, NON_QUALIFYING, "physical closure")
    physical_endpoints = value.get("endpoints")
    source_records = value.get("source_records")
    metadata = value.get("metadata")
    if (
        value.get("schema") != PHYSICAL_SCHEMA
        or value.get("verdict") != PHYSICAL_VERDICT
        or value.get("original_protocol_sha256") != protocol_sha256
        or value.get("protocol_sha256") != protocol_sha256
        or value.get("original_run_completed") is not False
        or value.get("original_run_status") != "FAILED_AFTER_TRAINING_BEFORE_DEV"
        or value.get("source_entries_verified") != 2112
        or value.get("source_files_rehashed") != 64
        or value.get("reused_train_files_statted") != 2048
        or value.get("reused_train_content_rehashed") is not False
        or value.get("endpoint_files_rehashed") != 2
        or value.get("hashes_match") is not True
        or value.get("pids_absent") is not True
        or value.get("lock_released") is not True
        or value.get("source_cleanup_strict_zero") is not True
        or value.get("recipient_cleanup_strict_zero") is not True
        or not isinstance(physical_endpoints, dict)
        or set(physical_endpoints) != set(CANDIDATES)
        or not isinstance(source_records, list)
        or len(source_records) != 2112
        or not isinstance(metadata, dict)
    ):
        raise RecoveryComparisonError("original physical closure is absent or invalid")
    for label in CANDIDATES:
        observed = physical_endpoints[label]
        checkpoint = endpoints[label]["checkpoint"]
        if (
            not isinstance(observed, dict)
            or set(observed)
            != {"path", "bytes", "sha256", "rehashed", "device", "inode", "mtime_ns"}
            or any(observed.get(key) != checkpoint[key] for key in checkpoint)
            or observed.get("rehashed") is not True
            or any(
                isinstance(observed.get(key), bool)
                or not isinstance(observed.get(key), int)
                or observed[key] <= 0
                for key in ("device", "inode", "mtime_ns")
            )
        ):
            raise RecoveryComparisonError("physical endpoint closure changed")
    expected_sources = {
        (record["file"]["path"], record["file"]["bytes"], record["file"]["sha256"])
        for record in captures.values()
    }
    observed_sources: set[tuple[str, int, str]] = set()
    rehashed = 0
    for record in source_records:
        if (
            not isinstance(record, dict)
            or set(record)
            != {"path", "bytes", "sha256", "rehashed", "device", "inode", "mtime_ns"}
            or not isinstance(record.get("path"), str)
            or isinstance(record.get("bytes"), bool)
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
            or type(record.get("rehashed")) is not bool
            or any(
                isinstance(record.get(key), bool)
                or not isinstance(record.get(key), int)
                or record[key] <= 0
                for key in ("device", "inode", "mtime_ns")
            )
        ):
            raise RecoveryComparisonError("physical source record changed")
        observed_sources.add((record["path"], record["bytes"], record["sha256"]))
        rehashed += int(record["rehashed"])
    if observed_sources != expected_sources or rehashed != 64:
        raise RecoveryComparisonError("physical source inventory changed")
    retrieval = _json(original_root / "retrieval-receipt.json")
    if metadata != retrieval.get("files"):
        raise RecoveryComparisonError("physical closure metadata inventory changed")
    for relative, record in metadata.items():
        local = original_root / relative
        if not local.is_file() or record != {
            "bytes": local.stat().st_size,
            "sha256": sha(local),
        }:
            raise RecoveryComparisonError("physical closure metadata binding changed")
    return {"receipt": binding(path), "verdict": PHYSICAL_VERDICT}


def _recovery_protocol(
    value: dict[str, Any],
    original_protocol_sha256: str,
    original_protocol_path: Path,
    frozen_path: Path,
    physical_path: Path,
    path: Path,
    original_root: Path,
) -> dict[str, Any]:
    _flags(value, RECOVERY_FLAGS, "recovery protocol")
    original = value.get("original_execution")
    if (
        set(value) != PROTOCOL_KEYS
        or value.get("schema") != PROTOCOL_SCHEMA
        or value.get("seed") != 2026100111
        or value.get("timeout_seconds") != 1800
        or value.get("worker_id") != "h100"
        or value.get("source_alias") != "phi3"
        or value.get("target_alias") != "granite"
        or value.get("case_count") != 2112
        or value.get("validation_cases") != 64
        or value.get("scored_tokens") != 64
        or value.get("evaluation_labels") != list(CANDIDATES)
        or value.get("evaluation_candidates") != list(CANDIDATES)
        or value.get("evaluation_rows") != 128
        or value.get("training_authorized") is not False
        or value.get("capture_authorized") is not False
        or value.get("initialization_authorized") is not False
        or value.get("original_protocol_sha256") != original_protocol_sha256
        or value.get("original_run_status") != "FAILED_AFTER_TRAINING_BEFORE_DEV"
        or value.get("decision_authorized") is not False
        or not isinstance(original, dict)
        or set(original) != ORIGINAL_EXECUTION_KEYS
        or original.get("protocol_sha256") != original_protocol_sha256
        or original.get("status") != "FAILED_AFTER_TRAINING_BEFORE_DEV"
        or value.get("original_protocol") != original.get("protocol")
        or value.get("physical_closure") != original.get("physical_closure")
    ):
        raise RecoveryComparisonError("recovery protocol contract changed")
    _same_binding(
        value["postprocessor"],
        path.parent / "upload-v1" / "compare_recovery.py",
        "frozen recovery postprocessor",
    )
    for key, local in (
        ("original_protocol", original_protocol_path),
        ("frozen_postprocessor", frozen_path),
        ("physical_closure", physical_path),
    ):
        _same_binding(value.get(key), local, key)
    original_files = {
        "protocol": original_protocol_path,
        "run": original_root / "run-v1/RUN.json",
        "failed": original_root / "run-v1/FAILED.json",
        "exit": original_root / "exit.json",
        "endpoints_frozen": original_root / "run-v1/recipient/ENDPOINTS-FROZEN.json",
        "captures": original_root / "run-v1/source/captures.json",
        "source_cleanup": original_root / "run-v1/source/cleanup.json",
        "recipient_cleanup": original_root / "run-v1/recipient/cleanup.json",
        "physical_closure": physical_path,
        "driver": original_protocol_path.parent / "upload-v1/pilot_driver.py",
        "archive": original_protocol_path.parent / "code-config-data-v1.tar.gz",
        "manifest": original_protocol_path.parent / "upload-manifest-v1.json",
    }
    for key, local in original_files.items():
        _same_binding(original[key], local, f"original_execution.{key}")
    endpoint_records = original.get("endpoints")
    if not isinstance(endpoint_records, dict) or set(endpoint_records) != set(
        CANDIDATES
    ):
        raise RecoveryComparisonError("recovery original endpoint bindings changed")
    for label in CANDIDATES:
        endpoint = endpoint_records[label]
        if not isinstance(endpoint, dict) or set(endpoint) != {
            "metadata",
            "checkpoint",
        }:
            raise RecoveryComparisonError("recovery original endpoint bindings changed")
        _same_binding(
            endpoint["metadata"],
            original_root / f"run-v1/recipient/training/{label}/endpoint-02048.json",
            f"original_execution.endpoints.{label}.metadata",
        )
        _bound(
            endpoint["checkpoint"], f"original_execution.endpoints.{label}.checkpoint"
        )
    return value


def _recovery_terminal(
    root: Path, protocol_sha256: str, endpoints: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    run = root / "run-v1"
    result = _json(run / "result.json")
    recipient = _json(run / "recipient/result.json")
    work = _json(run / "WORK-COMPLETE.json")
    run_record = _json(run / "RUN.json")
    launch = _json(root / "launch.json")
    monitor = _json(root / "monitor-launch.json")
    exit_record = _json(root / "exit.json")
    for label, value in (
        ("result", result),
        ("recipient", recipient),
        ("WORK", work),
        ("RUN", run_record),
        ("launch", launch),
        ("monitor", monitor),
        ("exit", exit_record),
    ):
        _flags(
            value,
            RECOVERY_FLAGS if label in {"result", "recipient"} else NON_QUALIFYING,
            label,
        )
    pid = run_record.get("pid")
    expected_recipient = {
        "schema",
        "models_frozen",
        "source_files_unchanged",
        "source_files_after",
        "evaluation_candidates",
        "evaluation_rows",
        "training_endpoints",
        "results",
        *RECOVERY_FLAGS,
    }
    expected_work = {
        "pid",
        "unix",
        "protocol_sha256",
        "result_sha256",
        "original_execution_failed",
        "original_success_synthesized",
        *NON_QUALIFYING,
    }
    if (
        set(recipient) != expected_recipient
        or set(result) != expected_recipient | {"protocol_sha256"}
        or result != {**recipient, "protocol_sha256": protocol_sha256}
        or recipient.get("schema") != RESULT_SCHEMA
        or recipient.get("models_frozen") is not True
        or recipient.get("source_files_unchanged") is not True
        or recipient.get("evaluation_candidates") != 2
        or recipient.get("evaluation_rows") != 128
        or recipient.get("training_endpoints") != endpoints
        or set(work) != expected_work
        or work.get("original_execution_failed") is not True
        or work.get("original_success_synthesized") is not False
        or not isinstance(pid, int)
        or isinstance(pid, bool)
        or run_record.get("protocol_sha256") != protocol_sha256
        or work.get("protocol_sha256") != protocol_sha256
        or work.get("result_sha256") != sha(run / "result.json")
        or work.get("pid") != pid
        or launch.get("pid") != pid
        or monitor.get("monitor_pid") != launch.get("monitor_pid")
        or exit_record.get("pid") != pid
        or exit_record.get("returncode") != 0
        or exit_record.get("timed_out") is not False
        or exit_record.get("signals_received") != []
        or exit_record.get("error") is not None
        or _finite(monitor.get("unix"), "recovery monitor time") <= 0
        or _finite(launch.get("started_unix"), "recovery launch time") <= 0
        or not (
            0
            < _finite(run_record.get("unix"), "recovery RUN time")
            <= _finite(work.get("unix"), "recovery WORK time")
            <= _finite(exit_record.get("unix"), "recovery exit time")
        )
    ):
        raise RecoveryComparisonError("recovery success lifecycle changed")
    for marker in (run / "FAILED.json", run / "recipient/stage-error.json"):
        if marker.exists():
            raise RecoveryComparisonError("recovery contains a failure marker")
    return recipient, {
        "completed": True,
        "run": binding(run / "RUN.json"),
        "result": binding(run / "result.json"),
        "work_complete": binding(run / "WORK-COMPLETE.json"),
        "monitor_launch": binding(root / "monitor-launch.json"),
        "launch": binding(root / "launch.json"),
        "outer_exit": binding(root / "exit.json"),
    }


def _recovery_progress(
    run: Path, protocol: Mapping[str, Any], freeze_unix: float, frozen: Any
) -> dict[str, Any]:
    rows = _jsonl(run / "progress.jsonl")
    expected = [(label, index) for label in CANDIDATES for index in range(1, 65)]
    run_pid = _json(run / "RUN.json").get("pid")
    if len(rows) != 128 or not isinstance(run_pid, int):
        raise RecoveryComparisonError("recovery progress inventory changed")
    for row, (label, completed) in zip(rows, expected, strict=True):
        progress = row.get("progress")
        if (
            not isinstance(progress, dict)
            or progress.get("stage") != "evaluation"
            or progress.get("candidate") != label
            or progress.get("completed") != completed
            or progress.get("total") != 64
            or not frozen._valid_barrier(progress.get("post_case_memory_barrier"))
            or _finite(row.get("unix"), "recovery progress time") <= freeze_unix
        ):
            raise RecoveryComparisonError("recovery evaluation order changed")
        frozen._resources(row.get("resources"), protocol, run_pid)
    return {"rows": 128, "binding": binding(run / "progress.jsonl")}


def _recovery_evaluation_results(
    recipient: Mapping[str, Any],
    run: Path,
    remote_run: Path,
    endpoints: Mapping[str, Any],
) -> None:
    terminal_results = recipient.get("results")
    if not isinstance(terminal_results, dict) or set(terminal_results) != set(
        CANDIDATES
    ):
        raise RecoveryComparisonError("recovery terminal evaluation changed")
    for label in CANDIDATES:
        root = run / "recipient/evaluation" / label
        remote = remote_run / "recipient/evaluation" / label
        expected = {
            "rows": 64,
            "checkpoint": endpoints[label],
            "measurements": retrieved_binding(
                root / "measurements.jsonl", remote / "measurements.jsonl"
            ),
            "memory_observations": retrieved_binding(
                root / "memory-observations.jsonl",
                remote / "memory-observations.jsonl",
            ),
            **NON_QUALIFYING,
        }
        if terminal_results[label] != expected:
            raise RecoveryComparisonError("recovery terminal evaluation changed")


def compare(
    original_root: Path,
    recovery_root: Path,
    original_protocol_path: Path,
    original_protocol_sha256: str,
    recovery_protocol_path: Path,
    recovery_protocol_sha256: str,
    physical_closure_path: Path,
    frozen_comparator_path: Path,
) -> dict[str, Any]:
    if sha(original_protocol_path) != original_protocol_sha256:
        raise RecoveryComparisonError("original protocol SHA changed")
    if sha(recovery_protocol_path) != recovery_protocol_sha256:
        raise RecoveryComparisonError("recovery protocol SHA changed")
    frozen = _load_frozen(frozen_comparator_path)
    payload = _json(_payload_path(original_protocol_path))
    original_protocol = frozen._protocol(
        _json(original_protocol_path), original_protocol_path, payload
    )
    recovery_protocol = _recovery_protocol(
        _json(recovery_protocol_path),
        original_protocol_sha256,
        original_protocol_path,
        frozen_comparator_path,
        physical_closure_path,
        recovery_protocol_path,
        original_root,
    )
    original_consumer_path = _staged_original_consumer(recovery_protocol_path)
    original_consumer = _original_consumer_binding(
        original_protocol_path,
        recovery_protocol["original_execution"]["manifest"],
    )
    actual_original_consumer = binding(original_consumer_path)
    if any(
        original_consumer[key] != actual_original_consumer[key]
        for key in ("bytes", "sha256")
    ):
        raise RecoveryComparisonError(
            "binding mismatch: original selected-layer postprocessor"
        )
    original_run = original_root / "run-v1"
    original_lifecycle = _original_lifecycle(
        original_root, original_protocol_sha256, frozen
    )
    captures = frozen._capture_index(
        original_run, original_protocol_path, original_protocol, payload
    )
    training, endpoints = _training(
        original_run,
        original_protocol_path,
        original_protocol,
        payload,
        captures,
        frozen,
    )
    protocol_endpoints = recovery_protocol["original_execution"]["endpoints"]
    if any(
        protocol_endpoints[label]["checkpoint"] != endpoints[label]["checkpoint"]
        for label in CANDIDATES
    ):
        raise RecoveryComparisonError("recovery endpoint lineage changed")
    freeze = _json(original_run / "recipient/ENDPOINTS-FROZEN.json")
    frozen._nonqualifying(freeze, "original endpoint freeze")
    freeze_unix = _finite(freeze.get("unix"), "endpoint freeze time")
    if (
        freeze.get("endpoints") != endpoints
        or freeze.get("candidates") != endpoints
        or freeze.get("dev_evaluation_observed") is not False
    ):
        raise RecoveryComparisonError("original endpoint freeze changed")
    original_progress = _original_progress(
        original_run, original_protocol, freeze_unix, frozen
    )
    physical = _physical_closure(
        physical_closure_path,
        original_protocol_sha256,
        endpoints,
        captures,
        original_root,
    )
    recovery_run = recovery_root / "run-v1"
    recipient, recovery_lifecycle = _recovery_terminal(
        recovery_root, recovery_protocol_sha256, endpoints
    )
    rows, evaluation = frozen._evaluation(
        recovery_run, original_protocol, payload, captures, endpoints, training
    )
    _recovery_evaluation_results(
        recipient,
        recovery_run,
        Path(str(recovery_protocol["output_root"])) / "run-v1",
        endpoints,
    )
    expected_source = _json(original_run / "recipient/source-files-before.json")
    if (
        _json(recovery_run / "recipient/source-files-before.json") != expected_source
        or _json(recovery_run / "recipient/source-files-after.json") != expected_source
        or recipient.get("source_files_after") != expected_source
    ):
        raise RecoveryComparisonError("recovery source inventory changed")
    native = frozen._native_manifest(original_protocol_path)
    if (
        _json(recovery_run / "recipient/parameter-before.json") != native
        or _json(recovery_run / "recipient/parameter-after.json") != native
        or _json(recovery_run / "recipient/cleanup.json")
        != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise RecoveryComparisonError("recovery model or cleanup changed")
    progress = _recovery_progress(recovery_run, recovery_protocol, freeze_unix, frozen)
    decision = frozen.summarize(rows)
    return {
        "schema": SCHEMA,
        "original_protocol": binding(original_protocol_path),
        "original_postprocessor": binding(original_consumer_path),
        "recovery_protocol": binding(recovery_protocol_path),
        "recovery_protocol_postprocessor": recovery_protocol["postprocessor"],
        "frozen_postprocessor": binding(frozen_comparator_path),
        "postprocessor": binding(Path(__file__).resolve()),
        "original_execution": original_lifecycle,
        "original_training": training,
        "original_progress": original_progress,
        "endpoint_freeze": binding(original_run / "recipient/ENDPOINTS-FROZEN.json"),
        "physical_closure": physical,
        "evaluation_recovery": {
            "status": "COMPLETE",
            "lifecycle": recovery_lifecycle,
            "progress": progress,
            "evaluation": evaluation,
        },
        "decision": decision,
        "original_execution_failed": True,
        "original_success_synthesized": False,
        "evaluation_continuation_completed": True,
        "cohort_exposed": True,
        **NON_QUALIFYING,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--original-protocol", type=Path, required=True)
    parser.add_argument("--original-protocol-sha256", required=True)
    parser.add_argument("--recovery-protocol", type=Path, required=True)
    parser.add_argument("--recovery-protocol-sha256", required=True)
    parser.add_argument("--physical-closure", type=Path, required=True)
    parser.add_argument("--frozen-comparator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = compare(
        args.original_root,
        args.recovery_root,
        args.original_protocol,
        args.original_protocol_sha256,
        args.recovery_protocol,
        args.recovery_protocol_sha256,
        args.physical_closure,
        args.frozen_comparator,
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "classification": value["decision"]["classification"],
                "output_sha256": sha(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
