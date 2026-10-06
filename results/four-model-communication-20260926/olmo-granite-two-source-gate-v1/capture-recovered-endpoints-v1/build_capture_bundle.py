"""Build the reviewed two-source-gate fresh-DEV source-capture payload."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/capture-recovered-endpoints-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
FIT_CONFIG = CAMPAIGN / "olmo-granite-adapter-fit-v1/protocol-h100-v1.json"
HELPER_ROOT = (
    CAMPAIGN / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
)
TRAINING = STUDY / "paired-training-v1"
HELPERS = (
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
SOURCES = ("capture_phase.py", "launch_capture.py")
REVIEWED = (
    "capture_phase.py",
    "launch_capture.py",
    "operate_capture.py",
    "collect_capture.py",
    "build_capture_bundle.py",
    "test_capture_phase.py",
    "test_launch_capture.py",
    "test_operate_capture.py",
    "test_collect_capture.py",
    "test_build_capture_bundle.py",
)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def binding(raw: bytes, destination: Path) -> dict[str, Any]:
    return {
        "path": str(destination),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".md"}:
        raise ValueError("regular metadata/code file required")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError("regular metadata/code file required") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("evidence changed during read")
    finally:
        os.close(descriptor)
    return raw, binding(raw, path.resolve())


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("nonqualifying flags changed")


def write(path: Path, value: Any) -> bytes:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return raw


def file_sources() -> dict[str, Path]:
    return {
        "capture_phase.py": ROOT / "capture_phase.py",
        "launch_capture.py": ROOT / "launch_capture.py",
        "PLAN.md": STUDY / "PLAN.md",
        "prospective-inputs-v1.json": STUDY / "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json": STUDY / "prospective-plan-review-v1.json",
        "fresh-dev-cases-v1.json": STUDY / "data-v1/fresh-dev-cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json": STUDY
        / "data-v1/fresh-dev-independent-acceptance-v1.json",
        "recovery-independent-acceptance-v1.json": TRAINING
        / "endpoint-recovery-v1/recovery-independent-acceptance-v1.json",
        "training-config.json": TRAINING / "protocol-h100-v1.json",
        "recovery-result-v1.json": TRAINING
        / "endpoint-recovery-v1/recovery-result-v1.json",
        "recovery-physical-closure-v1.json": TRAINING
        / "endpoint-recovery-v1/recovery-physical-closure-v1.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
    }


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def bind(path: Path) -> dict[str, Any]:
        return snapshot(path)[1]

    def read(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    plan = STUDY / "PLAN.md"
    prospective = STUDY / "prospective-inputs-v1.json"
    approval = read(STUDY / "prospective-plan-review-v1.json")
    flags(approval)
    if (
        approval.get("schema") != "olmo-granite-two-source-gate-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), bind(plan))
        or not same(approval.get("prospective_inputs"), bind(prospective))
    ):
        raise ValueError("prospective plan approval changed")

    cases_path = STUDY / "data-v1/fresh-dev-cases-v1.json"
    cases = read(cases_path)
    accepted = read(STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json")
    flags(accepted)
    rows = cases.get("cases")
    ordered = cases.get("case_ids")
    if (
        cases.get("schema") != "olmo-granite-two-source-gate-fresh-dev-preparation/v1"
        or not isinstance(rows, list)
        or not isinstance(ordered, list)
        or len(rows) != 64
        or len(ordered) != 64
        or accepted.get("schema")
        != "olmo-granite-two-source-gate-fresh-dev-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or accepted.get("approved") is not True
        or accepted.get("final_dev_frozen") is not True
        or accepted.get("cases") != 64
        or accepted.get("ordered_case_ids_sha256") != cases.get("case_ids_sha256")
        or not same(accepted.get("candidate"), bind(cases_path))
    ):
        raise ValueError("fresh DEV acceptance changed")

    training_config_path = TRAINING / "protocol-h100-v1.json"
    recovery_root = TRAINING / "endpoint-recovery-v1"
    recovery_result_path = recovery_root / "recovery-result-v1.json"
    recovery_physical_path = recovery_root / "recovery-physical-closure-v1.json"
    recovery_acceptance_path = recovery_root / "recovery-independent-acceptance-v1.json"
    recovery_acceptance = read(recovery_acceptance_path)
    recovery_result = read(recovery_result_path)
    recovery_physical = read(recovery_physical_path)
    training_config = read(training_config_path)
    arms = ["contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl"]
    for value in (recovery_acceptance, recovery_result, recovery_physical):
        flags(value)
    if (
        bind(training_config_path)["sha256"]
        != "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb"
        or training_config.get("schema")
        != "olmo-granite-two-source-gate-paired-training-config/v1"
        or recovery_acceptance.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-acceptance/v1"
        or recovery_acceptance.get("verdict")
        != "ACCEPT_SAVED_PAIRED_ENDPOINTS_FOR_PREDECLARED_EVALUATION"
        or recovery_acceptance.get("approved") is not True
        or recovery_acceptance.get("config_sha256")
        != bind(training_config_path)["sha256"]
        or recovery_acceptance.get("recovery_scope")
        != "endpoints_for_predeclared_evaluation"
        or recovery_acceptance.get("original_phase_accepted") is not False
        or recovery_acceptance.get("post_treatment_model_manifest_available")
        is not False
        or not same(recovery_acceptance.get("result"), bind(recovery_result_path))
        or not same(
            recovery_acceptance.get("physical_closure"), bind(recovery_physical_path)
        )
        or recovery_result.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-result/v1"
        or recovery_result.get("config_sha256") != bind(training_config_path)["sha256"]
        or recovery_result.get("original_phase_returncode") != 1
        or recovery_result.get("original_phase_accepted") is not False
        or recovery_result.get("endpoint_integrity_verified") is not True
        or recovery_result.get("training_updates_verified") is not True
        or recovery_result.get("post_treatment_model_manifest_available") is not False
        or recovery_result.get("recovery_scope")
        != "endpoints_for_predeclared_evaluation"
        or recovery_result.get("arm_order") != arms
        or recovery_result.get("updates_per_arm") != 2048
        or recovery_result.get("total_updates") != 4096
        or recovery_result.get("source_files_statted") != 2048
        or recovery_result.get("historical_tensor_hashes") != 0
        or recovery_result.get("new_endpoint_collector_hashes") != 2
        or recovery_result.get("strict_zero_cleanups") != 2
        or recovery_physical.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-physical/v1"
        or not same(recovery_physical.get("result"), bind(recovery_result_path))
        or recovery_physical.get("source_files_statted") != 2048
        or recovery_physical.get("historical_tensor_hashes") != 0
        or recovery_physical.get("new_endpoint_collector_hashes") != 2
        or recovery_physical.get("strict_zero_cleanups") != 2
        or recovery_physical.get("task_pids_absent") != [529411, 529412]
        or recovery_physical.get("original_lock_released") is not True
        or recovery_physical.get("protected_pid_present") != 68068
        or recovery_physical.get("inspection_process_reaped") is not True
    ):
        raise ValueError("accepted saved endpoint recovery changed")
    endpoints = recovery_result.get("endpoints")
    endpoint_stats = recovery_physical.get("endpoint_stats")
    if (
        not isinstance(endpoints, Mapping)
        or set(endpoints) != set(arms)
        or not isinstance(endpoint_stats, Mapping)
        or set(endpoint_stats) != set(arms)
    ):
        raise ValueError("accepted saved endpoint inventory changed")
    for arm in arms:
        row = endpoints[arm]
        if (
            not isinstance(row, Mapping)
            or set(row) != {"checkpoint", "metadata", "stat_identity"}
            or row["stat_identity"] != endpoint_stats[arm]
            or row["checkpoint"].get("path") != row["stat_identity"].get("path")
            or row["checkpoint"].get("bytes") != row["stat_identity"].get("bytes")
        ):
            raise ValueError("accepted saved endpoint evidence changed")

    review = read(ROOT / "code-review-v1.json")
    flags(review)
    if (
        review.get("schema")
        != "olmo-granite-two-source-gate-source-capture-code-review/v1"
        or review.get("verdict") != "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
    ):
        raise ValueError("exact code review is absent")
    for name in REVIEWED:
        if not same(review["files"][name], bind(ROOT / name)):
            raise ValueError("code changed after review: " + name)

    fit = read(FIT_CONFIG)
    for name in HELPERS:
        expected = fit["helpers"][name]
        raw, _ = snapshot(HELPER_ROOT / f"{name}.py")
        if binding(raw, Path(str(expected["path"]))) != expected:
            raise ValueError("accepted helper changed: " + name)
    manifest_raw, _ = snapshot(HELPER_ROOT / "roster-manifest-v1.json")
    if binding(manifest_raw, Path(str(fit["manifest"]["path"]))) != fit["manifest"]:
        raise ValueError("accepted roster changed")
    return {
        "fit": fit,
        "training_config": training_config,
        "cases": cases,
        "payloads": {name: snapshot(path)[0] for name, path in file_sources().items()},
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    fit = resolved["fit"]
    cases = resolved["cases"]
    files = dict(resolved["payloads"])
    if set(files) != set(file_sources()) or any(
        not isinstance(raw, bytes) for raw in files.values()
    ):
        raise ValueError("exact frozen payload inventory required")

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    rows = cases["cases"]
    tokens = sum(row["render_checks"]["olmo2"]["prefix_tokens"] for row in rows)
    raw_bytes = tokens * 32 * 8192 * 4
    budget = cases.get("tensor_budget", {})
    serialized = budget.get("source_capture_serialized_bytes_upper_bound")
    maximum = budget.get("source_capture_serialized_bytes_maximum")
    if (
        tokens != budget.get("source_prefix_tokens")
        or raw_bytes != budget.get("source_capture_raw_bytes")
        or type(serialized) is not int
        or type(maximum) is not int
        or not 0 < serialized <= maximum == 64 << 30
    ):
        raise ValueError("fresh capture capacity arithmetic changed")
    config = {
        "schema": "olmo-granite-two-source-gate-source-capture-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": {name: fit["helpers"][name] for name in HELPERS},
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "recovery_acceptance": staged("recovery-independent-acceptance-v1.json"),
        "training_config": staged("training-config.json"),
        "recovery_result": staged("recovery-result-v1.json"),
        "recovery_physical_closure": staged("recovery-physical-closure-v1.json"),
        "manifest": fit["manifest"],
        "plan": staged("PLAN.md"),
        "plan_approval": staged("prospective-plan-review-v1.json"),
        "prospective_inputs": staged("prospective-inputs-v1.json"),
        "code": {
            "driver": staged("capture_phase.py"),
            "launcher": staged("launch_capture.py"),
        },
        "cuda": {
            **fit["cuda"],
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
        },
        "lock": fit["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "model": fit["models"]["source"],
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": tokens,
            "total_raw_bytes": raw_bytes,
            "new_source_tokens": tokens,
            "new_raw_bytes": raw_bytes,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": maximum,
            "serialized_bytes_maximum": serialized,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    return config, files


def build() -> dict[str, Any]:
    for name in (
        "protocol-h100-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_raw = write(ROOT / "protocol-h100-v1.json", config)
    files["protocol-h100-v1.json"] = config_raw
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        with (stage / name).open("xb") as stream:
            stream.write(raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
    }
    manifest_raw = write(ROOT / "upload-manifest-v1.json", manifest)
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    with archive_path.open("xb") as raw_stream:
        with gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, raw in sorted(files.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(raw)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(raw))
    archive_raw = archive_path.read_bytes()
    return {
        "config": binding(config_raw, REMOTE / "protocol-h100-v1.json"),
        "manifest": binding(manifest_raw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive_raw, REMOTE_ROOT / archive_path.name),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
