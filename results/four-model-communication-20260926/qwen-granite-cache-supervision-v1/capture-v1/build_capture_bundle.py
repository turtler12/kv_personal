"""Build the reviewed cache-supervision fresh-DEV source-capture payload."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import tarfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/capture-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
FIT_CONFIG = CAMPAIGN / "qwen-granite-generalization-v1/protocol-gh200-v1.json"
HELPER_ROOT = CAMPAIGN / "qwen-granite-generalization-v1/upload-v1"
FEASIBILITY = STUDY / "feasibility-objective-contract-v2"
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


def validate_feasibility_evidence(
    acceptance: Mapping[str, Any],
    result: Mapping[str, Any],
    physical: Mapping[str, Any],
    config_binding: Mapping[str, Any],
    result_binding: Mapping[str, Any],
    physical_binding: Mapping[str, Any],
) -> None:
    for value in (acceptance, result, physical):
        flags(value)
    pids = physical.get("task_pids_absent")
    if (
        config_binding.get("sha256")
        != "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28"
        or acceptance.get("schema")
        != "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY"
        or acceptance.get("approved") is not True
        or result.get("schema")
        != "qwen-granite-cache-supervision-feasibility-result/v1"
        or result.get("config_sha256") != config_binding.get("sha256")
        or physical.get("schema")
        != "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE"
        or acceptance.get("config_sha256") != config_binding.get("sha256")
        or physical.get("config_sha256") != config_binding.get("sha256")
        or not same(acceptance.get("config"), config_binding)
        or not same(acceptance.get("result"), result_binding)
        or not same(acceptance.get("physical_closure"), physical_binding)
        or not same(physical.get("result"), result_binding)
        or [
            acceptance.get(key)
            for key in (
                "probes",
                "forward_backward_passes",
                "optimizer_steps",
                "strict_zero_cleanups",
            )
        ]
        != [2, 4, 2, 2]
        or [
            result.get(key)
            for key in (
                "probes",
                "forward_backward_passes",
                "optimizer_steps",
                "endpoints_written",
                "tensor_values_written",
                "strict_zero_cleanups",
            )
        ]
        != [2, 4, 2, 0, 0, 2]
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("probe_source_files_statted") != 2
        or physical.get("checkpoint_files_statted") != 2
        or physical.get("delegated_predecessor_validation_passed") is not True
        or physical.get("historical_tensor_files_rehashed") != 0
        or physical.get("tensor_values_loaded") != 0
        or physical.get("strict_zero_cleanup") is not True
        or not isinstance(pids, list)
        or len(pids) != 2
        or any(type(pid) is not int or pid <= 0 for pid in pids)
        or len(set(pids)) != 2
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or physical.get("contains_tensors") is not False
    ):
        raise ValueError("accepted feasibility evidence changed")


def write(path: Path, value: Any) -> bytes:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return raw


def file_sources() -> dict[str, Path]:
    return {
        "capture_phase.py": ROOT / "capture_phase.py",
        "launch_capture.py": ROOT / "launch_capture.py",
        "collect_capture.py": ROOT / "collect_capture.py",
        "PROPOSAL.md": STUDY / "PROPOSAL.md",
        "proposal-independent-review-v1.json": STUDY
        / "proposal-independent-review-v1.json",
        "fresh-dev-cases-v1.json": STUDY / "cohort-v1/data-v1/cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json": STUDY
        / "cohort-v1/cohort-independent-acceptance-v1.json",
        "feasibility-config.json": FEASIBILITY / "protocol-gh200-v1.json",
        "feasibility-independent-acceptance-v1.json": FEASIBILITY
        / "feasibility-independent-acceptance-v1.json",
        "feasibility-result.json": FEASIBILITY
        / "retrieved-feasibility-objective-contract-v2/run-v1/result.json",
        "feasibility-physical-closure-v1.json": FEASIBILITY
        / "feasibility-objective-contract-v2-physical-closure-v1.json",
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

    proposal = STUDY / "PROPOSAL.md"
    approval = read(STUDY / "proposal-independent-review-v1.json")
    flags(approval)
    if (
        approval.get("schema")
        != "qwen-granite-cache-supervision-proposal-independent-review/v1"
        or approval.get("verdict")
        != "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY"
        or approval.get("approved") is not True
        or not same(approval.get("proposal"), bind(proposal))
    ):
        raise ValueError("proposal approval changed")

    cases_path = STUDY / "cohort-v1/data-v1/cases-v1.json"
    cases = read(cases_path)
    accepted = read(STUDY / "cohort-v1/cohort-independent-acceptance-v1.json")
    flags(accepted)
    rows = cases.get("validation_cases")
    ordered = cases.get("validation_ids")
    if (
        cases.get("schema") != "qwen-granite-cache-supervision-cases/v1"
        or not isinstance(rows, list)
        or not isinstance(ordered, list)
        or len(rows) != 64
        or len(ordered) != 64
        or cases.get("validation_order_sha256")
        != "0ba37cce17c4f5a03649ec98d314f234b4af6f6b077d622a2c4da457fb6448e2"
        or cases.get("source_prefix_tokens_total") != 25_735
        or cases.get("projected_source_capture_raw_bytes") != 7_589_560_320
        or cases.get("storage_projection", {}).get("source_serialized_bytes_maximum")
        != 8_482_734_081
        or accepted.get("schema")
        != "qwen-granite-cache-supervision-cohort-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT"
        or accepted.get("approved") is not True
        or accepted.get("validation_case_count") != 64
        or accepted.get("validation_article_count") != 64
        or not same(accepted.get("data"), bind(cases_path))
    ):
        raise ValueError("fresh DEV acceptance changed")

    feasibility_config_path = FEASIBILITY / "protocol-gh200-v1.json"
    feasibility_result_path = (
        FEASIBILITY / "retrieved-feasibility-objective-contract-v2/run-v1/result.json"
    )
    feasibility_physical_path = (
        FEASIBILITY / "feasibility-objective-contract-v2-physical-closure-v1.json"
    )
    feasibility_acceptance = read(
        FEASIBILITY / "feasibility-independent-acceptance-v1.json"
    )
    feasibility_result = read(feasibility_result_path)
    feasibility_physical = read(feasibility_physical_path)
    validate_feasibility_evidence(
        feasibility_acceptance,
        feasibility_result,
        feasibility_physical,
        bind(feasibility_config_path),
        bind(feasibility_result_path),
        bind(feasibility_physical_path),
    )

    review = read(ROOT / "code-review-v1.json")
    flags(review)
    if (
        review.get("schema")
        != "qwen-granite-cache-supervision-source-capture-code-review/v1"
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

    rows = cases["validation_cases"]
    tokens = sum(row["render_checks"]["qwen3"]["prefix_tokens"] for row in rows)
    raw_bytes = tokens * 36 * 2048 * 4
    # Preserve the accepted cohort's conservative floating-point ceiling exactly.
    serialized = math.ceil(raw_bytes * 1.10) + 64 * (2 << 20)
    maximum = 64 << 30
    if (
        tokens != 25_735
        or raw_bytes != 7_589_560_320
        or serialized != 8_482_734_081
        or not 0 < raw_bytes < serialized <= maximum
    ):
        raise ValueError("fresh capture capacity arithmetic changed")
    config = {
        "schema": "qwen-granite-cache-supervision-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": {name: fit["helpers"][name] for name in HELPERS},
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "feasibility_config": staged("feasibility-config.json"),
        "feasibility_acceptance": staged("feasibility-independent-acceptance-v1.json"),
        "feasibility_result": staged("feasibility-result.json"),
        "feasibility_physical_closure": staged("feasibility-physical-closure-v1.json"),
        "manifest": fit["manifest"],
        "proposal": staged("PROPOSAL.md"),
        "proposal_review": staged("proposal-independent-review-v1.json"),
        "code": {
            "driver": staged("capture_phase.py"),
            "launcher": staged("launch_capture.py"),
        },
        "cuda": fit["cuda"],
        "lock": fit["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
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
        "protocol-gh200-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_raw = write(ROOT / "protocol-gh200-v1.json", config)
    files["protocol-gh200-v1.json"] = config_raw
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
        "config": binding(config_raw, REMOTE / "protocol-gh200-v1.json"),
        "manifest": binding(manifest_raw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive_raw, REMOTE_ROOT / archive_path.name),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
