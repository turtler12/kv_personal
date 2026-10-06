"""Build the reviewed primary-capacity fresh-DEV source-capture payload."""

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
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/capture-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
SOURCE_ARTIFACT = "450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400"
FIT_CONFIG = CAMPAIGN / "olmo-granite-adapter-fit-v1/protocol-h100-v1.json"
TRAINING = STUDY / "training-v1"
COHORT = STUDY / "cohort-v1"
HELPERS = (
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
PRODUCTION = (
    "capture_phase.py",
    "launch_capture.py",
    "collect_capture.py",
    "build_capture_bundle.py",
    "operate_capture.py",
)
REVIEWED = PRODUCTION + (
    "test_capture_phase.py",
    "test_launch_capture.py",
    "test_collect_capture.py",
    "test_build_capture_bundle.py",
    "test_operate_capture.py",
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
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code file required")
        chunks = []
        while chunk := os.read(descriptor, 8 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("evidence changed during read")
        return raw, binding(raw, path.absolute())
    finally:
        os.close(descriptor)


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " flags changed")


def file_sources() -> dict[str, Path]:
    return {
        "capture_phase.py": ROOT / "capture_phase.py",
        "launch_capture.py": ROOT / "launch_capture.py",
        "collect_capture.py": ROOT / "collect_capture.py",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "fresh-dev-cases-v1.json": COHORT / "data-v1/cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json": COHORT
        / "cohort-independent-acceptance-v1.json",
        "training-config.json": TRAINING / "protocol-h100-v1.json",
        "training-independent-acceptance-v1.json": TRAINING
        / "training-independent-acceptance-v1.json",
        "training-result.json": TRAINING
        / "retrieved-training-host-contract-v2/run-v1/result.json",
        "training-physical-closure-v1.json": TRAINING
        / "training-host-contract-v2-physical-closure-v1.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
    }


def inputs() -> dict[str, Any]:
    sources = file_sources()
    snapshots = {name: read_bound(path) for name, path in sources.items()}
    values = {
        name: json.loads(raw)
        for name, (raw, _) in snapshots.items()
        if name.endswith(".json")
    }
    fit = json.loads(read_bound(FIT_CONFIG)[0])
    training = values["training-config.json"]
    data = values["fresh-dev-cases-v1.json"]
    accepted = values["fresh-dev-independent-acceptance-v1.json"]
    proposal_review = values["proposal-review.json"]
    train_accept = values["training-independent-acceptance-v1.json"]
    result = values["training-result.json"]
    physical = values["training-physical-closure-v1.json"]
    review = values["code-review-v1.json"]
    for label, value in (
        ("data", data),
        ("data acceptance", accepted),
        ("proposal review", proposal_review),
        ("training acceptance", train_accept),
        ("training result", result),
        ("training physical", physical),
        ("code review", review),
    ):
        false_flags(value, label)
    rows = data.get("validation_cases")
    ids = data.get("validation_ids")
    if (
        data.get("schema") != "olmo-granite-primary-capacity-cases/v1"
        or not isinstance(rows, list)
        or len(rows) != 64
        or not isinstance(ids, list)
        or [row.get("id") for row in rows] != ids
        or data.get("source_prefix_tokens_total") != 25331
        or data.get("projected_source_capture_raw_bytes") != 26561478656
    ):
        raise ValueError("frozen DEV cohort changed")
    if (
        accepted.get("schema")
        != "olmo-granite-primary-capacity-cohort-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_PRIMARY_CAPACITY_DEV64_COHORT"
        or accepted.get("approved") is not True
        or not same(accepted.get("data"), snapshots["fresh-dev-cases-v1.json"][1])
    ):
        raise ValueError("frozen DEV acceptance changed")
    if (
        proposal_review.get("schema")
        != "olmo-granite-primary-capacity-proposal-independent-review/v1"
        or proposal_review.get("verdict")
        != "APPROVE_PROSPECTIVE_PRIMARY_CAPACITY_PROPOSAL_ONLY"
        or proposal_review.get("approved") is not True
        or not same(proposal_review.get("proposal"), snapshots["proposal.md"][1])
    ):
        raise ValueError("proposal approval changed")
    if (
        train_accept.get("schema")
        != "olmo-granite-primary-capacity-paired-training-independent-acceptance/v1"
        or train_accept.get("verdict")
        != "ACCEPT_VALID_PRIMARY_CAPACITY_PAIRED_TRAINING_PHASE"
        or train_accept.get("approved") is not True
        or train_accept.get("config_sha256") != result.get("config_sha256")
        or not same(train_accept.get("result"), snapshots["training-result.json"][1])
        or not same(
            train_accept.get("physical_closure"),
            snapshots["training-physical-closure-v1.json"][1],
        )
    ):
        raise ValueError("training acceptance changed")
    if (
        result.get("schema")
        != "olmo-granite-primary-capacity-paired-training-result/v1"
        or result.get("arm_order")
        != ["fixed_primary_control", "independent_rank64_treatment"]
        or result.get("updates_per_arm") != 2048
        or result.get("optimizer_steps") != 4096
        or result.get("strict_zero_cleanups") != 2
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("new_endpoint_files_hashed") != 2
    ):
        raise ValueError("training result changed")
    if (
        physical.get("schema")
        != "olmo-granite-primary-capacity-paired-training-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_PRIMARY_CAPACITY_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or physical.get("config", {}).get("sha256") != result.get("config_sha256")
        or not same(physical.get("result"), snapshots["training-result.json"][1])
        or physical.get("source_files_statted") != 2048
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("new_endpoint_files_rehashed") != 2
        or physical.get("strict_zero_cleanups") != 2
        or physical.get("contains_tensors") is not False
    ):
        raise ValueError("training physical closure changed")
    if (
        review.get("schema")
        != "olmo-granite-primary-capacity-source-capture-code-review/v1"
        or review.get("verdict") != "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
    ):
        raise ValueError("exact code review absent")
    for name in REVIEWED:
        if not same(review["files"][name], read_bound(ROOT / name)[1]):
            raise ValueError("code changed after review: " + name)
    for name in HELPERS:
        if name not in training.get("helpers", {}):
            raise ValueError("training helper missing: " + name)
    if fit.get("manifest") is None:
        raise ValueError("accepted roster missing")
    return {
        "fit": fit,
        "training_config": training,
        "cases": data,
        "payloads": {name: raw for name, (raw, _) in snapshots.items()},
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    fit = resolved["fit"]
    training = resolved["training_config"]
    cases = resolved["cases"]
    files = dict(resolved["payloads"])

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    projection = cases["storage_projection"]
    tokens = cases["source_prefix_tokens_total"]
    raw_bytes = cases["projected_source_capture_raw_bytes"]
    serialized = projection["source_serialized_bytes_maximum"]
    if (tokens, raw_bytes, serialized) != (
        25331,
        26561478656,
        29351844250,
    ) or projection.get("source_capture_files") != 64:
        raise ValueError("capture arithmetic changed")
    config = {
        "schema": "olmo-granite-primary-capacity-source-capture-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": {name: training["helpers"][name] for name in HELPERS},
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "training_config": staged("training-config.json"),
        "training_acceptance": staged("training-independent-acceptance-v1.json"),
        "training_result": staged("training-result.json"),
        "training_physical_closure": staged("training-physical-closure-v1.json"),
        "manifest": fit["manifest"],
        "proposal": staged("proposal.md"),
        "proposal_review": staged("proposal-review.json"),
        "code": {
            "driver": staged("capture_phase.py"),
            "launcher": staged("launch_capture.py"),
        },
        "cuda": dict(training["cuda"]),
        "lock": training["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "model": {
            "alias": "olmo2",
            **training["models"]["source"],
            "artifact_manifest_sha256": SOURCE_ARTIFACT,
        },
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
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": serialized,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    return config, files


def write_exclusive(path: Path, raw: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(raw)
        while view:
            count = os.write(descriptor, view)
            if count <= 0:
                raise OSError("short write")
            view = view[count:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
    config_raw = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    files["protocol-h100-v1.json"] = config_raw
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        write_exclusive(stage / name, raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
    }
    manifest_raw = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    write_exclusive(ROOT / "protocol-h100-v1.json", config_raw)
    write_exclusive(ROOT / "upload-manifest-v1.json", manifest_raw)
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive_path.open("xb") as raw_stream,
        gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(raw))
    archive_raw = archive_path.read_bytes()
    return {
        "config": binding(config_raw, ROOT / "protocol-h100-v1.json"),
        "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive_raw, archive_path),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
