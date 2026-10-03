"""Read-only physical closure of the failed H selected-layer execution."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import tempfile
import time
from typing import Any, Mapping


HOST = "192.222.52.111"
ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "phi-granite-selected-layer-comparison-v1-admission-retry-v1"
)
PROTOCOL_SHA = "897c966857d85f10e0a8ac278258f700593d177dc953f3e81134fb577ee4b432"
MANIFEST_SHA = "6ed187ddb104bd95e64e9647a325efe7322b9e7bac3cafd197bee1bbe714a9d0"
ARCHIVE_SHA = "64254a8f9a629ff50d70a6963097516e41cd89dee5bbde6f856f7126cf838280"
GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
PROTECTED_PID = 68068
LOCK_IDENTITY = (64769, 30718008)
LABELS = ("normalized_depth", "primary_monotone")
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular metadata: {path}")
    return json.loads(path.read_text())


def physical(binding: Mapping[str, Any], *, rehash: bool) -> dict[str, Any]:
    if set(binding) != {"path", "bytes", "sha256"}:
        raise ValueError("physical binding fields changed")
    path = Path(str(binding["path"]))
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"symlink source: {path}")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size != binding["bytes"]:
            raise ValueError(f"nonregular or resized: {path}")
        if rehash:
            digest = hashlib.sha256()
            while block := os.read(descriptor, 8 << 20):
                digest.update(block)
            if digest.hexdigest() != binding["sha256"]:
                raise ValueError(f"content changed: {path}")
        after = os.fstat(descriptor)
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"file changed during verification: {path}")
        return {
            **binding,
            "rehashed": rehash,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
        }
    finally:
        os.close(descriptor)


def _nonqualifying(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def _validate_failed_scope(
    run: Mapping[str, Any],
    failed: Mapping[str, Any],
    exit_record: Mapping[str, Any],
    freeze: Mapping[str, Any] | None,
    *,
    success_marker_present: bool,
    evaluation_evidence_present: bool,
) -> None:
    if freeze is None:
        raise ValueError("missing endpoint-freeze barrier")
    if (
        run.get("protocol_sha256") != PROTOCOL_SHA
        or failed.get("error") != "parent must be an instance of adapter_class"
        or exit_record.get("returncode") != 1
        or exit_record.get("timed_out") is not False
        or exit_record.get("error") is not None
        or exit_record.get("pid") != run.get("pid")
        or freeze.get("dev_evaluation_observed") is not False
        or freeze.get("endpoints") != freeze.get("candidates")
        or list(freeze.get("endpoints", {})) != list(LABELS)
        or success_marker_present
        or evaluation_evidence_present
        or not all(_nonqualifying(value) for value in (run, failed, exit_record, freeze))
    ):
        raise ValueError("original execution is not the exact pre-DEV failure")


def _cleanup(path: Path) -> None:
    if load(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError(f"strict-zero cleanup changed: {path}")


def verify(expected: Mapping[str, Any]) -> dict[str, Any]:
    code = ROOT / "code-v1"
    parent = ROOT / "attempt-v1/h100"
    run_root = parent / "run-v1"
    for path, digest in (
        (ROOT / "upload-manifest-v1.json", MANIFEST_SHA),
        (ROOT / "code-config-data-v1.tar.gz", ARCHIVE_SHA),
        (code / "protocol-h100-v1.json", PROTOCOL_SHA),
    ):
        if sha(path) != digest:
            raise ValueError(f"installed artifact changed: {path.name}")
    protocol = load(code / "protocol-h100-v1.json")
    manifest = load(ROOT / "upload-manifest-v1.json")
    for name, binding in manifest["files"].items():
        if binding["path"] != str(code / name):
            raise ValueError("installed code path mismatch")
        physical(binding, rehash=True)
    metadata = expected.get("metadata")
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("collected metadata bindings are absent")
    for relative, binding in metadata.items():
        physical({"path": str(parent / relative), **binding}, rehash=True)

    run = load(run_root / "RUN.json")
    failed = load(run_root / "FAILED.json")
    exit_record = load(parent / "exit.json")
    freeze_path = run_root / "recipient/ENDPOINTS-FROZEN.json"
    freeze = load(freeze_path) if freeze_path.is_file() else None
    success = any(
        path.exists()
        for path in (
            run_root / "WORK-COMPLETE.json",
            run_root / "result.json",
            run_root / "recipient/result.json",
        )
    )
    evaluations = (run_root / "recipient/evaluation").exists() or bool(
        list(run_root.rglob("measurements*.jsonl"))
    )
    _validate_failed_scope(
        run,
        failed,
        exit_record,
        freeze,
        success_marker_present=success,
        evaluation_evidence_present=evaluations,
    )
    assert freeze is not None
    monitor = load(parent / "monitor-launch.json")
    task_pid, monitor_pid = int(run["pid"]), int(monitor["monitor_pid"])
    if any(Path("/proc", str(pid)).exists() for pid in (task_pid, monitor_pid)):
        raise ValueError("original task or monitor is still alive")

    applications = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout.splitlines()
    owners = [
        int(parts[1])
        for line in applications
        if len(parts := [part.strip() for part in line.split(",")]) >= 2
        and parts[0] == GPU_UUID
    ]
    if PROTECTED_PID not in owners or not Path("/proc", str(PROTECTED_PID)).exists():
        raise ValueError("protected service changed")
    if task_pid in owners or monitor_pid in owners:
        raise ValueError("original task still owns the GPU")

    lock_path = Path(protocol["lock"]["path"])
    with lock_path.open("r") as lock:
        identity = os.fstat(lock.fileno())
        if (identity.st_dev, identity.st_ino) != LOCK_IDENTITY:
            raise ValueError("original lock changed")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = load(run_root / "recipient/source-files-before.json")
        train = load(Path(protocol["training_capture_index"]["path"]))
        train = train.get("captures", train)
        fresh = load(run_root / "source/captures.json")
        if len(train) != 2048 or len(fresh) != 64 or len(before["files"]) != 2112:
            raise ValueError("source counts changed")
        seen: set[str] = set()
        source_records = []
        for entry in before["files"]:
            case_id, binding = entry["case_id"], entry["file"]
            inventory = train if case_id in train else fresh
            if case_id in seen or case_id not in inventory or binding != inventory[case_id]["file"]:
                raise ValueError("source identity mismatch")
            seen.add(case_id)
            source_records.append(physical(binding, rehash=case_id in fresh))
        if seen != set(train) | set(fresh) or set(train) & set(fresh):
            raise ValueError("source partition mismatch")

        source_before = load(run_root / "source/parameter-before.json")
        if source_before != load(run_root / "source/parameter-after.json"):
            raise ValueError("source model changed")
        target_before = load(run_root / "recipient/parameter-before.json")
        endpoints = {}
        for label in LABELS:
            arm = run_root / "recipient/training" / label
            endpoint = freeze["endpoints"][label]
            if endpoint != load(arm / "endpoint-02048.json") or endpoint != freeze["candidates"][label]:
                raise ValueError("endpoint/freeze binding mismatch")
            if load(arm / "model-before.json") != target_before or load(arm / "model-after.json") != target_before:
                raise ValueError("training native model changed")
            endpoints[label] = physical(endpoint["checkpoint"], rehash=True)
        for relative in (
            "source",
            "recipient",
            "recipient/training/normalized_depth",
            "recipient/training/primary_monotone",
        ):
            _cleanup(run_root / relative / "cleanup.json")
        fcntl.flock(lock, fcntl.LOCK_UN)

    return {
        "schema": "phi-granite-selected-layer-failed-run-physical-closure/v1",
        "verdict": "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE",
        "original_protocol_sha256": PROTOCOL_SHA,
        "protocol_sha256": PROTOCOL_SHA,
        "original_run_completed": False,
        "original_run_status": "FAILED_AFTER_TRAINING_BEFORE_DEV",
        "source_entries_verified": 2112,
        "source_files_rehashed": 64,
        "reused_train_files_statted": 2048,
        "reused_train_content_rehashed": False,
        "source_records": source_records,
        "endpoint_files_rehashed": 2,
        "endpoints": endpoints,
        "hashes_match": True,
        "pids_absent": True,
        "lock_released": True,
        "source_cleanup_strict_zero": True,
        "recipient_cleanup_strict_zero": True,
        "protected_pid": PROTECTED_PID,
        "gpu_owners": applications,
        "metadata": metadata,
        "unix": time.time(),
        **FLAGS,
    }


def command(expected: Mapping[str, Any]) -> list[str]:
    source = Path(__file__).read_text()
    script = (
        f"ns={{'__name__':'physical_closure'}};exec({source!r},ns);"
        "print(ns['json'].dumps(ns['verify'](ns['json'].loads(__import__('sys').argv[1]))))"
    )
    remote = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        "-c",
        script,
        json.dumps(expected),
    ]
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=6",
        f"ubuntu@{HOST}",
        shlex.join(remote),
    ]


def publish(path: Path, value: Mapping[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("receipt already exists; do not duplicate verification")
    collection = load(args.collection)
    metadata = collection.get("files", collection.get("metadata"))
    if not isinstance(metadata, dict):
        raise ValueError("collection does not bind metadata files")
    completed = subprocess.run(
        command({"metadata": metadata}),
        capture_output=True,
        text=True,
        timeout=1300,
        check=True,
    )
    result = json.loads(completed.stdout)
    result["verifier_sha256"] = sha(Path(__file__))
    result["local_collection_sha256"] = sha(args.collection)
    publish(args.output, result)
    print(json.dumps({"output": str(args.output), "sha256": sha(args.output), "verdict": result["verdict"]}))


if __name__ == "__main__":
    main()
