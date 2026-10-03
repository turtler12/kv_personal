"""Read-only physical closure of the specific failed GH selected-layer run."""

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
import time
from typing import Any

ROOT = "/home/ubuntu/model-mesh-20260926/qwen-phi-selected-layer-comparison-v1-preflight-retry-v1"
PROTOCOL_SHA = "703f4a14e62a31b0e869287e8b904e07577230bf06ce1f36af11a356c2598262"
MANIFEST_SHA = "1eeb1101118116147a72e5a813a0a32425fdd6aea570056ac8ed8c37861d42d0"
ARCHIVE_SHA = "3dbd0dc771d4516091aa5c38b61ca60fd89bf78b39f5877d71f9857162bf8e34"
FLAGS = dict(
    quality_certified=False,
    qualification_allowed=False,
    route_qualified=False,
    promotion_allowed=False,
    winner_selected=False,
)


def physical(binding: dict[str, Any], *, rehash: bool) -> dict[str, Any]:
    path = Path(binding["path"])
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"symlink source: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != binding["bytes"]:
            raise ValueError(f"nonregular or resized: {path}")
        digest = hashlib.sha256()
        if rehash:
            while block := os.read(fd, 8 << 20):
                digest.update(block)
            if digest.hexdigest() != binding["sha256"]:
                raise ValueError(f"content changed: {path}")
        after = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"file changed during verification: {path}")
        return {
            **binding,
            "rehashed": rehash,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
        }
    finally:
        os.close(fd)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular metadata: {path}")
    return json.loads(path.read_text())


def verify(expected: dict[str, Any]) -> dict[str, Any]:
    root = Path(ROOT)
    code = root / "code-v1"
    parent = root / "attempt-v1/gh200"
    run = parent / "run-v1"
    for name, digest in [
        ("upload-manifest-v1.json", MANIFEST_SHA),
        ("code-config-data-v1.tar.gz", ARCHIVE_SHA),
    ]:
        if sha(root / name) != digest:
            raise ValueError(f"installed bundle changed: {name}")
    protocol = load(code / "protocol-gh200-v1.json")
    if sha(code / "protocol-gh200-v1.json") != PROTOCOL_SHA:
        raise ValueError("protocol changed")
    for name, binding in load(root / "upload-manifest-v1.json")["files"].items():
        if binding["path"] != str(code / name):
            raise ValueError("installed code path mismatch")
        physical(binding, rehash=True)
    for relative, binding in expected["metadata"].items():
        physical({"path": str(parent / relative), **binding}, rehash=True)
    exited = load(parent / "exit.json")
    failed = load(run / "FAILED.json")
    if (
        exited["returncode"] != 1
        or exited["pid"] != 432563
        or failed["error"] != "parent must be an instance of adapter_class"
    ):
        raise ValueError("original failure changed")
    if (
        (run / "WORK-COMPLETE.json").exists()
        or (run / "result.json").exists()
        or list(run.rglob("measurements*.jsonl"))
        or (run / "recipient/evaluation").exists()
    ):
        raise ValueError("unexpected original DEV or completion evidence")
    if any(Path("/proc", str(pid)).exists() for pid in (432563, 432562)):
        raise ValueError("original task still alive")
    apps = subprocess.run(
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
        int(line.split(",")[1])
        for line in apps
        if line.split(",")[0].strip() == "GPU-6921986c-762e-7cca-b03f-abc354e13109"
    ]
    if owners != [25085] or not Path("/proc/25085").exists():
        raise ValueError(f"unexpected GPU owners: {owners}")
    lock_path = Path(protocol["lock"]["path"])
    with lock_path.open("r") as lock:
        identity = os.fstat(lock.fileno())
        if (identity.st_dev, identity.st_ino) != (64769, 19190451):
            raise ValueError("original lock changed")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = load(run / "recipient/source-files-before.json")
        train = load(Path(protocol["training_capture_index"]["path"]))
        train = train.get("captures", train)
        fresh = load(run / "source/captures.json")
        if len(train) != 2048 or len(fresh) != 64 or len(before["files"]) != 2112:
            raise ValueError("source counts changed")
        seen = set()
        records = []
        for entry in before["files"]:
            case_id = entry["case_id"]
            binding = entry["file"]
            if (
                case_id in seen
                or binding != (train if case_id in train else fresh)[case_id]["file"]
            ):
                raise ValueError("source identity mismatch")
            seen.add(case_id)
            records.append(physical(binding, rehash=case_id in fresh))
        if seen != set(train) | set(fresh) or set(train) & set(fresh):
            raise ValueError("source partition mismatch")
        freeze = load(run / "recipient/ENDPOINTS-FROZEN.json")
        if freeze["dev_evaluation_observed"] is not False or list(
            freeze["endpoints"]
        ) != ["normalized_depth", "primary_monotone"]:
            raise ValueError("freeze changed")
        endpoints = {}
        model = load(run / "recipient/parameter-before.json")
        if load(run / "source/parameter-before.json") != load(
            run / "source/parameter-after.json"
        ):
            raise ValueError("source model changed")
        for label, endpoint in freeze["endpoints"].items():
            arm = run / "recipient/training" / label
            if (
                endpoint != load(arm / "endpoint-02048.json")
                or endpoint != freeze["candidates"][label]
            ):
                raise ValueError("endpoint/freeze binding mismatch")
            if (
                load(arm / "model-before.json") != model
                or load(arm / "model-after.json") != model
            ):
                raise ValueError("training native model changed")
            endpoints[label] = physical(endpoint["checkpoint"], rehash=True)
        for relative in (
            "source",
            "recipient",
            "recipient/training/normalized_depth",
            "recipient/training/primary_monotone",
        ):
            if load(run / relative / "cleanup.json") != dict(
                allocated_bytes=0, reserved_bytes=0, strict_zero=True
            ):
                raise ValueError("strict cleanup failed")
        fcntl.flock(lock, fcntl.LOCK_UN)
    return dict(
        schema="qwen-phi-selected-layer-failed-run-physical-closure/v1",
        verdict="PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE",
        original_protocol_sha256=PROTOCOL_SHA,
        protocol_sha256=PROTOCOL_SHA,
        original_run_completed=False,
        original_run_status="FAILED_AFTER_TRAINING_BEFORE_DEV",
        source_entries_verified=2112,
        source_files_rehashed=64,
        reused_train_files_statted=2048,
        reused_train_content_rehashed=False,
        source_records=records,
        endpoint_files_rehashed=2,
        endpoints=endpoints,
        hashes_match=True,
        pids_absent=True,
        lock_released=True,
        source_cleanup_strict_zero=True,
        recipient_cleanup_strict_zero=True,
        protected_pid=25085,
        gpu_owners=apps,
        metadata=expected["metadata"],
        unix=time.time(),
        **FLAGS,
    )


def command(expected: dict[str, Any]) -> list[str]:
    source = Path(__file__).read_text()
    script = f"ns={{'__name__':'physical_closure'}};exec({source!r},ns);print(ns['json'].dumps(ns['verify'](ns['json'].loads(__import__('sys').argv[1]))))"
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
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        "ubuntu@192.222.58.253",
        shlex.join(remote),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("receipt already exists; do not duplicate verification")
    b = (
        Path(__file__).resolve().parents[1]
        / "qwen-phi-selected-layer-comparison-v1/candidate-v5"
    )
    expected = {"metadata": load(b / "failed-metadata-collection-v1.json")["files"]}
    reply = subprocess.run(
        command(expected), capture_output=True, text=True, timeout=600, check=True
    )
    result = json.loads(reply.stdout)
    result["verifier_sha256"] = sha(Path(__file__))
    result["local_collection_sha256"] = sha(b / "failed-metadata-collection-v1.json")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha(args.output),
                "verdict": result["verdict"],
            }
        )
    )


if __name__ == "__main__":
    main()
