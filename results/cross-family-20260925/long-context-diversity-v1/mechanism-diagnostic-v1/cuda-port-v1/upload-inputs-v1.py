"""One-shot, per-file uploader for the approved H100 mechanism inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "staging-upload-manifest-v1.json"
STAGING = HERE / "input-staging-v1.py"
MANIFEST_SHA256 = "517a79798282248a416b7f77db513b4e38f4289d6b7157189adeeea8b0c325b3"
HOST = "192.222.52.111"
REMOTE_USER = "ubuntu"
REMOTE_ROOT = PurePosixPath("/home/ubuntu/model-mesh-20260926/long-context-mechanism-cuda-v1")
REMOTE_INCOMING = REMOTE_ROOT / "incoming-v1"
REMOTE_DESTINATION = REMOTE_ROOT / "inputs-v1"
REMOTE_MANIFEST = REMOTE_ROOT / MANIFEST.name
REMOTE_STAGING = REMOTE_ROOT / STAGING.name
REMOTE_RECEIPT = REMOTE_ROOT / "h100-input-staging-receipt-v1.json"
LOCAL_START = HERE / "h100-input-upload-v1-start.json"
LOCAL_PROGRESS = HERE / "h100-input-upload-v1-progress.jsonl"
LOCAL_EXIT = HERE / "h100-input-upload-v1-exit.json"
LOCAL_RECEIPT = HERE / REMOTE_RECEIPT.name
RESERVE_BYTES = 30 << 30
PARALLEL_COPIES = 3
SSH_OPTIONS = [
    "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=2",
]
Run = Callable[..., subprocess.CompletedProcess[str]]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size}


def _write_json_x(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_manifest() -> dict[str, Any]:
    if MANIFEST.is_symlink() or not MANIFEST.is_file():
        raise ValueError("approved upload manifest is not a regular file")
    if file_sha256(MANIFEST) != MANIFEST_SHA256:
        raise ValueError("approved upload manifest SHA256 changed")
    value = json.loads(MANIFEST.read_text())
    rows = value.get("files")
    if (value.get("schema") != "cross-family-mechanism-cuda-staging-upload/v1"
            or value.get("remote_incoming_root") != str(REMOTE_INCOMING)
            or value.get("remote_destination_root") != str(REMOTE_DESTINATION)
            or not isinstance(rows, list) or len(rows) != 35
            or value.get("total_bytes") != 9_968_490_500
            or value.get("kind_counts") != {
                "capture_shard": 24, "mapper_checkpoint": 1, "qwen_artifact": 10,
            }):
        raise ValueError("approved upload manifest closure changed")
    if {row.get("remote_path") for row in rows} != {
        str(REMOTE_DESTINATION / row["remote_relative_path"]) for row in rows
    }:
        raise ValueError("approved remote destination mapping changed")
    if len({row["remote_relative_path"] for row in rows}) != 35:
        raise ValueError("approved upload manifest has duplicate paths")
    return value


def _verify_local(run: Run) -> dict[str, Any]:
    command = [sys.executable, str(STAGING), "--manifest", str(MANIFEST),
               "--mode", "verify-local"]
    completed = run(command, check=True, capture_output=True, text=True, timeout=900)
    result = json.loads(completed.stdout)
    if result != {"bytes": 9_968_490_500, "files": 35, "verified": True}:
        raise ValueError("local staging verification returned unexpected closure")
    return result


def dry_run(*, run: Run = subprocess.run) -> dict[str, Any]:
    manifest = _load_manifest()
    local = _verify_local(run)
    return {
        "mode": "dry-run", "network_used": False, "host": HOST,
        "remote_root": str(REMOTE_ROOT), "files": local["files"],
        "bytes": local["bytes"], "parallel_copies": PARALLEL_COPIES,
        "required_remote_free_bytes": RESERVE_BYTES + 2 * manifest["total_bytes"],
        "manifest": binding(MANIFEST), "staging_script": binding(STAGING),
    }


def _ssh_command() -> list[str]:
    return ["ssh", *SSH_OPTIONS, f"{REMOTE_USER}@{HOST}"]


def _scp_command(source: str, destination: str) -> list[str]:
    return ["scp", *SSH_OPTIONS, "--", source, destination]


def _remote_preflight_script(manifest: Mapping[str, Any]) -> str:
    directories = sorted({
        str(PurePosixPath(row["remote_relative_path"]).parent)
        for row in manifest["files"] if PurePosixPath(row["remote_relative_path"]).parent != PurePosixPath(".")
    })
    required = RESERVE_BYTES + 2 * int(manifest["total_bytes"])
    return f'''import json, os, pathlib, shutil
root = pathlib.Path({str(REMOTE_ROOT)!r})
incoming = pathlib.Path({str(REMOTE_INCOMING)!r})
destination = pathlib.Path({str(REMOTE_DESTINATION)!r})
receipt = pathlib.Path({str(REMOTE_RECEIPT)!r})
required = {required}
if any(os.path.lexists(path) for path in (root, incoming, destination, receipt)):
    raise RuntimeError("remote task root or output already exists")
parent = root.parent
if parent.is_symlink() or not parent.is_dir() or parent.resolve() != parent:
    raise RuntimeError("remote task parent is unsafe")
free = shutil.disk_usage(parent).free
if free < required:
    raise RuntimeError(f"remote staging admission failed: free={{free}}, required={{required}}")
root.mkdir(mode=0o700)
incoming.mkdir(mode=0o700)
for relative in {directories!r}:
    (incoming / relative).mkdir(parents=True, exist_ok=False)
print(json.dumps({{"free_bytes": free, "required_bytes": required,
                  "root_created": str(root), "incoming_created": str(incoming)}}))
'''


class Progress:
    def __init__(self, path: Path) -> None:
        self._stream = path.open("x")
        self._lock = threading.Lock()

    def append(self, value: Mapping[str, Any]) -> None:
        with self._lock:
            self._stream.write(json.dumps(dict(value), sort_keys=True) + "\n")
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def close(self) -> None:
        self._stream.close()


def _copy_one(row: Mapping[str, Any], progress: Progress, run: Run) -> dict[str, Any]:
    relative = row["remote_relative_path"]
    source = row["local_resolved_path"]
    destination = f"{REMOTE_USER}@{HOST}:{REMOTE_INCOMING / relative}"
    started = time.time()
    progress.append({"event": "copy-start", "relative_path": relative, "bytes": row["bytes"],
                     "sha256": row["sha256"], "started_unix": started})
    try:
        completed = run(_scp_command(source, destination), check=True, capture_output=True,
                        text=True, timeout=7200)
    except BaseException as error:
        progress.append({"event": "copy-failed", "relative_path": relative,
                         "finished_unix": time.time(), "error_type": type(error).__name__,
                         "error": str(error)})
        raise
    result = {"event": "copy-complete", "relative_path": relative, "bytes": row["bytes"],
              "sha256": row["sha256"], "started_unix": started,
              "finished_unix": time.time(), "returncode": completed.returncode}
    progress.append(result)
    return result


def _validate_receipt(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if (value.get("schema") != "cross-family-mechanism-cuda-input-staging/v1"
            or value.get("host") != HOST
            or value.get("destination_root") != str(REMOTE_DESTINATION)
            or value.get("verified_files") != 35
            or value.get("verified_bytes") != 9_968_490_500
            or value.get("exact_staged_closure") is not True
            or value.get("all_file_hashes_and_sizes_verified") is not True
            or value.get("exclusive_destination") is not True
            or value.get("gpu_started") is not False
            or value.get("model_loaded") is not False
            or value.get("manifest", {}).get("sha256") != MANIFEST_SHA256
            or value.get("staging_script", {}).get("sha256") != file_sha256(STAGING)):
        raise ValueError("retrieved staging receipt is invalid")
    return value


def execute(*, run: Run = subprocess.run, artifact_dir: Path = HERE) -> dict[str, Any]:
    manifest = _load_manifest()
    local = _verify_local(run)
    start_path = artifact_dir / LOCAL_START.name
    progress_path = artifact_dir / LOCAL_PROGRESS.name
    exit_path = artifact_dir / LOCAL_EXIT.name
    receipt_path = artifact_dir / LOCAL_RECEIPT.name
    for path in (start_path, progress_path, exit_path, receipt_path):
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite local upload artifact: {path}")
    started = time.time()
    required = RESERVE_BYTES + 2 * manifest["total_bytes"]
    remote_artifacts = [
        str(REMOTE_ROOT), str(REMOTE_INCOMING), str(REMOTE_MANIFEST), str(REMOTE_STAGING),
        str(REMOTE_DESTINATION), str(REMOTE_RECEIPT),
    ]
    _write_json_x(start_path, {
        "schema": "cross-family-mechanism-cuda-input-upload-start/v1",
        "started_unix": started, "host": HOST, "remote_user": REMOTE_USER,
        "remote_artifacts": remote_artifacts, "files": local["files"], "bytes": local["bytes"],
        "required_remote_free_bytes": required, "reserve_bytes": RESERVE_BYTES,
        "parallel_copies": PARALLEL_COPIES, "manifest": binding(MANIFEST),
        "staging_script": binding(STAGING), "automatic_retry": False,
        "gpu_started": False, "model_loaded": False,
    })
    progress = Progress(progress_path)
    status = "failed"
    error_record: dict[str, Any] | None = None
    receipt_binding: dict[str, Any] | None = None
    try:
        preflight = run(_ssh_command() + ["python3", "-"], input=_remote_preflight_script(manifest),
                        check=True, capture_output=True, text=True, timeout=120)
        admission = json.loads(preflight.stdout)
        if admission.get("required_bytes") != required or admission.get("free_bytes", 0) < required:
            raise ValueError("remote preflight returned invalid admission")
        progress.append({"event": "remote-preflight-complete", "time": time.time(), **admission})
        support = [(MANIFEST, REMOTE_MANIFEST), (STAGING, REMOTE_STAGING)]
        for source, remote in support:
            run(_scp_command(str(source), f"{REMOTE_USER}@{HOST}:{remote}"), check=True,
                capture_output=True, text=True, timeout=300)
            progress.append({"event": "support-copy-complete", "time": time.time(),
                             "remote_path": str(remote), **binding(source)})
        failures: list[BaseException] = []
        with ThreadPoolExecutor(max_workers=PARALLEL_COPIES) as pool:
            futures = [pool.submit(_copy_one, row, progress, run) for row in manifest["files"]]
            for future in as_completed(futures):
                try:
                    future.result()
                except BaseException as error:
                    failures.append(error)
        if failures:
            raise RuntimeError(f"{len(failures)} input copy operation(s) failed; no retry") from failures[0]
        stage_command = _ssh_command() + [
            "python3", str(REMOTE_STAGING), "--manifest", str(REMOTE_MANIFEST),
            "--mode", "stage", "--host", HOST, "--incoming-root", str(REMOTE_INCOMING),
            "--destination-root", str(REMOTE_DESTINATION), "--receipt", str(REMOTE_RECEIPT),
        ]
        staged = run(stage_command, check=True, capture_output=True, text=True, timeout=1800)
        staged_result = json.loads(staged.stdout)
        if staged_result != {"bytes": manifest["total_bytes"], "files": 35, "verified": True}:
            raise ValueError("remote staging returned unexpected closure")
        progress.append({"event": "remote-staging-complete", "time": time.time(), **staged_result})
        run(_scp_command(f"{REMOTE_USER}@{HOST}:{REMOTE_RECEIPT}", str(receipt_path)),
            check=True, capture_output=True, text=True, timeout=300)
        _validate_receipt(receipt_path)
        receipt_binding = binding(receipt_path)
        progress.append({"event": "receipt-retrieved", "time": time.time(), **receipt_binding})
        status = "done"
        return {"status": status, "host": HOST, "files": 35,
                "bytes": manifest["total_bytes"], "receipt": receipt_binding}
    except BaseException as error:
        error_record = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        progress.append({"event": "upload-terminal", "time": time.time(), "status": status,
                         "error": error_record})
        progress.close()
        _write_json_x(exit_path, {
            "schema": "cross-family-mechanism-cuda-input-upload-exit/v1",
            "started_unix": started, "finished_unix": time.time(), "status": status,
            "host": HOST, "files": 35, "bytes": manifest["total_bytes"],
            "remote_artifacts": remote_artifacts, "receipt": receipt_binding,
            "error": error_record, "automatic_retry": False,
            "gpu_started": False, "model_loaded": False,
        })


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    result = dry_run() if args.dry_run else execute()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
