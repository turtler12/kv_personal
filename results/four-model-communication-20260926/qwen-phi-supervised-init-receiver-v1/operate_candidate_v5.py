"""Bounded local operator for the supervised-initialization receiver study."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/qwen-phi-supervised-init-receiver-v1-candidate-v5"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"
REMOTE_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
HOSTS = {"gh200": "192.222.58.253"}
SSH_OPTIONS = (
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
)
MAX_METADATA_BYTES = 200 * 1024 * 1024
METADATA_SUFFIXES = {".json", ".jsonl", ".log"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _safe_name(name: str) -> bool:
    return (
        bool(name)
        and name not in {".", ".."}
        and Path(name).name == name
        and "/" not in name
    )


def _local_bundle(worker: str) -> tuple[dict[str, Any], str, str, str]:
    manifest_path = ROOT / "upload-manifest-v1.json"
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    protocol_path = ROOT / f"protocol-{worker}-v1.json"
    manifest = _json(manifest_path)
    files = manifest.get("files")
    if (
        manifest.get("schema") != "supervised-init-receiver-upload/v1"
        or manifest.get("remote_directory") != str(REMOTE_CODE)
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or not 20 <= len(files) <= 64
    ):
        raise ValueError("invalid local upload manifest")
    expected: dict[str, dict[str, Any]] = {}
    for name, binding in files.items():
        if (
            not isinstance(name, str)
            or not _safe_name(name)
            or not isinstance(binding, dict)
        ):
            raise ValueError("unsafe manifest entry")
        local = ROOT / "upload-v1" / name
        if local.is_symlink() or not local.is_file():
            raise ValueError(f"missing regular staged file: {name}")
        if set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError(f"unexpected binding fields: {name}")
        if (
            binding["path"] != str(REMOTE_CODE / name)
            or type(binding["bytes"]) is not int
            or binding["bytes"] != local.stat().st_size
            or binding["sha256"] != _sha256(local)
        ):
            raise ValueError(f"staged file binding mismatch: {name}")
        expected[name] = binding
    if (
        protocol_path.name not in expected
        or _sha256(protocol_path) != expected[protocol_path.name]["sha256"]
    ):
        raise ValueError("protocol is not the exact staged protocol")
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != set(expected):
            raise ValueError("archive member set mismatch")
        for member in members:
            if not member.isfile() or not _safe_name(member.name):
                raise ValueError(f"unsafe archive member: {member.name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"unreadable archive member: {member.name}")
            payload = stream.read()
            binding = expected[member.name]
            if (
                len(payload) != binding["bytes"]
                or hashlib.sha256(payload).hexdigest() != binding["sha256"]
            ):
                raise ValueError(f"archive member binding mismatch: {member.name}")
    protocol = _json(protocol_path)
    if protocol.get("worker_id") != worker:
        raise ValueError("worker protocol mismatch")
    return (
        manifest,
        _sha256(manifest_path),
        _sha256(archive_path),
        _sha256(protocol_path),
    )


def _remote_command(
    worker: str, argv: list[str], *, timeout: int = 120, binary: bool = False
) -> subprocess.CompletedProcess[Any]:
    command = " ".join(shlex.quote(item) for item in argv)
    return subprocess.run(
        ["ssh", *SSH_OPTIONS, f"ubuntu@{HOSTS[worker]}", command],
        check=True,
        capture_output=True,
        text=not binary,
        timeout=timeout,
    )


def _remote_python(
    worker: str,
    script: str,
    arguments: list[str] | None = None,
    *,
    timeout: int = 120,
    binary: bool = False,
) -> subprocess.CompletedProcess[Any]:
    return _remote_command(
        worker,
        [REMOTE_PYTHON, "-c", script, *(arguments or [])],
        timeout=timeout,
        binary=binary,
    )


REMOTE_PREPARE = r"""
import pathlib, sys
root = pathlib.Path(sys.argv[1])
if root.is_symlink(): raise RuntimeError("study parent is a symlink")
if root.exists():
    if not root.is_dir(): raise RuntimeError("study parent is not a directory")
    entries = list(root.iterdir())
    if any(x.name != "resource-smoke-v1" or not x.is_dir() or x.is_symlink() for x in entries):
        raise RuntimeError("study parent already contains a full-run payload or unexpected entry")
else:
    root.mkdir(parents=False, exist_ok=False)
with (root / ".full-upload-claimed-v1").open("x") as stream:
    stream.write("supervised-init-receiver-upload/v1\n")
"""


REMOTE_VERIFY = r"""
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1]); code = pathlib.Path(sys.argv[2]); wanted = sys.argv[3]
manifest_path = root / "upload-manifest-v1.json"
if not manifest_path.is_file() or manifest_path.is_symlink(): raise RuntimeError("manifest missing")
if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != wanted: raise RuntimeError("manifest hash mismatch")
m = json.loads(manifest_path.read_text())
if m.get("schema") != "supervised-init-receiver-upload/v1" or m.get("remote_directory") != str(code) or m.get("contains_tensors") is not False: raise RuntimeError("manifest contract mismatch")
files = m.get("files")
if not isinstance(files, dict) or not 20 <= len(files) <= 64: raise RuntimeError("manifest file count mismatch")
for name, binding in files.items():
    if not name or pathlib.PurePath(name).name != name or "/" in name: raise RuntimeError("unsafe filename")
    path = code / name
    if not path.is_file() or path.is_symlink(): raise RuntimeError("installed file missing: " + name)
    if binding != {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}: raise RuntimeError("installed binding mismatch: " + name)
print(json.dumps({"verified": True, "files": len(files), "manifest_sha256": wanted}, sort_keys=True))
"""


def _verify_remote(worker: str, manifest_sha: str) -> dict[str, Any]:
    result = _remote_python(
        worker, REMOTE_VERIFY, [str(REMOTE_ROOT), str(REMOTE_CODE), manifest_sha]
    )
    return json.loads(result.stdout)


def upload(worker: str) -> None:
    manifest, manifest_sha, archive_sha, protocol_sha = _local_bundle(worker)
    _remote_python(worker, REMOTE_PREPARE, [str(REMOTE_ROOT)])
    archive = ROOT / "code-config-data-v1.tar.gz"
    manifest_path = ROOT / "upload-manifest-v1.json"
    subprocess.run(
        [
            "scp",
            *SSH_OPTIONS,
            str(archive),
            str(manifest_path),
            f"ubuntu@{HOSTS[worker]}:{REMOTE_ROOT}/",
        ],
        check=True,
        timeout=300,
    )
    install = r"""
import hashlib, json, pathlib, sys, tarfile
root = pathlib.Path(sys.argv[1]); code = pathlib.Path(sys.argv[2]); manifest_sha, archive_sha = sys.argv[3:5]
mp = root / "upload-manifest-v1.json"; ap = root / "code-config-data-v1.tar.gz"
if hashlib.sha256(mp.read_bytes()).hexdigest() != manifest_sha: raise RuntimeError("manifest transfer mismatch")
if hashlib.sha256(ap.read_bytes()).hexdigest() != archive_sha: raise RuntimeError("archive transfer mismatch")
m = json.loads(mp.read_text()); files = m.get("files")
if m.get("schema") != "supervised-init-receiver-upload/v1" or m.get("remote_directory") != str(code) or m.get("contains_tensors") is not False or not isinstance(files, dict) or not 20 <= len(files) <= 64: raise RuntimeError("manifest contract mismatch")
with tarfile.open(ap, "r:gz") as tar:
    members = tar.getmembers()
    if len(members) != len(files) or {x.name for x in members} != set(files): raise RuntimeError("archive member mismatch")
    if any(not x.isfile() or pathlib.PurePath(x.name).name != x.name or "/" in x.name for x in members): raise RuntimeError("unsafe archive member")
    code.mkdir(exist_ok=False)
    for member in members:
        source = tar.extractfile(member)
        if source is None: raise RuntimeError("unreadable archive member")
        payload = source.read(); binding = files[member.name]; target = code / member.name
        if binding != {"path": str(target), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}: raise RuntimeError("archive binding mismatch")
        with target.open("xb") as stream: stream.write(payload)
print(json.dumps({"installed": True, "archive_sha256": archive_sha, "manifest_sha256": manifest_sha, "files": len(files)}, sort_keys=True))
"""
    result = _remote_python(
        worker,
        install,
        [str(REMOTE_ROOT), str(REMOTE_CODE), manifest_sha, archive_sha],
        timeout=300,
    )
    verified = _verify_remote(worker, manifest_sha)
    print(
        json.dumps(
            {
                "worker": worker,
                "protocol_sha256": protocol_sha,
                "install": json.loads(result.stdout),
                "verification": verified,
                "manifest_files": len(manifest["files"]),
            },
            sort_keys=True,
        )
    )


def _cpu_preflight(worker: str, protocol_sha: str) -> dict[str, Any]:
    protocol = REMOTE_CODE / f"protocol-{worker}-v1.json"
    result = _remote_command(
        worker,
        [
            REMOTE_PYTHON,
            "-u",
            str(REMOTE_CODE / "cpu_preflight.py"),
            "--protocol",
            str(protocol),
            "--sha256",
            protocol_sha,
        ],
        timeout=300,
    )
    receipt = json.loads(result.stdout)
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "multisource-receiver-cpu-preflight/v1"
        or receipt.get("input_protocol_sha256") != protocol_sha
        or receipt.get("cuda_initialized") is not False
        or receipt.get("gpu_started") is not False
        or receipt.get("local_path_relocation_only") is not False
    ):
        raise ValueError("remote CPU preflight receipt is invalid")
    return receipt


def validate(worker: str) -> None:
    _manifest, manifest_sha, _archive_sha, protocol_sha = _local_bundle(worker)
    installed = _verify_remote(worker, manifest_sha)
    receipt = _cpu_preflight(worker, protocol_sha)
    print(
        json.dumps(
            {
                "worker": worker,
                "installed": installed,
                "driver": receipt,
            },
            sort_keys=True,
        )
    )


def run(worker: str) -> None:
    _manifest, manifest_sha, _archive_sha, protocol_sha = _local_bundle(worker)
    _verify_remote(worker, manifest_sha)
    _cpu_preflight(worker, protocol_sha)
    protocol = REMOTE_CODE / f"protocol-{worker}-v1.json"
    result = _remote_command(
        worker,
        [
            REMOTE_PYTHON,
            "-u",
            str(REMOTE_CODE / "queue_job.py"),
            "--protocol",
            str(protocol),
            "--sha256",
            protocol_sha,
        ],
        timeout=120,
    )
    print(result.stdout.strip())


def status(worker: str) -> None:
    script = r"""
import json, pathlib, subprocess, sys
parent = pathlib.Path(sys.argv[1]); run = parent / "run-v1"
answer = {}
for name in ("dispatch.json", "monitor-launch.json", "launch.json", "exit.json"):
    path = parent / name
    answer[name[:-5]] = json.loads(path.read_text()) if path.is_file() else None
for name in ("RUN.json", "WORK-COMPLETE.json", "FAILED.json"):
    path = run / name
    answer[name[:-5]] = json.loads(path.read_text()) if path.is_file() else None
progress = run / "resource-observations.jsonl"
answer["latest_progress"] = None
if progress.is_file():
    lines = [line for line in progress.read_text().splitlines() if line.strip()]
    if lines: answer["latest_progress"] = json.loads(lines[-1])
apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
answer["gpu_owners"] = [line.strip() for line in apps.stdout.splitlines() if line.strip()]
print(json.dumps(answer, sort_keys=True))
"""
    parent = REMOTE_ROOT / "attempt-v1" / worker
    result = _remote_python(worker, script, [str(parent)])
    print(result.stdout.strip())


def collect(worker: str) -> None:
    _manifest, manifest_sha, _archive_sha, protocol_sha = _local_bundle(worker)
    _verify_remote(worker, manifest_sha)
    script = r"""
import io, pathlib, sys, tarfile
parent = pathlib.Path(sys.argv[1]); limit = int(sys.argv[2])
if not (parent / "exit.json").is_file(): raise RuntimeError("exit receipt is not present")
allowed = {".json", ".jsonl", ".log"}; files = []
for path in sorted(parent.rglob("*")):
    if path.is_symlink(): raise RuntimeError("symlink in output tree")
    if path.is_file() and path.suffix in allowed and "samples" not in path.relative_to(parent).parts:
        files.append(path)
total = sum(path.stat().st_size for path in files)
if total > limit: raise RuntimeError("metadata exceeds collection bound")
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tar:
    for path in files: tar.add(path, arcname=str(path.relative_to(parent)), recursive=False)
"""
    parent = REMOTE_ROOT / "attempt-v1" / worker
    result = _remote_python(
        worker, script, [str(parent), str(MAX_METADATA_BYTES)], timeout=600, binary=True
    )
    payload = result.stdout
    if len(payload) > MAX_METADATA_BYTES:
        raise RuntimeError("compressed metadata archive exceeds collection bound")
    destination = ROOT / "retrieved-v1" / worker
    destination.mkdir(parents=True, exist_ok=False)
    archive_path = destination / "metadata.tar.gz"
    archive_path.write_bytes(payload)
    bindings: dict[str, dict[str, Any]] = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            relative = Path(member.name)
            if (
                not member.isfile()
                or relative.is_absolute()
                or ".." in relative.parts
                or "samples" in relative.parts
                or relative.suffix not in METADATA_SUFFIXES
            ):
                raise RuntimeError(f"unsafe collected member: {member.name}")
            total += member.size
            if total > MAX_METADATA_BYTES:
                raise RuntimeError("expanded metadata exceeds collection bound")
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"unreadable collected member: {member.name}")
            data = source.read()
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            bindings[member.name] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    receipt = {
        "schema": "selected-layer-metadata-retrieval/v1",
        "worker": worker,
        "protocol_sha256": protocol_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": hashlib.sha256(payload).hexdigest(),
        "archive_bytes": len(payload),
        "expanded_bytes": total,
        "contains_tensors": False,
        "files": bindings,
    }
    (destination / "retrieval-receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(receipt, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, choices=sorted(HOSTS))
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument(
        "action", choices=("upload", "validate", "run", "status", "collect")
    )
    args = parser.parse_args()
    globals()["ROOT"] = args.bundle_dir.resolve()
    globals()[args.action](args.worker)


if __name__ == "__main__":
    main()
