#!/usr/bin/env python3
"""Exclusive process-group supervisor for the CUDA mechanism diagnostic."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, TextIO

REMOTE_BASE = Path("/home/ubuntu/model-mesh-20260926")
ROOT = REMOTE_BASE / "long-context-mechanism-cuda-v1"
OUTPUT = ROOT / "cuda-v1"
SUPERVISOR_TIMEOUT_SECONDS = 3_900
PROCESS_GROUP_GRACE_SECONDS = 30


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _binding(record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "sha256", "bytes"}:
        raise ValueError("launcher binding shape changed")
    path = Path(str(record["path"]))
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(REMOTE_BASE)
            or path.stat().st_size != record["bytes"] or _sha(path) != record["sha256"]):
        raise ValueError(f"launcher input changed: {path}")
    return path.resolve()


def _module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _write(stream: TextIO, value: Any) -> None:
    json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())


def _reserve(stack: ExitStack) -> dict[str, TextIO]:
    paths = {name: ROOT / f"cuda-v1-{suffix}" for name, suffix in {
        "log": "supervisor.log", "launch": "launch.json", "exit": "supervisor-exit.json",
    }.items()}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("exclusive CUDA supervisor artifacts already exist")
    return {name: stack.enter_context(path.open("x", encoding="utf-8"))
            for name, path in paths.items()}


def _process_conflicts(patterns: list[str]) -> list[dict[str, Any]]:
    conflicts = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit() or int(directory.name) == os.getpid():
            continue
        try:
            command = (directory / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
        except (FileNotFoundError, PermissionError, ProcessLookupError, UnicodeDecodeError):
            continue
        if command and any(pattern in command for pattern in patterns):
            conflicts.append({"pid": int(directory.name), "command": command})
    return sorted(conflicts, key=lambda row: row["pid"])


def _launch_admission(protocol: Mapping[str, Any], coordinator: Any, device: Any) -> dict[str, Any]:
    host = device.parse_meminfo(coordinator.read_meminfo())
    snapshot = coordinator.nvidia_snapshot(device)
    gpu = snapshot["gpu"]
    selected = [row for row in snapshot["processes"]
                if row.get("gpu_uuid") == device.EXPECTED_GPU_UUID]
    service = next((row for row in selected if row.get("pid") == device.PROTECTED_PID), None)
    if (host["free_fraction"] < 0.70 or gpu.get("index") != 1
            or gpu.get("uuid") != device.EXPECTED_GPU_UUID
            or gpu.get("driver_version") != protocol["runtime"]["driver"]
            or int(gpu.get("free_bytes", -1)) < device.PRELOAD_FREE_BYTES
            or service is None or service.get("name") != device.PROTECTED_PROCESS_NAME
            or any(row.get("pid") != device.PROTECTED_PID for row in selected)):
        raise RuntimeError("CUDA launch host/device/service admission failed")
    free = shutil.disk_usage(ROOT).free
    if free < coordinator.STAGE_FREE_BYTES:
        raise RuntimeError("CUDA launch disk admission failed")
    conflicts = _process_conflicts(protocol["conflict_process_patterns"])
    if conflicts:
        raise RuntimeError(f"conflicting research processes: {conflicts}")
    return {"host": host, "gpu": gpu, "processes": selected, "disk_free_bytes": free,
            "disk_required_bytes": coordinator.STAGE_FREE_BYTES}


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False


def _wait_group(group: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while _group_alive(group):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def reap_owned_group(process: Any, group: int) -> None:
    if group != process.pid:
        raise RuntimeError("refusing to signal a process group not owned by this launch")
    try:
        os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=PROCESS_GROUP_GRACE_SECONDS)
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
        pass
    if not _wait_group(group, PROCESS_GROUP_GRACE_SECONDS):
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=PROCESS_GROUP_GRACE_SECONDS)
        except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
            pass
    if not _wait_group(group, PROCESS_GROUP_GRACE_SECONDS):
        raise RuntimeError("owned CUDA process group could not be reaped")


def supervise(process: Any, streams: Mapping[str, TextIO], record: dict[str, Any],
              protocol: Mapping[str, Any]) -> int:
    launch_error: str | None = None
    try:
        _write(streams["launch"], record)
    except OSError as error:
        launch_error = repr(error)
    wait_error: str | None = None
    try:
        driver_code = process.wait(timeout=SUPERVISOR_TIMEOUT_SECONDS)
    except BaseException as error:
        wait_error = repr(error)
        reap_owned_group(process, process.pid)
        driver_code = 1
    if _group_alive(process.pid):
        reap_owned_group(process, process.pid)
        wait_error = wait_error or "owned process group survived driver exit"
        driver_code = 1
    conflicts = _process_conflicts(protocol["conflict_process_patterns"])
    final_code = driver_code if launch_error is None and wait_error is None and not conflicts else 1
    exit_error: str | None = None
    try:
        _write(streams["exit"], {**record, "finished_unix": time.time(),
               "exit_code": final_code, "driver_exit_code": driver_code,
               "launch_record_error": launch_error, "driver_wait_error": wait_error,
               "process_release": {"owned_driver_returned": True,
                                   "conflicts_after": conflicts,
                                   "released": final_code == 0 and not conflicts}})
    except OSError as error:
        exit_error = repr(error)
    return 1 if exit_error is not None else final_code


def spawn_and_supervise(
    command: list[str], environment: Mapping[str, str], lock_fd: int,
    streams: Mapping[str, TextIO], base: dict[str, Any], protocol: Mapping[str, Any],
    *, popen: Any = subprocess.Popen,
) -> int:
    try:
        process = popen(
            command, cwd=ROOT, env=environment, stdout=streams["log"],
            stderr=subprocess.STDOUT, pass_fds=(lock_fd,), start_new_session=True,
        )
    except BaseException as error:
        record = {**base, "driver_pid": None, "driver_process_group": None,
                  "supervisor_timeout_seconds": SUPERVISOR_TIMEOUT_SECONDS,
                  "spawn_error": repr(error)}
        _write(streams["launch"], record)
        _write(streams["exit"], {**record, "finished_unix": time.time(),
               "exit_code": 1, "driver_exit_code": None,
               "process_release": {"owned_driver_returned": False,
                                   "conflicts_after": [], "released": True}})
        return 1
    record = {**base, "driver_pid": process.pid, "driver_process_group": process.pid,
              "supervisor_timeout_seconds": SUPERVISOR_TIMEOUT_SECONDS}
    try:
        return supervise(process, streams, record, protocol)
    except BaseException:
        reap_owned_group(process, process.pid)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    args = parser.parse_args()
    protocol_raw = args.protocol.read_bytes()
    protocol = json.loads(protocol_raw)
    bindings = protocol.get("bindings", {})
    coordinator_path = _binding(bindings["coordinator"])
    launcher_path = _binding(bindings["launcher"])
    if launcher_path != Path(__file__).resolve():
        raise ValueError("launcher binding does not name this file")
    coordinator = _module("mechanism_cuda_coordinator_launch", coordinator_path)
    device = _module("mechanism_cuda_device_launch", _binding(bindings["device_adapter"]))
    coordinator.validate_protocol(args.protocol, OUTPUT, child=False)
    review = json.loads(args.review.read_text())
    if (review.get("schema") != "cross-family-mechanism-cuda-launch-review/v1"
            or review.get("verdict") != "APPROVE_CUDA_EXECUTION"
            or review.get("protocol_sha256") != hashlib.sha256(protocol_raw).hexdigest()
            or review.get("quality_certified") is not False):
        raise ValueError("independent launch review does not approve this protocol")
    if OUTPUT.exists():
        raise FileExistsError("exclusive CUDA output already exists")
    lock_path = Path(protocol["lock_path"])
    lock = lock_path.open("r+")
    try:
        stat = os.fstat(lock.fileno())
        if (stat.st_dev, stat.st_ino) != (protocol["lock_device"], protocol["lock_inode"]):
            raise ValueError("persistent lock inode changed")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission = _launch_admission(protocol, coordinator, device)
        command = [sys.executable, "-u", str(coordinator_path), "--run", "--protocol",
                   str(args.protocol.resolve()), "--output", str(OUTPUT),
                   "--lock-fd", str(lock.fileno())]
        environment = os.environ.copy()
        environment.update({
            "CUDA_VISIBLE_DEVICES": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "NVIDIA_TF32_OVERRIDE": "0", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
        })
        base = {"schema": "cross-family-mechanism-cuda-launch/v1",
                "supervisor_pid": os.getpid(), "started_unix": time.time(),
                "protocol_sha256": hashlib.sha256(protocol_raw).hexdigest(),
                "review_sha256": _sha(args.review), "command": command,
                "admission": admission, "quality_certified": False}
        with ExitStack() as stack:
            streams = _reserve(stack)
            return spawn_and_supervise(
                command, environment, lock.fileno(), streams, base, protocol,
            )
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
