"""Local bounded capacity waiter for the accepted H100 recovery operator."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
from types import ModuleType
from typing import Any, Callable, Mapping


HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
OPERATOR = BUNDLE / "operate_recovery.py"
WORKER = "h100"
TARGET_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
PROTECTED_PID = 68068
MINIMUM_FREE_MIB = 51_200
LOCK_PATH = "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock"
LOCK_DEVICE = 64_769
LOCK_INODE = 30_718_008
MAX_WAIT_SECONDS = 7_200
MIN_POLL_SECONDS = 60
LOCAL_SINGLETON = Path("/private/tmp/phi-granite-receiver-spec-capacity-wait.lock")
PINS = {
    "operator": "afe3a4486f6be676f9e91a8e95eb5388b9c8db39e78b352244b751e94a286c66",
    "protocol": "f356db173f72c1d033aee0c4de48d7c7857ffbe303af62276acd03ce0f377f0c",
    "archive": "10dde95419eb24a051bc4e2577676606656a5cdfe9c456ebad0e3fdaa35906c6",
    "manifest": "79a62d8ee7eb5329e9055c6527b1dd7441ef6d5f56223926fc6c9416fb2109b6",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class CapacityWaitError(RuntimeError):
    """Raised when the bounded waiter cannot safely hand off to the operator."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pins(bundle: Path = BUNDLE) -> None:
    observed = {
        "operator": sha256(bundle / "operate_recovery.py"),
        "protocol": sha256(bundle / "protocol-h100-v1.json"),
        "archive": sha256(bundle / "code-config-data-v1.tar.gz"),
        "manifest": sha256(bundle / "upload-manifest-v1.json"),
    }
    if observed != PINS:
        raise CapacityWaitError("accepted operator bundle changed")


def load_operator(path: Path = OPERATOR) -> ModuleType:
    spec = importlib.util.spec_from_file_location("accepted_recovery_operator", path)
    if spec is None or spec.loader is None:
        raise CapacityWaitError("accepted operator cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SNAPSHOT_SCRIPT = r"""
import fcntl, json, os, pathlib, subprocess, sys, time
uuid, protected, lock_name, device, inode, parent_name = sys.argv[1:7]
protected_pid = int(protected); expected_device = int(device); expected_inode = int(inode)
gpus = subprocess.run(
    ["nvidia-smi", "--id=" + uuid, "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
    check=True, capture_output=True, text=True,
)
gpu_rows = []
for line in gpus.stdout.splitlines():
    if line.strip():
        key, free = [item.strip() for item in line.split(",", 1)]
        gpu_rows.append({"uuid": key, "free_mib": int(free)})
apps = subprocess.run(
    ["nvidia-smi", "--id=" + uuid, "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
    check=True, capture_output=True, text=True,
)
compute = []
for line in apps.stdout.splitlines():
    if line.strip():
        key, pid, used = [item.strip() for item in line.split(",", 2)]
        compute.append({"gpu_uuid": key, "pid": int(pid), "used_mib": int(used)})
try:
    os.kill(protected_pid, 0); protected_present = True
except ProcessLookupError:
    protected_present = False
lock = pathlib.Path(lock_name); stat = lock.stat(); available = False
fd = os.open(lock, os.O_RDONLY)
try:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); available = True
    except BlockingIOError:
        available = False
    finally:
        if available: fcntl.flock(fd, fcntl.LOCK_UN)
finally:
    os.close(fd)
parent = pathlib.Path(parent_name); run = parent / "run-v1"
markers = {
    "attempt_exists": parent.exists(),
    "dispatch_exists": (parent / "dispatch.json").exists(),
    "run_exists": run.exists(),
}
print(json.dumps({
    "unix": time.time(), "requested_uuid": uuid, "gpus": gpu_rows,
    "compute_apps": compute, "protected_pid": protected_pid,
    "protected_pid_present": protected_present,
    "lock": {"path": lock_name, "device": stat.st_dev, "inode": stat.st_ino,
             "expected_device": expected_device, "expected_inode": expected_inode,
             "exclusive_available": available},
    "markers": markers,
}, sort_keys=True))
"""


def query_capacity(operator: ModuleType) -> dict[str, Any]:
    parent = operator.REMOTE_ROOT / "attempt-v1" / WORKER
    result = operator._remote_python(
        WORKER,
        SNAPSHOT_SCRIPT,
        [
            TARGET_UUID,
            str(PROTECTED_PID),
            LOCK_PATH,
            str(LOCK_DEVICE),
            str(LOCK_INODE),
            str(parent),
        ],
        timeout=30,
    )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise CapacityWaitError("capacity snapshot is not an object")
    return value


def assess(value: Mapping[str, Any]) -> dict[str, Any]:
    gpus = value.get("gpus")
    apps = value.get("compute_apps")
    lock = value.get("lock")
    markers = value.get("markers")
    if (
        value.get("requested_uuid") != TARGET_UUID
        or not isinstance(gpus, list)
        or not isinstance(apps, list)
        or not isinstance(lock, dict)
        or not isinstance(markers, dict)
    ):
        raise CapacityWaitError("capacity snapshot schema changed")
    matches = [row for row in gpus if isinstance(row, dict) and row.get("uuid") == TARGET_UUID]
    if len(matches) != 1:
        return {"ready": False, "terminal": True, "reason": "wrong_gpu_uuid"}
    if any(markers.get(key) is True for key in ("attempt_exists", "dispatch_exists", "run_exists")):
        return {"ready": False, "terminal": True, "reason": "existing_attempt_marker"}
    if (
        lock.get("path") != LOCK_PATH
        or lock.get("device") != LOCK_DEVICE
        or lock.get("inode") != LOCK_INODE
        or lock.get("expected_device") != LOCK_DEVICE
        or lock.get("expected_inode") != LOCK_INODE
    ):
        return {"ready": False, "terminal": True, "reason": "lock_identity_changed"}
    target_apps = [row for row in apps if isinstance(row, dict) and row.get("gpu_uuid") == TARGET_UUID]
    if any(
        isinstance(row.get("pid"), bool)
        or not isinstance(row.get("pid"), int)
        or isinstance(row.get("used_mib"), bool)
        or not isinstance(row.get("used_mib"), int)
        or row["used_mib"] < 0
        for row in target_apps
    ):
        raise CapacityWaitError("compute-owner snapshot changed")
    owners = {row["pid"] for row in target_apps}
    if not value.get("protected_pid_present") or PROTECTED_PID not in owners:
        return {"ready": False, "terminal": False, "reason": "protected_service_missing"}
    if owners != {PROTECTED_PID}:
        return {"ready": False, "terminal": False, "reason": "foreign_compute_owner"}
    free = matches[0].get("free_mib")
    if isinstance(free, bool) or not isinstance(free, int) or free < 0:
        raise CapacityWaitError("GPU free-memory snapshot changed")
    if free < MINIMUM_FREE_MIB:
        return {"ready": False, "terminal": False, "reason": "insufficient_free_memory"}
    if lock.get("exclusive_available") is not True:
        return {"ready": False, "terminal": False, "reason": "original_lock_busy"}
    return {"ready": True, "terminal": False, "reason": "capacity_ready"}


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def wait_and_run(
    receipt_dir: Path,
    *,
    max_wait_seconds: int = MAX_WAIT_SECONDS,
    poll_seconds: int = MIN_POLL_SECONDS,
    query: Callable[[ModuleType], dict[str, Any]] = query_capacity,
    launch: Callable[[ModuleType], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    bundle: Path = BUNDLE,
) -> dict[str, Any]:
    if not 0 < max_wait_seconds <= MAX_WAIT_SECONDS or poll_seconds < MIN_POLL_SECONDS:
        raise CapacityWaitError("wait or poll bound changed")
    validate_pins(bundle)
    operator = load_operator(bundle / "operate_recovery.py")
    setattr(operator, "ROOT", bundle.resolve())
    launch_once = launch or (lambda module: module.run(WORKER))
    started = clock()
    consecutive_errors = 0
    query_errors = 0
    polls = 0
    with LOCAL_SINGLETON.open("a+") as singleton:
        try:
            fcntl.flock(singleton.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CapacityWaitError("another local capacity waiter is active") from error
        receipt_dir.mkdir(parents=True, exist_ok=False)
        poll_path = receipt_dir / "polls.jsonl"
        terminal_path = receipt_dir / "terminal.json"
        with poll_path.open("x") as stream:
            while True:
                now = clock()
                if now - started > max_wait_seconds:
                    terminal = {
                        "schema": "phi-granite-receiver-capacity-wait-terminal/v1",
                        "status": "timeout",
                        "polls": polls,
                        "elapsed_seconds": now - started,
                        **FLAGS,
                    }
                    _write_json(terminal_path, terminal)
                    raise CapacityWaitError("capacity wait timed out")
                try:
                    snapshot = query(operator)
                    decision = assess(snapshot)
                    consecutive_errors = 0
                    record = {
                        "poll": polls + 1,
                        "unix": snapshot.get("unix"),
                        "decision": decision,
                        "free_mib": next(
                            (row.get("free_mib") for row in snapshot["gpus"]
                             if row.get("uuid") == TARGET_UUID),
                            None,
                        ),
                        "target_compute_pids": sorted(
                            row["pid"] for row in snapshot["compute_apps"]
                            if row.get("gpu_uuid") == TARGET_UUID
                        ),
                        "protected_pid_present": snapshot.get("protected_pid_present"),
                        "lock_exclusive_available": snapshot["lock"].get("exclusive_available"),
                        "markers": snapshot["markers"],
                    }
                except (CapacityWaitError, json.JSONDecodeError, OSError, subprocess.SubprocessError) as error:
                    consecutive_errors += 1
                    query_errors += 1
                    record = {
                        "poll": polls + 1,
                        "unix": clock(),
                        "decision": {"ready": False, "terminal": False, "reason": "query_error"},
                        "error_type": type(error).__name__,
                    }
                polls += 1
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                if consecutive_errors >= 3:
                    terminal = {
                        "schema": "phi-granite-receiver-capacity-wait-terminal/v1",
                        "status": "query_errors",
                        "polls": polls,
                        "consecutive_errors": consecutive_errors,
                        **FLAGS,
                    }
                    _write_json(terminal_path, terminal)
                    raise CapacityWaitError("three consecutive capacity query errors")
                decision = record["decision"]
                if decision["terminal"]:
                    terminal = {
                        "schema": "phi-granite-receiver-capacity-wait-terminal/v1",
                        "status": "refused",
                        "reason": decision["reason"],
                        "polls": polls,
                        **FLAGS,
                    }
                    _write_json(terminal_path, terminal)
                    raise CapacityWaitError(f"capacity handoff refused: {decision['reason']}")
                if decision["ready"]:
                    if query_errors:
                        terminal = {
                            "schema": "phi-granite-receiver-capacity-wait-terminal/v1",
                            "status": "refused",
                            "reason": "prior_query_error",
                            "polls": polls,
                            "query_errors": query_errors,
                            **FLAGS,
                        }
                        _write_json(terminal_path, terminal)
                        raise CapacityWaitError(
                            "capacity handoff refused after a prior query error"
                        )
                    validate_pins(bundle)
                    try:
                        launch_once(operator)
                    except BaseException as error:
                        terminal = {
                            "schema": "phi-granite-receiver-capacity-wait-terminal/v1",
                            "status": "operator_error",
                            "error_type": type(error).__name__,
                            "polls": polls,
                            **FLAGS,
                        }
                        _write_json(terminal_path, terminal)
                        raise
                    terminal = {
                        "schema": "phi-granite-receiver-capacity-wait-terminal/v1",
                        "status": "operator_dispatched",
                        "polls": polls,
                        "protocol_sha256": PINS["protocol"],
                        "operator_sha256": PINS["operator"],
                        **FLAGS,
                    }
                    _write_json(terminal_path, terminal)
                    return terminal
                sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--max-wait-seconds", type=int, default=MAX_WAIT_SECONDS)
    parser.add_argument("--poll-seconds", type=int, default=MIN_POLL_SECONDS)
    args = parser.parse_args()
    wait_and_run(
        args.receipt_dir,
        max_wait_seconds=args.max_wait_seconds,
        poll_seconds=args.poll_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
