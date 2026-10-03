#!/usr/bin/env python3
"""Admit and supervise the frozen diversity held-out evaluation phase."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TextIO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CHILD_TIMEOUT_SECONDS = 21600
SUPERVISOR_TIMEOUT_SECONDS = 21900
PROCESS_GROUP_GRACE_SECONDS = 30


def verify_file_binding(binding: Any, label: str) -> Path:
    if not isinstance(binding, dict) or not {"path", "bytes", "sha256"} <= set(binding):
        raise ValueError(f"{label} binding is invalid")
    path = Path(binding["path"])
    if not path.is_absolute():
        path = ROOT / path
    if (not path.is_file() or path.stat().st_size != binding["bytes"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != binding["sha256"]):
        raise ValueError(f"{label} binding changed")
    return path.resolve()


def _module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("diversity_heldout_launcher_old", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_record(stream: TextIO, value: Any) -> None:
    json.dump(value, stream, indent=2)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())


def reserve_artifacts(stack: ExitStack, output_name: str) -> dict[str, TextIO]:
    paths = {name: HERE / f"{output_name}-{suffix}" for name, suffix in
             {"log": "supervisor.log", "launch": "launch.json", "exit": "supervisor-exit.json"}.items()}
    if any(path.exists() for path in paths.values()):
        raise ValueError("exclusive supervisor artifacts already exist")
    return {name: stack.enter_context(path.open("x")) for name, path in paths.items()}


def admit_evaluation(protocol: dict[str, Any], output: Path) -> dict[str, int]:
    free = shutil.disk_usage(output.parent if output.parent.exists() else ROOT).free
    required = protocol["evaluation_storage_budget"]["phase_peak_bytes"]
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None:
        raise RuntimeError("cannot parse evaluation memory admission")
    memory = int(match.group(1))
    if free < required or memory < protocol["min_memory_free_percent"]:
        raise RuntimeError(f"evaluation admission failed: free={free}/{required}, memory={memory}%")
    return {"free_bytes": free, "required_bytes": required, "memory_free_percent": memory}


def process_group_alive(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
        return True
    except ProcessLookupError:
        return False


def wait_for_process_group_exit(process_group: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while process_group_alive(process_group):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def reap_owned_process_group(process: Any, process_group: int) -> None:
    if process_group != process.pid:
        raise RuntimeError("refusing to signal a process group not owned by this launch")
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=PROCESS_GROUP_GRACE_SECONDS)
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
        pass
    if not wait_for_process_group_exit(process_group, PROCESS_GROUP_GRACE_SECONDS):
        try:
            os.killpg(process_group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=PROCESS_GROUP_GRACE_SECONDS)
        except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
            pass
    if not wait_for_process_group_exit(process_group, PROCESS_GROUP_GRACE_SECONDS):
        raise RuntimeError("owned evaluation process group could not be reaped")


def supervise(process: Any, streams: dict[str, TextIO], record: dict[str, Any],
              old: Any, protocol: dict[str, Any]) -> int:
    process_group = record["driver_process_group"]
    if process_group != process.pid:
        raise RuntimeError("driver process group is not launch-owned")
    launch_error = None
    try:
        write_record(streams["launch"], record)
    except OSError as error:
        launch_error = repr(error)
    wait_error = None
    try:
        code = process.wait(timeout=SUPERVISOR_TIMEOUT_SECONDS)
    except BaseException as error:
        wait_error = repr(error)
        reap_owned_process_group(process, process_group)
        code = 1
    if process_group_alive(process_group):
        reap_owned_process_group(process, process_group)
        wait_error = wait_error or "owned process group survived driver exit"
        code = 1
    release_conflicts = old._process_conflicts(protocol["conflict_process_patterns"])
    release = {"owned_driver_returned": True, "conflicts_after": release_conflicts,
               "released": wait_error is None and code == 0 and not release_conflicts}
    final_code = code if not release_conflicts and launch_error is None and wait_error is None else 1
    exit_error = None
    try:
        write_record(streams["exit"], {**record, "finished_unix": time.time(),
                     "exit_code": final_code, "driver_exit_code": code,
                     "launch_record_error": launch_error, "driver_wait_error": wait_error,
                     "process_release": release})
    except OSError as error:
        exit_error = repr(error)
    return 1 if exit_error is not None else final_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    old_path = verify_file_binding(protocol["old_driver"], "old driver")
    old = _module(old_path)
    old._binding(protocol["old_driver"], "old driver")
    runner = old._binding(protocol["runner"], "runner")
    if old._binding(protocol["supervisor"], "supervisor") != Path(__file__).resolve():
        raise ValueError("supervisor binding does not name this launcher")
    review = json.loads(args.review.read_text())
    if review.get("verdict") != "APPROVE_CPU_READINESS" or review.get("protocol_sha256") != old.file_sha(args.protocol):
        raise ValueError("independent review does not approve this exact protocol")
    output = ROOT / protocol["output_root"]
    if output.exists():
        raise ValueError("exclusive experiment output already exists")
    lock = old._open_canonical_lock(protocol)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        conflicts = old._process_conflicts(protocol["conflict_process_patterns"])
        if conflicts:
            raise RuntimeError(f"conflicting research processes: {conflicts}")
        admission = admit_evaluation(protocol, output)
        command = [sys.executable, "-u", str(runner), "--run", "--protocol", str(args.protocol.resolve()),
                   "--output", str(output), "--lock-fd", str(lock.fileno())]
        environment = os.environ.copy()
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
        protocol_sha = old.file_sha(args.protocol)
        review_sha = old.file_sha(args.review)
        started = time.time()
        base_record = {"schema": "cross-family-diversity-heldout-launch/v1", "supervisor_pid": os.getpid(),
                       "started_unix": started, "command": command,
                       "protocol_sha256": protocol_sha, "review_sha256": review_sha,
                       "admission": admission, "quality_certified": False}
        with ExitStack() as stack:
            streams = reserve_artifacts(stack, output.name)
            try:
                process = subprocess.Popen(
                    command, cwd=ROOT, env=environment, stdout=streams["log"],
                    stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), start_new_session=True,
                )
            except BaseException as error:
                record = {
                    **base_record, "driver_pid": None, "driver_process_group": None,
                    "supervisor_timeout_seconds": SUPERVISOR_TIMEOUT_SECONDS,
                    "spawn_error": repr(error),
                }
                write_record(streams["launch"], record)
                write_record(streams["exit"], {
                    **record, "finished_unix": time.time(), "exit_code": 1,
                    "driver_exit_code": None,
                    "process_release": {"owned_driver_returned": False,
                                        "conflicts_after": [], "released": True},
                })
                return 1
            try:
                record = {**base_record, "driver_pid": process.pid,
                          "driver_process_group": process.pid,
                          "supervisor_timeout_seconds": SUPERVISOR_TIMEOUT_SECONDS}
                return supervise(process, streams, record, old, protocol)
            except BaseException:
                reap_owned_process_group(process, process.pid)
                raise
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
