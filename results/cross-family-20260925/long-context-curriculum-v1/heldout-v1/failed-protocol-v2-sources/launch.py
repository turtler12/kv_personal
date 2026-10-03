#!/usr/bin/env python3
"""Admit and supervise the single frozen local held-out MPS evaluation."""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TextIO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def _module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("heldout_launcher_old", path)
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


def reap_owned_process(process: Any) -> None:
    try:
        process.terminate()
    except (OSError, ProcessLookupError, KeyboardInterrupt):
        pass
    try:
        process.wait(timeout=30)
        return
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
        pass
    try:
        process.kill()
    except (OSError, ProcessLookupError, KeyboardInterrupt):
        pass
    try:
        process.wait(timeout=30)
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt) as error:
        raise RuntimeError("owned held-out driver could not be reaped") from error


def supervise(process: Any, streams: dict[str, TextIO], record: dict[str, Any],
              old: Any, protocol: dict[str, Any]) -> int:
    launch_error = None
    try:
        write_record(streams["launch"], record)
    except OSError as error:
        launch_error = repr(error)
    wait_error = None
    try:
        code = process.wait()
    except BaseException as error:
        wait_error = repr(error)
        reap_owned_process(process)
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
    old_path = Path(protocol["old_driver"]["path"])
    if not old_path.is_absolute():
        old_path = ROOT / old_path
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
        admission = old._admit_resources(protocol, output)
        command = [sys.executable, "-u", str(runner), "--run", "--protocol", str(args.protocol.resolve()),
                   "--output", str(output), "--lock-fd", str(lock.fileno())]
        environment = os.environ.copy()
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
        protocol_sha = old.file_sha(args.protocol)
        review_sha = old.file_sha(args.review)
        started = time.time()
        base_record = {"schema": "cross-family-heldout-launch/v1", "supervisor_pid": os.getpid(),
                       "started_unix": started, "command": command,
                       "protocol_sha256": protocol_sha, "review_sha256": review_sha,
                       "admission": admission, "quality_certified": False}
        with ExitStack() as stack:
            streams = reserve_artifacts(stack, output.name)
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=streams["log"],
                                       stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            try:
                record = {**base_record, "driver_pid": process.pid}
                return supervise(process, streams, record, old, protocol)
            except BaseException:
                reap_owned_process(process)
                raise
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
