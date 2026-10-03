#!/usr/bin/env python3
"""Hold the canonical local GPU lock while the frozen two-stage experiment runs."""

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


def write_record(stream: TextIO, value: Any) -> None:
    json.dump(value, stream, indent=2)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())


def reserve_artifacts(stack: ExitStack, output_name: str) -> dict[str, TextIO]:
    paths = {"log": HERE / f"{output_name}.log",
             "launch": HERE / f"{output_name}-launch.json",
             "exit": HERE / f"{output_name}-supervisor-exit.json"}
    if any(path.exists() for path in paths.values()):
        raise ValueError("exclusive supervisor artifacts already exist")
    # Reserve every artifact before Popen; a partial reservation never starts work.
    return {name: stack.enter_context(path.open("x")) for name, path in paths.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    old_path = ROOT / protocol["old_driver"]["path"]
    spec = importlib.util.spec_from_file_location("frozen_memory_admission", old_path)
    assert spec is not None and spec.loader is not None
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old._binding(protocol["old_driver"], "old driver")
    if old._binding(protocol["supervisor"], "supervisor") != Path(__file__).resolve():
        raise ValueError("supervisor binding does not name this launcher")
    for binding in protocol["preparation_files"]:
        old._binding(binding, "preparation")
    review = json.loads(args.review.read_text())
    if review["verdict"] != "APPROVE_CPU_READINESS" or review["protocol_sha256"] != old.file_sha(args.protocol):
        raise ValueError("review does not approve this exact protocol")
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
        runner = old._binding(protocol["launcher"], "runner")
        command = [sys.executable, "-u", str(runner), "--run", "--protocol",
                   str(args.protocol.resolve()), "--output", str(output),
                   "--lock-fd", str(lock.fileno())]
        environment = os.environ.copy()
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                           USE_TF="0", USE_FLAX="0")
        with ExitStack() as artifacts:
            streams = reserve_artifacts(artifacts, output.name)
            process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                       stdout=streams["log"], stderr=subprocess.STDOUT,
                                       pass_fds=(lock.fileno(),))
            record = {"schema": "long-context-curriculum-launch/v1",
                      "supervisor_pid": os.getpid(), "driver_pid": process.pid,
                      "started_unix": time.time(), "command": command,
                      "protocol_sha256": old.file_sha(args.protocol),
                      "review_sha256": old.file_sha(args.review), "admission": admission,
                      "quality_certified": False}
            print(json.dumps(record), flush=True)
            record_error = None
            try:
                write_record(streams["launch"], record)
            except OSError as error:
                # Keep supervising the owned runner if recording fails after spawn.
                record_error = repr(error)
                print(json.dumps({"supervisor_record_error": record_error}), flush=True)
            code = process.wait()
            write_record(streams["exit"], {**record, "finished_unix": time.time(),
                         "exit_code": code, "launch_record_error": record_error})
            print(json.dumps({"driver_exit_code": code}), flush=True)
            return code if record_error is None else 1
    finally:
        # Closing does not unlock the shared open description while a child lives.
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
