#!/usr/bin/env python3
"""One local, process-bound launch with durable exit evidence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = HERE.parent / "mps-length-sweep-v1"
LAUNCH = HERE.parent / "length-sweep-v1-launch.json"
LOG = HERE.parent / "mps-length-sweep-v1.log"
EXPECTED = {
    "run.py": "21bc76dd7299fb21d759c3f902c0adeb9459ff192bc971adf5b1b261d7c5a89b",
    "protocol.json": "989aa5cc7f45990b31fb851e477b690eab3904d9bfa43560f02901075391cf4f",
    "test_run.py": "4af9fcacb0d93751468ab3bc21c6f6b61a08baef27004b084d27ff745c538b5a",
    "design-review.md": "c3a70b0185423250e41af6a61b1d251c69f0bc6f01a4f5c7f1e362f4e4d5285f",
}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    if sys.argv[1:] == ["--child"]:
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        torch.mps.set_per_process_memory_fraction(0.75)
        sys.argv = [str(HERE / "run.py"), "--device", "mps", "--output", str(OUTPUT)]
        runpy.run_path(str(HERE / "run.py"), run_name="__main__")
        return
    for name, expected in EXPECTED.items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen source changed: {name}")
    if OUTPUT.exists() or LAUNCH.exists() or LOG.exists():
        raise RuntimeError("Run artifacts already exist; inspect them, do not overwrite")
    processes = subprocess.check_output(["ps", "-axo", "pid=,command="], text=True)
    markers = ("mesh_campaign", "cross_family_prefill", "length-sweep-v1/run.py",
               "length-sweep-v1/launch.py --child", "functional-span-oracle/run",
               "output-span-oracle-diagnostic/run", "run-multiquery-memory")
    conflicts = [line for line in processes.splitlines()
                 if any(marker in line for marker in markers)]
    if conflicts:
        raise RuntimeError("Existing research process: " + "\n".join(conflicts))
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child"]
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT / "research"), OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    with LAUNCH.open("x") as launch_file, LOG.open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=log, stderr=subprocess.STDOUT)
        assertion = subprocess.Popen(["caffeinate", "-is", "-w", str(process.pid)])
        record = {"schema": "cross-family-length-sweep-launch/v1", "pid": process.pid,
                  "power_assertion_pid": assertion.pid, "command": command,
                  "output": str(OUTPUT), "log": str(LOG), "started_unix": time.time(),
                  "mps_memory_fraction": 0.75, "quality_certified": False,
                  "frozen_file_sha256": EXPECTED,
                  "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        launch_file.write(json.dumps(record, indent=2) + "\n")
        launch_file.flush()
        print(json.dumps(record), flush=True)
        code = process.wait()
    exit_record = {"pid": process.pid, "exit_code": code,
                   "finished_unix": time.time(), "quality_certified": False}
    write_json(HERE.parent / "length-sweep-v1-exit.json", exit_record)
    if code and OUTPUT.exists():
        write_json(OUTPUT / "FAILED.json", exit_record)
    print(json.dumps(exit_record), flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
