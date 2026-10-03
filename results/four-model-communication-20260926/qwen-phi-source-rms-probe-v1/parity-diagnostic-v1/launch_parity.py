"""Bound one source-only diagnostic child to 180 seconds; preserve its output."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
PROTOCOL_SHA = "8730882f5a7de096f7652603c12d51c3557c88b4e48fd53485725fe6665285ea"
FAILURE_SHA = "111e428518a64fc56a984dd77529cf7aaccc22f0cc583ea4e0b681a08ac33659"
DIAGNOSTIC_SHA = "cadb2ab24fb12b22fd59b719bbb795e9b5980df8dfdb0b726be8869791a849c6"
FLAGS = {name: False for name in (
    "quality_certified", "qualification_allowed", "route_qualified",
    "promotion_allowed", "winner_selected",
)}


def main() -> None:
    script = ROOT / "parity_diagnostic.py"
    if hashlib.sha256(script.read_bytes()).hexdigest() != DIAGNOSTIC_SHA:
        raise RuntimeError("diagnostic code changed")
    output = ROOT / "attempt-v1"
    output.mkdir(exist_ok=False)
    environment = dict(os.environ)
    environment.update(
        CUDA_VISIBLE_DEVICES="GPU-6921986c-762e-7cca-b03f-abc354e13109",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TOKENIZERS_PARALLELISM="false",
    )
    arguments = [
        PYTHON, str(script),
        "--original-protocol", str(PARENT / "code-v1/protocol-gh200-v1.json"),
        "--original-protocol-sha256", PROTOCOL_SHA,
        "--original-failure", str(PARENT / "attempt-v1/gh200/run-v1/FAILED.json"),
        "--original-failure-sha256", FAILURE_SHA,
        "--output", str(output / "run-v1"),
    ]
    with (output / "run.log").open("xb") as log:
        started = time.time()
        child = subprocess.Popen(
            arguments, stdout=log, stderr=subprocess.STDOUT,
            env=environment, start_new_session=True,
        )
        launch = {
            "pid": child.pid, "monitor_pid": os.getpid(), "started_unix": started,
            "timeout_seconds": 180, "diagnostic_sha256": DIAGNOSTIC_SHA,
            "original_protocol_sha256": PROTOCOL_SHA,
            "cublas_workspace_config": environment["CUBLAS_WORKSPACE_CONFIG"], **FLAGS,
        }
        with (output / "launch.json").open("x") as stream:
            json.dump(launch, stream, indent=2)
        timed_out = False
        signals: list[str] = []
        try:
            code = child.wait(timeout=180)
        except subprocess.TimeoutExpired:
            timed_out = True
            signals.append("SIGTERM")
            os.killpg(child.pid, signal.SIGTERM)
            try:
                code = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                signals.append("SIGKILL")
                os.killpg(child.pid, signal.SIGKILL)
                code = child.wait(timeout=15)
        result = {
            **launch, "finished_unix": time.time(), "returncode": code,
            "timed_out": timed_out, "signals_sent": signals,
        }
        with (output / "exit.json").open("x") as stream:
            json.dump(result, stream, indent=2)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
