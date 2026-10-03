"""Record and supervise one explicitly authorized remote diagnostic execution."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

base = Path(__file__).resolve().parent
runtime = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
output = base / "cuda-v4"
command = [runtime, str(base / "runner-v3.py"), "--run", "--protocol", str(base / "protocol-v3.json"), "--review", str(base / "launch-review-v4.json"), "--model-root", "/home/ubuntu/model-mesh-20260926/models/models--microsoft--Phi-3.5-mini-instruct/snapshots/2fe192450127e6a83f7441aef6e3ca586c338b77", "--output", str(output), "--gpu-index", "0"]
if output.exists():
    raise RuntimeError("Output already exists; refusing duplicate run")
with (base / "cuda-v4-launch-claim.json").open("x") as claim:
    json.dump({"supervisor_pid": os.getpid(), "started_unix": time.time(), "command": command}, claim, indent=2)
start = time.time()
try:
    process = subprocess.Popen(command, env={**os.environ, "USE_TF": "0", "USE_FLAX": "0"})
    with (base / "cuda-v4-launch.json").open("x") as launch:
        json.dump({"started_unix": start, "supervisor_pid": os.getpid(), "pid": process.pid, "command": command, "launch_review_sha256": hashlib.sha256((base / "launch-review-v4.json").read_bytes()).hexdigest(), "output": str(output), "quality_certified": False}, launch, indent=2)
    code = process.wait()
    record = {"exit_code": code, "pid": process.pid, "supervisor_pid": os.getpid(), "started_unix": start, "finished_unix": time.time(), "quality_certified": False}
except BaseException as error:
    record = {"exit_code": None, "error_type": type(error).__name__, "error": str(error), "finished_unix": time.time(), "quality_certified": False}
    code = 1
with (base / "cuda-v4-exit.json").open("x") as finished:
    json.dump(record, finished, indent=2)
sys.exit(code)
