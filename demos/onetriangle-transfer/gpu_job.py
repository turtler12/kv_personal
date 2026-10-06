"""Lease the requested idle GPUs for one command and retain its exit receipt."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        raise ValueError("command required")
    a.run_dir.mkdir(parents=True, exist_ok=True)
    receipt = a.run_dir / "launched.json"
    if receipt.exists():
        raise RuntimeError("This run was already launched; choose a new run directory.")
    leases = []
    for gpu in a.gpus.split(","):
        lease = open(f"/tmp/onetriangle-gpu-{int(gpu)}.lock", "a")
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        leases.append(lease)
        used = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    gpu,
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
        )
        if used > 256:
            raise RuntimeError(
                f"GPU {gpu} is occupied ({used}MiB); refusing to overlap another workload."
            )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": a.gpus,
        "HF_HOME": "/dev/shm/onetriangle-qwen-cache",
        "OMP_NUM_THREADS": "8",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    with (a.run_dir / "job.log").open("w") as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        receipt.write_text(
            json.dumps(
                {
                    "pid": child.pid,
                    "supervisor_pid": os.getpid(),
                    "gpus": a.gpus,
                    "command": command,
                    "started": time.time(),
                },
                indent=2,
            )
        )
        status = child.wait()
    (a.run_dir / "exit.json").write_text(
        json.dumps({"exit_code": status, "completed": time.time()})
    )
    raise SystemExit(status)
