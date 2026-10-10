"""Bounded GPU validation campaign; invoke under gpu_job.py leases for 0 and 3.

Stops only its uniquely named containers, decoder first, on success or failure.
The caller owns campaign locking and restoration of the prior endpoint.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--boundary-only", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    exchange = out / "exchange"
    exchange.mkdir(mode=0o700)
    names = {
        kind: f"onetriangle-ipc-{kind}-{args.name}" for kind in ("decoder", "prefill")
    }
    jobs = {}
    gpu_uuids = {
        gpu: subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
        for gpu in (0, 3)
    }
    common = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--rm",
        "--init",
        "--network",
        "host",
        "--ipc",
        "host",
        "--gpus",
        '"device=0,3"',
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        "/dev/shm/onetriangle-qwen-cache:/model-cache:ro",
        "-v",
        f"{exchange}:/exchange",
    ]
    commands = {
        "decoder": common
        + [
            "--name",
            names["decoder"],
            "-e",
            "CUDA_VISIBLE_DEVICES=" + gpu_uuids[3],
            "-e",
            "VLLM_CACHE_ROOT=/tmp/vllm-cache",
            "-e",
            "TRITON_CACHE_DIR=/tmp/triton-cache",
            "onetriangle-decoder:ipc-20261008",
            "--exchange",
            "/exchange",
            "--allow-cuda-ipc",
        ],
        "prefill": common
        + [
            "--name",
            names["prefill"],
            "-e",
            "CUDA_VISIBLE_DEVICES=" + gpu_uuids[0],
            "-v",
            "/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt:/weights/mapper.pt:ro",
            "onetriangle-prefill:ipc-20261008",
            "--checkpoint",
            "/weights/mapper.pt",
            "--exchange",
            "/exchange",
            "--decoder-url",
            "http://127.0.0.1:8791",
            "--transport",
            "cuda-ipc",
        ],
    }
    for name in names.values():
        if (
            subprocess.run(
                ["sudo", "-n", "docker", "container", "inspect", name],
                capture_output=True,
            ).returncode
            == 0
        ):
            raise RuntimeError(f"container already exists: {name}")
    (out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    if not args.boundary_only:
        with (out / "primitive.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("diagnose_cuda_ipc.py")),
                    "--consumer-container",
                    "onetriangle-decoder:ipc-20261008",
                    "--container-gpus",
                    '"device=0,3"',
                    "--consumer-visible-devices",
                    gpu_uuids[3],
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=True,
            )
    try:
        for kind, command in commands.items():
            log = (out / f"{kind}.log").open("w")
            jobs[kind] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            if any(job.poll() is not None for job in jobs.values()):
                raise RuntimeError("a container exited during startup; inspect its log")
            try:
                with urlopen("http://127.0.0.1:8781/health", timeout=2) as response:
                    health = json.load(response)
                if health.get("ready"):
                    break
            except (URLError, TimeoutError):
                pass
            time.sleep(2)
        else:
            raise RuntimeError("container readiness deadline exceeded")
        (out / "health.json").write_text(json.dumps(health, indent=2) + "\n")
        if not args.boundary_only:
            with (out / "failure.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("validate_ipc_failure.py")),
                        "--exchange",
                        str(exchange),
                        "--output",
                        str(out / "failure.json"),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=180,
                    check=True,
                )
            print("COMPLETED failure.json", flush=True)
        cases = root / "runs/provider-integration/service-cases.json"
        scripts = (
            [("validate_boundary.py", "boundary.json")]
            if args.boundary_only
            else [
                ("validate_service.py", "quality.json"),
                ("validate_latency.py", "latency.json"),
            ]
        )
        for script, filename in scripts:
            with (out / f"{script}.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name(script)),
                        "--cases",
                        str(cases),
                        "--output",
                        str(out / filename),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                    check=True,
                )
            print(f"COMPLETED {filename}", flush=True)
        if list(exchange.iterdir()):
            raise RuntimeError("completed requests left cache entries behind")
        images = subprocess.check_output(
            [
                "sudo",
                "-n",
                "docker",
                "image",
                "inspect",
                "onetriangle-prefill:ipc-20261008",
                "onetriangle-decoder:ipc-20261008",
            ],
            text=True,
        )
        (out / "images.json").write_text(images)
        (out / "gpu-state.csv").write_text(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,utilization.gpu",
                    "--format=csv,noheader",
                ],
                text=True,
            )
        )
        (out / "completed.json").write_text(
            json.dumps({"passed": True, "exchange_empty": True, "time": time.time()})
        )
    finally:
        for kind in ("decoder", "prefill"):
            if kind in jobs:
                subprocess.run(
                    ["sudo", "-n", "docker", "stop", "--time", "20", names[kind]],
                    capture_output=True,
                    timeout=35,
                )
                jobs[kind].wait(timeout=10)


if __name__ == "__main__":
    main()
