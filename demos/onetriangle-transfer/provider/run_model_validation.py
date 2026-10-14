"""Lease idle GPUs, validate the built images, and retain reproducible evidence.

Run on the GPU host. Model-cache and checkpoint mounts remain read-only. This
runner never stops existing services; operators must first free the selected
GPUs. Every container it creates is stopped in finally, including on failure.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

from profiles import get_profile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    p.add_argument(
        "--gpus", required=True, help="source GPU first, followed by decoder GPUs"
    )
    p.add_argument("--hub", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--transport", choices=("cuda-ipc", "filesystem"), default="cuda-ipc"
    )
    p.add_argument("--image-tag", default="models-20261010")
    p.add_argument("--profile-images", action="store_true")
    p.add_argument("--repetitions", type=int, default=3)
    a = p.parse_args()
    profile = get_profile(a.profile)
    gpu_ids = [int(gpu) for gpu in a.gpus.split(",")]
    if len(set(gpu_ids)) != len(gpu_ids) or len(gpu_ids) not in (2, 3, 5):
        p.error("one source plus one/two/four distinct decoder GPUs required")
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "exchange").mkdir(mode=0o700)
    leases, processes, logs, names = [], [], [], []
    docker = ["sudo", "-n", "docker"]
    stamp = f"models-{os.getpid()}"
    images = [f"onetriangle-{role}:{a.image_tag}" for role in ("prefill", "decoder")]
    if a.profile_images:
        suffix = profile.name.removeprefix("llama8b-to-")
        images = [
            f"onetriangle-{role}-{suffix}:20261010" for role in ("prefill", "decoder")
        ]
    (a.output / "images.json").write_bytes(
        subprocess.check_output(docker + ["image", "inspect", *images])
    )
    source = f"/model-cache/hub/models--{profile.source_model.replace('/', '--')}/snapshots/{profile.source_revision}"
    target = f"/model-cache/hub/models--{profile.target_model.replace('/', '--')}/snapshots/{profile.target_revision}"
    try:
        for gpu in gpu_ids:
            lease = open(f"/tmp/onetriangle-gpu-{gpu}.lock", "a")
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            leases.append(lease)
            used = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        str(gpu),
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
            )
            if used > 256:
                raise RuntimeError(f"GPU {gpu} occupied: {used} MiB; no job launched")
        uuids = [
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(gpu),
                    "--query-gpu=uuid",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip()
            for gpu in gpu_ids
        ]
        base = docker + [
            "run",
            "--rm",
            "--init",
            "--network",
            "host",
            "--ipc",
            "host",
            "--gpus",
            f'"device={a.gpus}"',
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{a.hub.resolve()}:/model-cache/hub:ro",
            "-v",
            f"{a.output.resolve()}/exchange:/exchange",
            "-v",
            f"{a.output.resolve()}:/evidence",
            "-v",
            f"{Path(__file__).resolve().parent}:/validation:ro",
        ]
        preflight = base + [
            "--entrypoint",
            "python",
            images[0],
            "-c",
            "import torch,json; n=torch.cuda.device_count(); x=[[bool(torch.cuda.can_device_access_peer(i,j)) if i!=j else True for j in range(n)] for i in range(n)]; print(json.dumps({'peer_access':x})); assert all(all(r) for r in x)",
        ]
        (a.output / "p2p.log").write_bytes(
            subprocess.check_output(preflight, stderr=subprocess.STDOUT)
        )
        test = base + [
            "--entrypoint",
            "python3",
            "-e",
            "PYTHONPATH=/validation",
            images[1],
            "-m",
            "unittest",
            "discover",
            "-s",
            "/validation",
            "-p",
            "test_connector.py",
            "-v",
        ]
        with (a.output / "connector-tests.log").open("w") as log:
            subprocess.run(test, stdout=log, stderr=subprocess.STDOUT, check=True)
        common = ["--exchange", "/exchange"]
        if not a.profile_images:
            common += ["--profile", profile.name]
        decoder = base + [
            "--name",
            stamp + "-decoder",
            "-e",
            "CUDA_VISIBLE_DEVICES=" + ",".join(uuids[1:]),
            "-e",
            "VLLM_CACHE_ROOT=/tmp/vllm-cache",
            "-e",
            "TRITON_CACHE_DIR=/tmp/triton-cache",
            images[1],
            *common,
            "--model-path",
            target,
            "--tp",
            str(len(gpu_ids) - 1),
        ]
        if a.transport == "cuda-ipc":
            decoder += ["--allow-cuda-ipc"]
        prefill = base + [
            "--name",
            stamp + "-prefill",
            "-e",
            "CUDA_VISIBLE_DEVICES=" + uuids[0],
            "-v",
            f"{a.checkpoint.resolve()}:/weights/mapper.pt:ro",
            images[0],
            *common,
            "--checkpoint",
            "/weights/mapper.pt",
            "--source-path",
            source,
            "--target-path",
            target,
            "--decoder-url",
            "http://127.0.0.1:8791",
            "--transport",
            a.transport,
            "--decoder-tp",
            str(len(gpu_ids) - 1),
        ]
        (a.output / "commands.json").write_text(
            json.dumps(
                {
                    "preflight": preflight,
                    "decoder": decoder,
                    "prefill": prefill,
                    "connector_tests": test,
                },
                indent=2,
            )
        )
        for role, command in (("decoder", decoder), ("prefill", prefill)):
            log = (a.output / f"{role}.log").open("w")
            logs.append(log)
            names.append(stamp + "-" + role)
            processes.append(
                subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            )
        deadline = time.monotonic() + 900
        while True:
            if any(proc.poll() is not None for proc in processes):
                raise RuntimeError("container exited before readiness; inspect logs")
            try:
                with urlopen("http://127.0.0.1:8781/health", timeout=3) as response:
                    health = json.load(response)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("containers were not ready within 15 minutes")
                time.sleep(3)
        (a.output / "health.json").write_text(json.dumps(health, indent=2))
        (a.output / "gpu-state.csv").write_bytes(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,memory.used,memory.total",
                    "--format=csv",
                ]
            )
        )
        benchmark = base + [
            "--entrypoint",
            "python",
            images[0],
            "/validation/benchmark_models.py",
            "--profile",
            profile.name,
            "--target-path",
            target,
            "--output-dir",
            "/evidence/benchmark",
            "--repetitions",
            str(a.repetitions),
        ]
        with (a.output / "benchmark.log").open("w") as log:
            result = subprocess.run(benchmark, stdout=log, stderr=subprocess.STDOUT)
        (a.output / "completed.json").write_text(
            json.dumps(
                {"benchmark_exit_code": result.returncode, "completed": time.time()}
            )
        )
        if result.returncode:
            raise RuntimeError("benchmark did not pass; retained its complete report")
        if a.transport == "cuda-ipc":
            failure_test = base + [
                "--entrypoint",
                "python",
                "-e",
                "CUDA_VISIBLE_DEVICES=" + uuids[0],
                images[0],
                "/validation/validate_ipc_failure.py",
                "--profile",
                profile.name,
                "--tp",
                str(len(gpu_ids) - 1),
                "--exchange",
                "/exchange",
                "--output",
                "/evidence/ipc-failure.json",
            ]
            with (a.output / "ipc-failure.log").open("w") as log:
                subprocess.run(
                    failure_test, stdout=log, stderr=subprocess.STDOUT, check=True
                )
    except BaseException as error:
        (a.output / "FAILED.json").write_text(
            json.dumps(
                {"type": type(error).__name__, "error": str(error), "time": time.time()}
            )
        )
        raise
    finally:
        for name in names:
            subprocess.run(
                docker + ["stop", "-t", "30", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        for proc in processes:
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.terminate()
        for log in logs:
            log.close()
        for lease in leases:
            lease.close()


if __name__ == "__main__":
    main()
