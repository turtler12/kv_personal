"""Detached bounded single-GPU capture/fit, with shared host and device leases."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess as sp
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".next")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ready(config):
    if any(
        sp.run(["tmux", "has-session", "-t", "=" + name.lstrip("=")], stdout=sp.DEVNULL, stderr=sp.DEVNULL).returncode
        == 0
        for name in config["priority_sessions"]
    ):
        return False
    return not sp.check_output(
        ["nvidia-smi", "--id=" + str(config["gpu"]), "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()


@contextmanager
def queued_gpu_lease(config, deadline):
    """Join host/device handoffs before probing idle; never displace their owner."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("bounded lease wait ended")
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("GPU lease wait cannot replace another active alarm")
    previous = signal.getsignal(signal.SIGALRM)

    def expired(*_):
        raise TimeoutError("bounded lease wait ended")

    with ExitStack() as stack:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            for path in (config["host_lock"], config["device_lock"]):
                handle = stack.enter_context(Path(path).open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        yield


def container(config, root, stage, args, gpu):
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "-d",
        "--ipc=host",
        "--uts=host",
        "--cpus=12",
        "--memory=48g",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "PYTHONPATH=/code",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-v",
        str(root / "code") + ":/code:ro",
        "-v",
        config["day2"] + ":/day2",
        "-v",
        config["day1"] + ":/day1:ro",
        "-v",
        config["day2"] + "/kernel-cache:/root/.cache/flashinfer",
        "--entrypoint",
        "python3",
    ]
    command += (
        ["--gpus", '"device=' + str(config["gpu"]) + '"']
        if gpu
        else ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    )
    command += [config["image"], *args]
    marker = root / (stage + ".json")
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior.get("status") == "complete":
            return
        raise RuntimeError("interrupted stage requires inspection, no automatic duplicate: " + stage)
    save(marker, dict(stage=stage, status="launching", command=command, started_unix=time.time()))
    cid = sp.check_output(command, text=True).strip()
    result = dict(stage=stage, status="running", container_id=cid, command=command, started_unix=time.time())
    save(marker, result)
    deadline = time.monotonic() + config.get("stage_timeout_seconds", 7200)
    try:
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                result["exit_code"] = state["ExitCode"]
                if state["ExitCode"]:
                    raise RuntimeError(stage + " exited " + str(state["ExitCode"]))
                result["status"] = "complete"
                return
            time.sleep(5)
        raise TimeoutError(stage + " bounded deadline")
    finally:
        sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
        with (root / (stage + ".log")).open("w") as stream:
            sp.run(["sudo", "-n", "docker", "logs", cid], stdout=stream, stderr=sp.STDOUT, timeout=30)
        result["finished_unix"] = time.time()
        save(marker, result)


def run(config_path):
    config = json.loads(config_path.read_text())
    root = Path(config["root"])
    root.mkdir(exist_ok=True, parents=True)
    status = root / "status.json"
    rel = "/day2/" + root.name
    fit = config["training_container_path"]
    stages = [
        (
            "declare",
            False,
            [
                "-m",
                "scripts.inkling_dense_hidden_fit",
                "declare",
                "--documents",
                "/day1/inputs/train/documents.jsonl",
                "--joint",
                "/day2/lexical-joint",
                "--output",
                rel + "/design.json",
            ],
        ),
        (
            "capture",
            True,
            [
                "-m",
                "scripts.inkling_dense_hidden_fit",
                "capture",
                "--documents",
                "/day1/inputs/train/documents.jsonl",
                "--design",
                rel + "/design.json",
                "--model",
                "/day1/models/Mini",
                "--revision",
                config["mini_revision"],
                "--output",
                rel + "/captures",
            ],
        ),
        (
            "fit",
            True,
            [
                "-m",
                "scripts.inkling_dense_hidden_fit",
                "fit",
                "--design",
                rel + "/design.json",
                "--train",
                fit + "/features/features.json",
                "--hold",
                "/day2/heldout/features/features.json",
                "--hidden",
                rel + "/captures",
                "--joint",
                "/day2/lexical-joint",
                "--output",
                rel + "/adapter",
                "--device",
                "cuda:0",
            ],
        ),
        (
            "overlay",
            False,
            [
                "-m",
                "kvt_vllm.inkling_dense_hidden_overlay",
                "--adapter",
                rel + "/adapter",
                "--joint",
                "/day2/lexical-joint",
                "--base",
                "/day2/results/joint-window-dev8",
                "--source",
                "/day2/hidden-local-run",
                "--out",
                rel + "/n8",
            ],
        ),
    ]
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for stage, gpu, args in stages:
                marker = root / (stage + ".json")
                if marker.exists() and json.loads(marker.read_text()).get("status") == "complete":
                    continue
                if not gpu:
                    container(config, root, stage, args, False)
                    continue
                deadline = time.monotonic() + config.get("wait_timeout_seconds", 172800)
                while time.monotonic() < deadline:
                    config = json.loads(config_path.read_text())
                    save(
                        status,
                        dict(
                            stage=stage,
                            status="queued_for_gpu_leases",
                            pid=os.getpid(),
                            host_lock=config["host_lock"],
                            device_lock=config["device_lock"],
                        ),
                    )
                    with queued_gpu_lease(config, deadline):
                        if ready(config):
                            save(status, dict(stage=stage, status="running", pid=os.getpid(), gpu=config["gpu"]))
                            container(config, root, stage, args, True)
                            break
                    save(status, dict(stage=stage, status="waiting_for_priority_jobs_or_external_gpu", pid=os.getpid()))
                    time.sleep(30)
                else:
                    raise TimeoutError("bounded lease wait ended")
            destination = Path(config["export"])
            destination.mkdir(parents=True, exist_ok=True)
            files = (
                list(root.glob("*.json"))
                + list(root.glob("*.log"))
                + list((root / "adapter").glob("*.json"))
                + list((root / "adapter").glob("*.pt"))
            )
            files += list((root / "n8").glob("*.json"))
            files += [root / "captures/index.json"]
            manifest = {}
            for source in files:
                if source.name in ("status.json",):
                    continue
                relative = str(source.relative_to(root))
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                manifest[relative] = dict(sha256=sha(target), bytes=target.stat().st_size)
            save(
                destination / "complete.json",
                dict(
                    format="inkling-dense-hidden-result-v1",
                    files=manifest,
                    excluded="raw training captures and n8 tensor caches remain on primary; no new Small training or evaluation forwards",
                ),
            )
            save(status, dict(status="complete", pid=os.getpid(), export=str(destination)))
        except BaseException as exc:
            save(status, dict(status="error", pid=os.getpid(), error=repr(exc)))
            raise


if __name__ == "__main__":
    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, lambda *_: (_ for _ in ()).throw(SystemExit("owned dense runner terminated")))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    run(p.parse_args().config)
