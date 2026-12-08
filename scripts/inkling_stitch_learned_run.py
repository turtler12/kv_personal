"""Bounded host-only queue: passed oracle -> missing teacher capture -> fit -> original2K screen.

Acquires the existing host and GPU0 device leases for every owned GPU stage.
Never restarts an attempted stage or modifies an existing deployment.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, predecessor_running, save


def run(path):
    cfg = json.loads(path.read_text())
    root = Path(cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    own = (root / "supervisor.lock").open("a")
    fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = root / "status.json"
    deadline = time.monotonic() + cfg["wait_seconds"]
    oracle = Path(cfg["oracle"])
    source = Path(cfg["source"]) / "index.json"
    while True:
        proof = json.loads(oracle.read_text()) if oracle.is_file() else {}
        passed = proof.get("passed") is True and proof.get("complete") is True and proof.get("cut") == 36
        complete = source.is_file() and json.loads(source.read_text()).get("complete") is True
        if passed and complete:
            break
        save(
            status,
            dict(
                stage="waiting_real_oracle_and_dense_captures",
                oracle_passed=passed,
                dense_complete=complete,
                model_requests=0,
            ),
        )
        if time.monotonic() >= deadline:
            raise TimeoutError("real prerequisite wait expired without starting models")
        time.sleep(30)
    lease = Path(cfg["host_lock"]).open("a")
    device = Path(cfg["device_lock"]).open("a")

    def acquire():
        while time.monotonic() < deadline:
            save(status, dict(stage="waiting_priority_and_shared_leases"))
            if predecessor_running(json.loads(path.read_text()).get("priority_sessions", [])):
                time.sleep(30)
                continue
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    fcntl.flock(lease, fcntl.LOCK_UN)
                    time.sleep(30)
                    continue
                if gpu_idle():
                    return
                fcntl.flock(device, fcntl.LOCK_UN)
                fcntl.flock(lease, fcntl.LOCK_UN)
            except BlockingIOError:
                pass
            time.sleep(30)
        raise TimeoutError("bounded shared lease wait expired")

    rel = "/run"
    common = [
        "-v",
        cfg["code"] + ":/work:ro",
        "-v",
        str(root) + ":/run",
        "-v",
        cfg["day1"] + ":/day1:ro",
        "-v",
        cfg["source"] + ":/source:ro",
        "-v",
        cfg["design"] + ":/design.json:ro",
        "-v",
        cfg["oracle"] + ":/oracle.json:ro",
        "-v",
        cfg["kernel_cache"] + ":/root/.cache/flashinfer",
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "MKL_NUM_THREADS=8",
        "-w",
        "/work",
        "--entrypoint",
        "python3",
    ]
    docs = "/day1/inputs/train/documents.jsonl"
    ridge = "/day1/logs/inkling-day1-train-20261207T2140Z/ridge"
    stages = [
        (
            "teacher",
            "all",
            [
                "-m",
                "scripts.inkling_layer_stitch_capture",
                "--model",
                "/day1/models/Small",
                "--oracle",
                "/oracle.json",
                "--documents",
                docs,
                "--design",
                "/design.json",
                "--output",
                rel + "/teacher",
            ],
        ),
        (
            "fit",
            "device=0",
            [
                "-m",
                "kvt_vllm.inkling_stitch_adapter",
                "--source",
                "/source",
                "--teacher",
                rel + "/teacher",
                "--design",
                "/design.json",
                "--oracle",
                "/oracle.json",
                "--output",
                rel + "/adapter",
                "--device",
                "cuda:0",
            ],
        ),
        (
            "prepare",
            None,
            [
                "-m",
                "scripts.inkling_stitch_learned_screen",
                "prepare",
                "--documents",
                docs,
                "--adapter",
                rel + "/adapter",
                "--directory",
                rel + "/screen",
            ],
        ),
        (
            "mini",
            "device=0",
            [
                "-m",
                "scripts.inkling_stitch_learned_screen",
                "mini",
                "--adapter",
                rel + "/adapter",
                "--directory",
                rel + "/screen",
                "--model",
                "/day1/models/Mini",
            ],
        ),
        (
            "small",
            "all",
            [
                "-m",
                "scripts.inkling_stitch_learned_screen",
                "small",
                "--adapter",
                rel + "/adapter",
                "--directory",
                rel + "/screen",
                "--model",
                "/day1/models/Small",
                "--checkpoint",
                ridge,
            ],
        ),
    ]
    for name, gpus, args in stages:
        outcome = root / (name + "-outcome.json")
        if outcome.exists():
            if json.loads(outcome.read_text())["exit_code"] != 0:
                raise RuntimeError("previous failed stage: " + name)
            continue
        intent = root / (name + "-intent.json")
        if intent.exists():
            raise RuntimeError("previous incomplete stage; no automatic retry: " + name)
        if gpus:
            acquire()
        cid = None
        try:
            with intent.open("x") as f:
                json.dump(dict(stage=name, started_unix=time.time(), no_automatic_retry=True), f)
            command = (
                ["sudo", "-n", "docker", "run", "-d", "--ipc=host"]
                + (["--gpus", gpus] if gpus else ["--runtime=runc"])
                + common
                + [cfg["image"], *args]
            )
            cid = sp.check_output(command, text=True).strip()
            save(status, dict(stage=name + "_running", container_id=cid))
            result = sp.run(
                ["sudo", "-n", "docker", "wait", cid],
                capture_output=True,
                text=True,
                timeout=cfg["stage_seconds"],
                check=True,
            )
            code = int(result.stdout.strip())
            save(outcome, dict(exit_code=code, container_id=cid))
            if code:
                raise RuntimeError("owned stage failed: " + name)
        finally:
            if cid:
                with (root / (name + ".log")).open("w") as log:
                    sp.run(["sudo", "-n", "docker", "logs", cid], stdout=log, stderr=sp.STDOUT, check=False)
                sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, check=False)
            if gpus:
                fcntl.flock(device, fcntl.LOCK_UN)
                fcntl.flock(lease, fcntl.LOCK_UN)
    save(
        status,
        dict(stage="complete", scope="nonbenchmark learned bank reconstruction and one original2K prefix screen"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        run(args.config)
    except BaseException as error:
        root = Path(json.loads(args.config.read_text())["root"])
        if root.is_dir():
            save(root / "status.json", dict(stage="failed", error=repr(error)))
        raise


if __name__ == "__main__":
    main()
