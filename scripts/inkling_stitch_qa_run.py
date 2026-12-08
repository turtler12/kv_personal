"""Fair primary queue for original-position four-case learned-layer36 QA."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import signal
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_dense_hidden_run import save, sha
from scripts.inkling_long_quality_runner import acquire


def copy_json(root, destination):
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in root.rglob("*.json"):
        if p.is_relative_to(root / "code") or p.name == "status.json":
            continue
        name = p.relative_to(root)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != sha(p):
            # Only progress reports can evolve; final response and plan files cannot.
            if name.parts[0] == "responses" or p.name in {"plan.json", "gate.json", "complete.json"}:
                raise ValueError("immutable QA mirror changed: " + str(name))
        shutil.copy2(p, target)
        files[str(name)] = sha(target)
    save(destination / "mirror-receipt.json", dict(files=files, source=str(root), raw_tensor_files_excluded=True))


def container(config, mode, gpu):
    root = Path(config["root"])
    learned = Path(config["learned"])
    outcome = root / (mode + "-outcome.json")
    intent = root / (mode + "-intent.json")
    if outcome.exists():
        if json.loads(outcome.read_text())["exit_code"] != 0:
            raise ValueError("prior failed stage; no retry")
        return
    if intent.exists():
        raise ValueError("prior attempted stage; no automatic retry")
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "-d",
        "--ipc=host",
        "--uts=host",
        "--cpus=12",
        "--memory=96g",
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "OMP_NUM_THREADS=8",
        "-v",
        config["code"] + ":/work:ro",
        "-v",
        str(root) + ":/result",
        "-v",
        str(learned / "adapter") + ":/learned/adapter:ro",
        "-v",
        str(learned / "screen/screen.json") + ":/learned/screen/screen.json:ro",
        "-v",
        str(learned / "screen/plan.json") + ":/learned/screen/plan.json:ro",
        "-v",
        config["checkpoint"] + ":/checkpoint:ro",
        "-v",
        config["kernel_cache"] + ":/root/.cache/flashinfer",
    ]
    if gpu:
        command += [
            "--gpus",
            "all" if mode == "small" else '"device=0"',
            "-v",
            config["models"] + ":/models:ro",
        ]
        if mode == "small" and json.loads((root / "mini/engine.json").read_text())["identity"]["model"] == "/model":
            # Preserve the original Mini capture identity while Small loads its canonical path.
            command += ["-v", config["models"] + "/Mini:/model:ro"]
    else:
        command += [
            "--runtime=runc",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "-v",
            config["original_plan"] + ":/original.json:ro",
        ]
    command += [
        "--entrypoint",
        "python3",
        config["image"],
        "-m",
        "scripts.inkling_stitch_qa",
        mode,
        "--directory",
        "/result",
        "--learned",
        "/learned",
        "--checkpoint",
        "/checkpoint",
    ]
    command += ["--model", "/models/Small" if mode == "small" else "/models/Mini"] if gpu else ["--original", "/original.json"]
    with intent.open("x") as f:
        json.dump(dict(mode=mode, command=command, no_automatic_retry=True, started_unix=time.time()), f)
    cid = None
    result = dict(exit_code=-1)
    try:
        cid = sp.check_output(command, text=True).strip()
        save(root / (mode + "-launch.json"), dict(container_id=cid, command=command))
        waited = sp.run(
            ["sudo", "-n", "docker", "wait", cid],
            capture_output=True,
            text=True,
            check=True,
            timeout=config["stage_seconds"],
        )
        result = dict(exit_code=int(waited.stdout.strip()), container_id=cid)
        if result["exit_code"]:
            raise RuntimeError(mode + " failed")
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, check=False, timeout=40)
            with (root / (mode + ".log")).open("w") as log:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=log, stderr=sp.STDOUT, timeout=30)
            with (root / (mode + "-inspect.json")).open("w") as log:
                sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=log, timeout=30)
        save(outcome, result)


def run(config):
    root = Path(config["root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + config["wait_seconds"]
        signal_path = Path(config["learned"]) / "small-outcome.json"
        while not signal_path.exists():
            save(root / "status.json", dict(stage="waiting_completed_real_base_screen", new_model_requests=0))
            if time.monotonic() > deadline:
                raise TimeoutError("real learned screen did not complete")
            time.sleep(20)
        if json.loads(signal_path.read_text())["exit_code"] != 0:
            raise ValueError("base functional screen failed")
        container(config, "prepare", False)
        copy_json(root, Path(config["mirror"]))
        for mode in ("mini", "small"):
            save(root / "status.json", dict(stage="queued_for_shared_gpu_lease", phase=mode))
            with acquire(config, root):
                save(root / "status.json", dict(stage="running", phase=mode))
                container(config, mode, True)
            copy_json(root, Path(config["mirror"]))
            time.sleep(30)
        report = json.loads((root / "complete.json").read_text())
        if report["answers"] != 8 or report["n"] != 4 or not report["complete"]:
            raise ValueError("QA incomplete")
        copy_json(root, Path(config["mirror"]))
        save(root / "status.json", dict(stage="complete_gpu_released", mirror=config["mirror"], answers=8))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text())

    def stop(*_):
        raise SystemExit("owned QA supervisor stopped")

    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, stop)
    try:
        run(config)
    except BaseException as error:
        root = Path(config["root"])
        save(root / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
        copy_json(root, Path(config["mirror"]))
        raise
