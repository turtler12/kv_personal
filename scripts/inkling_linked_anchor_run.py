"""One isolated original32 matched QA attempt, fair per-phase lease, no sealed data."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import shutil
import signal
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_live_mirror import mirror
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_selective_timing_publish import copy_readback, save, sha


def backup(config):
    root = Path(config["root"])
    try:
        mirror(root / "results", Path(config["mirror"]), root / "backup-status.json")
    except Exception as error:
        print("Nonfatal metadata mirror:", repr(error), flush=True)


def phase(config, name, args, gpu=False):
    root = Path(config["root"])
    outcome = root / (name + "-outcome.json")
    if outcome.exists():
        if json.loads(outcome.read_text())["exit_code"] != 0:
            raise RuntimeError("failed prior phase; no automatic retry")
        return
    with (root / (name + "-intent.json")).open("x") as f:
        json.dump(dict(phase=name, started_unix=time.time(), no_automatic_retry=True), f)
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "-d",
        "--ipc=host",
        "--uts=host",
        "--cpus=8",
        "--memory=64g",
        "-e",
        "PYTHONPATH=/code",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "MKL_NUM_THREADS=8",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
    ]
    for source, destination in (
        (config["code"], "/code:ro"),
        (str(root), "/run"),
        (config["models"], "/models:ro"),
        (config["checkpoint"], "/checkpoint:ro"),
        (config["opening"], "/opening:ro"),
        (config["engine_config"], "/engine.json:ro"),
        (config["native_plan"], "/native.json:ro"),
        (config["kernel_cache"], "/root/.cache/flashinfer"),
    ):
        command += ["-v", source + ":" + destination]
    command += (
        ["--gpus", "all" if name == "receiver" else '"device=0"']
        if gpu
        else ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    )
    command += ["--entrypoint", "python3", config["image"], "-P", *args]
    cid, result = None, dict(exit_code=-1)
    try:
        cid = sp.check_output(command, text=True).strip()
        save(root / (name + "-launch.json"), dict(command=command, container_id=cid))
        deadline = time.monotonic() + config["stage_seconds"]
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                result = dict(exit_code=state["ExitCode"], container_id=cid, state=state)
                if state["ExitCode"]:
                    raise RuntimeError(name + " exited " + str(state["ExitCode"]))
                return
            backup(config)
            time.sleep(20)
        raise TimeoutError("bounded phase expired: " + name)
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
            with (root / (name + ".log")).open("w") as f:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
        save(outcome, result)
        backup(config)


def publish(config):
    root = Path(config["root"])
    output = root / "publication"
    output.mkdir(exist_ok=True)
    files = [p for p in (root / "results").rglob("*.json") if not p.is_symlink()]
    files += [root / name for name in ("config.json", "code.tar.gz")]
    files += list(root.glob("*-outcome.json")) + list(root.glob("*-launch.json")) + list(root.glob("*.log"))
    archive = output / "evidence.tar.gz"
    with tarfile.open(archive.with_suffix(".tmp"), "w:gz") as tar:
        for path in sorted(files):
            tar.add(path, arcname=str(path.relative_to(root)), recursive=False)
    archive.with_suffix(".tmp").replace(archive)
    if config.get("publish_via_mirror"):
        target = Path(config["mirror"])
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, target / "evidence.tar.gz")
        save(
            target / "complete.json",
            dict(
                files={"evidence.tar.gz": dict(sha256=sha(archive), bytes=archive.stat().st_size)},
                posthoc_development=True,
                scores_pending_separate_official_graders=True,
                plan_sha256=config["approved_plan_sha256"],
                source_revision=config["source_revision"],
            ),
        )
        return
    copy_readback(archive, config["archive"] + "/evidence.tar.gz")
    receipt = dict(
        readback_verified=True,
        archive_sha256=sha(archive),
        bytes=archive.stat().st_size,
        files={str(p.relative_to(root)): sha(p) for p in files},
        posthoc_development=True,
        quality_scoring="separate official graders; no score claimed here",
        sealed_access=False,
    )
    save(output / "verified.json", receipt)
    copy_readback(output / "verified.json", config["archive"] + "/verified.json")


def run(config):
    root = Path(config["root"])
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, expected in config["frozen_file_sha256"].items():
            if sha(root / name) != expected:
                raise ValueError("frozen bytes changed: " + name)
        plan = json.loads((root / "results/plan.json").read_text())
        if plan["plan_sha256"] != config["approved_plan_sha256"] or len(plan["items"]) != 32:
            raise ValueError("unapproved original32 plan")
        common = ["-m", "kvt_vllm.inkling_linked_anchor_development"]
        save(
            root / "round.json",
            [dict(directory="/run/results", arms=["mapped_replay", "evidence_only"], mapped_batch=8)],
        )
        stages = [
            (
                "verify",
                common
                + [
                    "verify",
                    "--directory",
                    "/run/results",
                    "--native-plan",
                    "/native.json",
                    "--tokenizer",
                    "/models/Mini/tokenizer.json",
                    "--opening",
                    "/opening",
                    "--checkpoint",
                    "/checkpoint",
                ],
                False,
            ),
            (
                "donor",
                common
                + [
                    "capture",
                    "--directory",
                    "/run/results",
                    "--model",
                    "/models/Mini",
                    "--revision",
                    config["mini_revision"],
                    "--tp",
                    "1",
                    "--engine-config",
                    "/engine.json",
                ],
                True,
            ),
            ("map", common + ["map", "--directory", "/run/results", "--checkpoint", "/checkpoint"], False),
            (
                "receiver",
                [
                    "-m",
                    "kvt_vllm.inkling_quality_round",
                    "--round",
                    "/run/round.json",
                    "--cache",
                    "/run/receiver-cache",
                    "--model",
                    "/models/Small",
                    "--revision",
                    config["small_revision"],
                    "--engine-config",
                    "/engine.json",
                ],
                True,
            ),
            ("completion", common + ["completion", "--directory", "/run/results"], False),
        ]
        for name, args, gpu in stages:
            save(root / "status.json", dict(stage="waiting_shared_lease" if gpu else "running_cpu", phase=name))
            if gpu:
                while any(
                    sp.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode == 0
                    for session in config.get("priority_sessions", [])
                ):
                    save(root / "status.json", dict(stage="waiting_priority_quality", phase=name))
                    time.sleep(15)
            if gpu:
                save(root / "status.json", dict(stage="waiting_shared_lease", phase=name))
            with acquire(config, root) if gpu else contextlib.nullcontext():
                save(root / "status.json", dict(stage="running", phase=name))
                phase(config, name, args, gpu)
        save(root / "status.json", dict(stage="complete_gpu_released", answers=64, posthoc_development=True))
        publish(config)
        backup(config)
        save(
            root / "status.json",
            dict(
                stage="complete_exported" if config.get("publish_via_mirror") else "complete_archived",
                answers=64,
                posthoc_development=True,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text())

    def stop(*_):
        raise SystemExit("owned anchor supervisor terminated")

    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, stop)
    try:
        run(config)
    except BaseException as error:
        save(Path(config["root"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
        backup(config)
        raise


if __name__ == "__main__":
    main()
