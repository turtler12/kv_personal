"""Detached staged linked32 QA: TP1 donor -> CPU maps -> paired TP8 batch8."""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_dense_hidden_run import save, sha
from scripts.inkling_long_quality_runner import acquire

PLAN = "8796a62c7e4ba6ba6a80fa39fc91135300b4c16c3e27084e5f9af19816df2544"
FREEZE = "fadc77a6b6d60e673a3a5fe04b5f16be950820aee0e89b90ffdf1344270766c9"


def mirror(config):
    source = Path(config["root"]) / "results"
    target = Path(config["mirror"])
    target.mkdir(parents=True, exist_ok=True)
    sp.run(["rsync", "-rt", "--exclude=*.pt", str(source) + "/", str(target) + "/"], check=True)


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
        "-v",
        config["code"] + ":/code:ro",
        "-v",
        str(root) + ":/run",
        "-v",
        config["models"] + ":/models:ro",
        "-v",
        config["checkpoint"] + ":/checkpoint:ro",
        "-v",
        config["opening"] + ":/opening:ro",
        "-v",
        config["engine_config"] + ":/engine.json:ro",
        "-v",
        config["kernel_cache"] + ":/root/.cache/flashinfer",
    ]
    if name == "verify":
        command += ["-v", config["native_plan"] + ":/native.json:ro"]
    command += (
        ["--gpus", "all" if name == "receiver" else '"device=0"']
        if gpu
        else ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    )
    command += ["--entrypoint", "python3", config["image"], "-P", *args]
    cid = None
    result = dict(exit_code=-1)
    try:
        cid = sp.check_output(command, text=True).strip()
        save(root / (name + "-launch.json"), dict(command=command, container_id=cid))
        deadline = time.monotonic() + config["stage_seconds"]
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                result = dict(exit_code=state["ExitCode"], container_id=cid)
                if state["ExitCode"]:
                    raise RuntimeError(name + " exited " + str(state["ExitCode"]))
                return
            mirror(config)
            time.sleep(20)
        raise TimeoutError("bounded " + name + " phase expired")
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
            with (root / (name + ".log")).open("w") as f:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
            with (root / (name + "-inspect.json")).open("w") as f:
                sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=f, timeout=30)
        save(outcome, result)
        mirror(config)


def run(config):
    root = Path(config["root"])
    results = root / "results"
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = json.loads((results / "plan.json").read_text())
        decl = json.loads((results / "predeclared-policies.json").read_text())
        if plan["plan_sha256"] != PLAN or decl["freeze_sha256"] != FREEZE:
            raise ValueError("unapproved linked32 freeze")
        for name, expected in config["frozen_file_sha256"].items():
            if sha(root / name) != expected:
                raise ValueError("physical frozen input changed: " + name)
        common = ["-m", "kvt_vllm.inkling_linked_development"]
        save(root / "status.json", dict(stage="validating_cpu_inputs_and_real_reference_head", model_requests=0))
        phase(
            config,
            "verify",
            common
            + [
                "verify",
                "--native-plan",
                "/native.json",
                "--router",
                "/run/router.json",
                "--tokenizer",
                "/models/Mini/tokenizer.json",
                "--directory",
                "/run/results",
                "--opening",
                "/opening",
                "--checkpoint",
                "/checkpoint",
            ],
        )
        mirror(config)
        save(root / "status.json", dict(stage="queued_for_shared_gpu_lease", phase="donor"))
        with acquire(config, root):
            save(root / "status.json", dict(stage="capturing_actual_tp1_donors"))
            phase(
                config,
                "donor",
                common
                + [
                    "capture",
                    "--model",
                    "/models/Mini",
                    "--revision",
                    config["mini_revision"],
                    "--tp",
                    "1",
                    "--engine-config",
                    "/engine.json",
                    "--directory",
                    "/run/results",
                ],
                True,
            )
        save(root / "status.json", dict(stage="gpu_released_cpu_mapping"))
        phase(config, "map", common + ["map", "--directory", "/run/results", "--checkpoint", "/checkpoint"])
        # Both arms use exactly four8-request batches on the same real receiver.
        save(
            root / "round.json",
            [dict(directory="/run/results", arms=["mapped_replay", "evidence_only"], mapped_batch=8)],
        )
        save(root / "status.json", dict(stage="queued_for_shared_gpu_lease", phase="receiver"))
        with acquire(config, root):
            save(root / "status.json", dict(stage="generating_mapped32_and_matched_control32"))
            phase(
                config,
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
            )
        save(root / "status.json", dict(stage="gpu_released_verifying_all_actual_receipts"))
        phase(config, "completion", common + ["completion", "--directory", "/run/results"])
        mirror(config)
        save(
            root / "status.json",
            dict(
                stage="complete_gpu_released",
                n=32,
                answers=64,
                staged_quality_is_not_live_timing=True,
                mirror=config["mirror"],
                source_revision=config["source_revision"],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text())

    def stop(*_):
        raise SystemExit("owned linked32 supervisor terminated")

    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, stop)
    try:
        run(config)
    except BaseException as error:
        save(Path(config["root"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
        mirror(config)
        raise
