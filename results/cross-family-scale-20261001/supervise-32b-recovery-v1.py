"""Run allocator-only 32B recovery pilot, validate it, then run the full campaign."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path("/home/ubuntu/cross-family-scale-20261001")
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
SOURCE = (
    "/home/ubuntu/.cache/huggingface/hub/"
    "models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/"
    "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
)
TARGET = str(
    ROOT
    / "models/models--Qwen--Qwen3-32B/snapshots/"
    "9216db5781bf21249d130ec9da846c4624c16137"
)
ENV_OVERRIDES = {
    "PYTHONPATH": str(ROOT / "src-v4/research"),
    "USE_TF": "0",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def write(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_pilot(output: Path) -> dict:
    if not (output / "DONE.json").exists() or (output / "FAILED.json").exists():
        raise RuntimeError("32B recovery pilot did not finish validly")
    training = [
        row for row in read_events(output / "events.jsonl")
        if row.get("stage") == "training"
    ]
    if not training or training[-1].get("step") != 8:
        raise RuntimeError("32B recovery pilot did not complete all 8 updates")
    long_steps = [
        row for row in training if str(row.get("case_id", "")).endswith("-t1024")
    ]
    if not long_steps:
        raise RuntimeError("32B recovery pilot did not complete a 1024-token backward")
    if any(not isinstance(row.get("gradient_norm"), (int, float)) for row in training):
        raise RuntimeError("32B recovery pilot has invalid gradient evidence")
    return {
        "training_updates": len(training),
        "last_step": training[-1]["step"],
        "completed_1024_updates": len(long_steps),
        "last_1024_case": long_steps[-1]["case_id"],
        "last_1024_gradient_norm": long_steps[-1]["gradient_norm"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", default="campaign-32b-recovery-v1")
    args = parser.parse_args()
    if not args.campaign or "/" in args.campaign or ".." in args.campaign:
        raise ValueError("campaign must be a simple path component")

    lock = (ROOT / "campaign.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    campaign = ROOT / args.campaign
    campaign.mkdir(exist_ok=False)
    state = {
        "time": time.time(),
        "pid": os.getpid(),
        "status": "starting",
        "source_version": "src-v4",
        "allocator_recovery": ENV_OVERRIDES["PYTORCH_CUDA_ALLOC_CONF"],
        "target_first_gpu_layers": 6,
        "completed": [],
    }
    write(campaign / "status.json", state)
    env = os.environ.copy()
    env.update(ENV_OVERRIDES)
    jobs = [
        (
            "32b-pilot-expandable-l6",
            [
                "--seed", "202610120",
                "--train-count", "4",
                "--dev-count", "2",
                "--test-count", "4",
                "--warmup-count", "2",
                "--buckets", "128", "1024",
                "--steps", "8",
                "--eval-every", "8",
                "--benchmark-count", "2",
                "--benchmark-repeats", "1",
                "--target-first-gpu-layers", "6",
            ],
        ),
        (
            "32b-full-expandable-l6",
            ["--seed", "202610020", "--target-first-gpu-layers", "6"],
        ),
    ]
    try:
        for index, (name, extra) in enumerate(jobs):
            output = campaign / name
            argv = [
                PYTHON,
                "-u",
                "-m",
                "router.research.real_kv_transfer.cross_family_scale",
                "--source", SOURCE,
                "--target", TARGET,
                "--output", str(output),
                *extra,
            ]
            launch = {
                "name": name,
                "time": time.time(),
                "argv": argv,
                "env_overrides": ENV_OVERRIDES,
                "pid": None,
            }
            state.update(status="running", current=launch, time=time.time())
            write(campaign / "status.json", state)
            with (campaign / f"{name}.log").open("x") as log:
                process = subprocess.Popen(
                    argv,
                    cwd=ROOT / "src-v4",
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                launch["pid"] = process.pid
                write(campaign / f"{name}-launch.json", launch)
                write(campaign / "status.json", state)
                code = process.wait()
            finished = {**launch, "exit_code": code, "finished": time.time()}
            write(campaign / f"{name}-exit.json", finished)
            if code or not (output / "DONE.json").exists() or (output / "FAILED.json").exists():
                raise RuntimeError(f"{name} runtime failed (exit={code}); evidence preserved")
            if index == 0:
                pilot_validation = validate_pilot(output)
                write(campaign / "pilot-validation.json", pilot_validation)
                finished["pilot_validation"] = pilot_validation
            state["completed"].append(finished)
            state.update(status="between_runs", time=time.time())
            write(campaign / "status.json", state)
        state.update(status="complete", time=time.time())
        write(campaign / "status.json", state)
        write(campaign / "DONE.json", state)
    except BaseException as error:
        state.update(
            status="failed",
            error=repr(error),
            traceback=traceback.format_exc(),
            time=time.time(),
        )
        write(campaign / "status.json", state)
        write(campaign / "FAILED.json", state)
        raise


if __name__ == "__main__":
    main()
