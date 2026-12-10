"""Create missing native Mini/Small controls and native openings for frozen new tasks."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_fixed_tail_chart import execute
from scripts.inkling_official_inventory import checked_plan


def prepare(root, config_path):
    config = read(config_path)
    if config.get("workflow") != "native_controls":
        raise ValueError("native-control workflow declaration required")
    root.mkdir(parents=True, exist_ok=False)
    save(root / "config.json", config)
    tasks = {}
    for task, source in config["task_plans"].items():
        if task not in ("math500@off", "deveval@off"):
            raise ValueError("supplemental native workflow accepts only missing tasks")
        plan = checked_plan(source)
        if len(plan["items"]) != 100:
            raise ValueError("supplemental native control requires frozen100")
        directory = root / "tasks" / task
        directory.mkdir(parents=True)
        shutil.copy2(source, directory / "native-plan.json")
        tasks[task] = dict(n=100, plan_sha256=plan["plan_sha256"])
    files = {str(p.relative_to(root)): sha(p) for p in root.rglob("*.json")}
    code_pins = {
        str(p.relative_to(config["code"])): sha(p)
        for folder in ("kvt", "kvt_vllm", "scripts")
        for p in (Path(config["code"]) / folder).rglob("*.py")
    }
    save(root / "prepared.json", dict(tasks=tasks, files=files, code_pins=code_pins))


def preflight(root, config):
    prepared = read(root / "prepared.json")
    for name, pin in prepared["files"].items():
        if sha(root / name) != pin:
            raise ValueError("frozen native input changed")
    for name, pin in prepared["code_pins"].items():
        if sha(Path(config["code"]) / name) != pin:
            raise ValueError("frozen native code changed")
    return prepared


def run(root, config):
    prepared = preflight(root, config)
    for task in prepared["tasks"]:
        folder = root / "tasks" / task
        plan = read(folder / "native-plan.json")
        stem = "/run/tasks/" + task
        revisions = plan["quality"]["config"]["arms"]
        for phase in ("native-mini", "native-small", "heads"):
            marker = folder / (phase + ".done.json")
            if marker.exists():
                continue
            preflight(root, config)
            save(root / "status.json", dict(stage=phase, task=task, utc=time.time()))
            role = "mini" if phase == "native-mini" else "small"
            arm = "small" if role == "mini" else "big"
            common = [
                "--plan",
                stem + "/native-plan.json",
                "--model",
                "/models/" + ("Mini" if role == "mini" else "Small"),
                "--revision",
                revisions[arm]["revision"],
                "--tp",
                "8",
                "--engine-config",
                "/engine.json",
                "--batch-tokens",
                str(config["mini_batch_tokens" if role == "mini" else "target_batch_tokens"]),
                "--gpu-memory-utilization",
                ".96",
            ]
            if phase == "heads":
                command = [
                    "-m",
                    "kvt_vllm.inkling_pilot",
                    "capture",
                    "--role",
                    "small",
                    "--directory",
                    stem + "/heads",
                    *common,
                ]
            else:
                command = [
                    "-m",
                    "kvt_vllm.inkling_native_batch",
                    "--arm",
                    arm,
                    "--batch-size",
                    "8",
                    "--directory",
                    stem + "/" + phase,
                    *common,
                ]
            execute(config, root, task + "-" + phase, command, gpu="all")
            subprocess.run(["sudo", "-n", "chown", "-R", f"{config['uid']}:{config['gid']}", str(folder)], check=True)
            save(marker, dict(command=command, utc=time.time()))
        remote = config["remote"].rstrip("/") + "/tasks/" + task
        for action in ("copy", "check"):
            subprocess.run(
                [
                    config.get("rclone", "rclone"),
                    action,
                    str(folder),
                    remote,
                    *(["--download", "--one-way"] if action == "check" else []),
                ],
                check=True,
            )
        save(folder / "archive-verified.json", dict(remote=remote, plan_sha256=sha(folder / "native-plan.json")))
    save(root / "status.json", dict(stage="complete", tasks=list(prepared["tasks"]), utc=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "preflight"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.config)
    else:
        print(preflight(args.root, read(args.root / "config.json"))["tasks"])


if __name__ == "__main__":
    main()
