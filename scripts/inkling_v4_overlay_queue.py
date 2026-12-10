"""Wait for frozen CPU students and publish independent real-dev12 decoder inputs."""

import datetime
import os
import subprocess
import time
from pathlib import Path

from scripts.inkling_quality_v4_queue import IMAGE, read, write


def run():
    q = Path("/home/ubuntu/quality-hillclimb-20261210")
    capture = Path("/home/ubuntu/inkling-reading-capture-20261210-v4")
    anchors = Path("/home/ubuntu/inkling-global-student-20261210/repl12-anchors")
    output = q / "v4-dev12-overlays"
    output.mkdir(exist_ok=False)
    deadline = datetime.datetime(2026, 12, 10, 17, 43, tzinfo=datetime.timezone.utc).timestamp()  # noqa: UP017
    variants = [
        ("kv-control", "affine"),
        ("hidden-affine", "hidden"),
        ("hidden-rrr-selected", "hidden"),
        ("pooled-single", "pooled"),
        ("pooled-progressive", "pooled"),
    ]
    state = dict(pid=os.getpid(), cpu_only=True, completed=[], failed=[], waiting=True)
    write(output / "status.json", state)
    while time.time() < deadline:
        if (q / "NO_NEW_JOBS").exists():
            break
        ready = all(
            p.is_file()
            for p in (
                capture / "dev12-exports/summary.json",
                anchors / "mapping-complete.json",
                anchors / "small5-mixed/mapping.json",
            )
        )
        if not ready or not read(capture / "dev12-exports/summary.json").get("complete"):
            time.sleep(10)
            continue
        for label, kind in variants:
            if label in state["completed"] or label in state["failed"]:
                continue
            candidate = q / "candidates" / ("v4-small5-" + label)
            if (
                not (candidate / "index.json").exists()
                or not (candidate / ("candidate.json" if kind == "pooled" else "runtime-proof.json")).exists()
            ):
                continue
            name = "inkling-v4-overlay-" + label
            command = [
                "docker",
                "run",
                "--rm",
                "--name",
                name,
                "--runtime",
                "runc",
                "--cpuset-cpus",
                "56-63",
                "--label",
                "inkling.quality.owner=quality-hillclimb-20261210",
                "--ipc",
                "host",
                "--entrypoint",
                "python3",
                "-v",
                "/home/ubuntu:/home/ubuntu",
                "-w",
                str(q / "v4-quality-code"),
                "-e",
                "PYTHONPATH=" + str(q / "v4-quality-code"),
                "-e",
                "NVIDIA_VISIBLE_DEVICES=void",
                "-e",
                "CUDA_VISIBLE_DEVICES=",
                "-e",
                "OMP_NUM_THREADS=8",
                "-e",
                "MKL_NUM_THREADS=8",
                IMAGE,
                "-m",
                "scripts.inkling_v4_dev_overlay",
                "--plan",
                str(capture / "tail1024-plan.json"),
                "--exports",
                str(capture / "dev12-exports/summary.json"),
                "--inputs",
                str(anchors / "small5-mixed"),
                "--receiver",
                str(anchors / "small"),
                "--weights",
                str(candidate),
                "--artifact-root",
                str(capture),
                "--output",
                str(output),
                "--kind",
                kind,
                "--label",
                label,
                "--threads",
                "8",
            ]
            state.update(waiting=False, active=label, command=command)
            write(output / "status.json", state)
            with (output / (label + ".log")).open("w") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = process.wait(timeout=max(1, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    subprocess.run(["docker", "stop", "--timeout", "10", name], check=False)
                    raise RuntimeError("CPU mapping cutoff reached") from None
            state["completed" if code == 0 else "failed"].append(label)
            state.update(active=None, waiting=True)
            write(output / "status.json", state)
            if code == 0:
                print("decoder-ready", str(output / label), flush=True)
        if len(state["completed"]) + len(state["failed"]) == len(variants):
            state.update(complete=True)
            write(output / "status.json", state)
            break
        time.sleep(10)
    # Preserve partial successful variants too; failures retain their exact logs.
    rclone = "/home/ubuntu/.local/bin/rclone"
    destination = "r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/v4-dev12-overlays"
    subprocess.run([rclone, "copy", str(output), destination, "--transfers", "12"], check=True)
    subprocess.run([rclone, "check", str(output), destination, "--download", "--one-way"], check=True)
    (output / "ARCHIVE_VERIFIED").write_text("R2 download check passed\n")


if __name__ == "__main__":
    run()
