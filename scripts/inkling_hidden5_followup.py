"""CPU-only native-query follow-up after the first matched students have frozen."""

import datetime
import os
import subprocess
import time
from pathlib import Path

from scripts.inkling_quality_v4_queue import IMAGE, read, write


def run():
    q = Path("/home/ubuntu/quality-hillclimb-20261210")
    capture = Path("/home/ubuntu/inkling-reading-capture-20261210-v4")
    root = q / "hidden-query-followup"
    root.mkdir(exist_ok=False)
    deadline = datetime.datetime(2026, 12, 10, 17, 43, tzinfo=datetime.timezone.utc).timestamp()  # noqa: UP017
    state = dict(pid=os.getpid(), waiting=True, cpu_only=True, runs=[])
    write(root / "status.json", state)
    while time.time() < deadline - 600:
        status = read(q / "v4-quality-training/status.json")
        if status.get("complete"):
            assert status["all_hidden"], "no hidden captures available for follow-up"
            break
        if (q / "NO_NEW_JOBS").exists():
            return
        time.sleep(15)
    else:
        raise RuntimeError("not enough remaining time to start hidden follow-up")
    state["waiting"] = False
    common = [
        "--data",
        str(capture / "captures"),
        "--queries",
        str(capture / "captures/query-shards"),
        "--artifact-root",
        str(capture),
    ]
    candidates = q / "candidates"
    candidate = candidates / "v4-small5-hidden-rrr-query"
    specs = [
        (
            "readout-before",
            "scripts.inkling_hidden5_readout",
            common
            + [
                "--base",
                str(candidates / "v4-small5-kv-control"),
                "--affine",
                str(candidates / "v4-small5-hidden-affine"),
                "--reduced",
                str(candidates / "v4-small5-hidden-rrr-selected"),
                "--output",
                str(root / "readout-before.json"),
                "--threads",
                "32",
            ],
        ),
        (
            "fit",
            "scripts.inkling_hidden5_query_fit",
            common
            + [
                "--sidecar",
                str(q / "v4-query-position-sidecar.json"),
                "--initial",
                str(candidates / "v4-small5-hidden-rrr-selected"),
                "--output",
                str(candidate),
                "--threads",
                "32",
            ],
        ),
        (
            "dev-overlay",
            "scripts.inkling_v4_dev_overlay",
            [
                "--plan",
                str(capture / "tail1024-plan.json"),
                "--exports",
                str(capture / "dev12-exports/summary.json"),
                "--inputs",
                "/home/ubuntu/inkling-global-student-20261210/repl12-anchors/small5-mixed",
                "--receiver",
                "/home/ubuntu/inkling-global-student-20261210/repl12-anchors/small",
                "--weights",
                str(candidate),
                "--artifact-root",
                str(capture),
                "--output",
                str(q / "v4-dev12-overlays"),
                "--kind",
                "hidden",
                "--label",
                "hidden-rrr-query",
                "--threads",
                "32",
            ],
        ),
    ]
    for name, module, flags in specs:
        if time.time() > deadline - 120 or (q / "NO_NEW_JOBS").exists():
            raise RuntimeError("new work cutoff")
        container = "inkling-hidden-query-" + name
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "--runtime",
            "runc",
            "--cpuset-cpus",
            "24-55",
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
            "OMP_NUM_THREADS=32",
            "-e",
            "MKL_NUM_THREADS=32",
            IMAGE,
            "-m",
            module,
            *flags,
        ]
        row = dict(name=name, command=command, started=time.time())
        state["runs"].append(row)
        write(root / "status.json", state)
        with (root / (name + ".log")).open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "stop", "--timeout", "10", container], check=False)
                raise RuntimeError("follow-up cutoff reached") from None
        row.update(returncode=code, finished=time.time())
        write(root / "status.json", state)
        assert code == 0, f"{name} failed; exact log retained"
    state.update(complete=True)
    write(root / "status.json", state)
    rclone = "/home/ubuntu/.local/bin/rclone"
    prefix = "r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/"
    for source in (root, candidate, q / "v4-dev12-overlays"):
        destination = prefix + str(source.relative_to(q))
        subprocess.run([rclone, "copy", str(source), destination, "--transfers", "12"], check=True)
        subprocess.run([rclone, "check", str(source), destination, "--download", "--one-way"], check=True)
    (root / "ARCHIVE_VERIFIED").write_text("R2 download checks passed\n")


if __name__ == "__main__":
    run()
