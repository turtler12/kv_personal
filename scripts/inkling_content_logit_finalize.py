"""CPU-only audit, conditional dev caches and verified R2 backup after GPU release."""

import json
import os
import subprocess
from pathlib import Path

Q = Path("/home/ubuntu/quality-hillclimb-20261210")
W = Q / "content-logit-v3b-window"
CODE = Q / "content-logit-v3b-code"
DEV = Q / "content-logit-v3b-dev12"
R = Path("/home/ubuntu/inkling-global-student-20261210")
V = Path("/home/ubuntu/inkling-reading-capture-20261210-v4")
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"


def cpu(module, args):
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--rm",
        "--runtime",
        "runc",
        "--cpuset-cpus",
        "92-107",
        "--entrypoint",
        "python3",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "-e",
        "PYTHONPATH=/work",
        "-v",
        str(CODE) + ":/work:ro",
        "-v",
        "/home/ubuntu:/home/ubuntu",
        "-w",
        "/work",
        IMAGE,
        "-m",
        module,
        *map(str, args),
    ]
    return subprocess.run(command, check=False).returncode


def main():
    released = json.loads((W / "RELEASED.json").read_text())
    assert released["owner"] == "content-logit-v3b-20261210" and not released["owned_containers_remaining"]
    status = dict(complete_fit=(W / "fit/summary.json").exists(), gpu_calls=0)
    if status["complete_fit"]:
        status["audit_returncode"] = cpu(
            "scripts.inkling_content_logit_audit",
            [
                "--data",
                W / "prepared",
                "--fit",
                W / "fit",
                "--capture",
                W / "reference",
                "--tokenizer",
                "/home/ubuntu/inkling-day1/models/Small",
                "--output",
                W / "audit.json",
            ],
        )
        if status["audit_returncode"] == 0:
            status["overlay_returncode"] = cpu(
                "scripts.inkling_receiver_logit_overlay",
                [
                    "--protocol",
                    "content-v3b",
                    "--fit",
                    W / "fit",
                    "--audit",
                    W / "audit.json",
                    "--weights",
                    R / "compact-grid-query-true",
                    "--base",
                    R / "repl12-grid-query-true",
                    "--exports",
                    V / "dev12-exports/summary.json",
                    "--output",
                    DEV,
                    "--threads",
                    "16",
                ],
            )
    (W / "finalization-status.json").write_text(json.dumps(status, indent=2) + "\n")
    folders = [W, CODE, Q / "content-logit-v3b-reference"]
    if DEV.exists():
        folders.append(DEV)
    tool = "/home/ubuntu/.local/bin/rclone"
    env = dict(os.environ, RCLONE_CONFIG="/home/ubuntu/.config/rclone/rclone.conf")
    for folder in folders:
        remote = "r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/" + folder.name
        subprocess.run([tool, "copy", str(folder), remote, "--transfers", "4"], env=env, check=True)
        subprocess.run([tool, "check", str(folder), remote, "--download", "--one-way"], env=env, check=True)
    (W / "ARCHIVE_VERIFIED").write_text(
        "All actual native trajectories, fit/calibration records, source runtime and eligible dev caches read-back verified.\n"
    )


if __name__ == "__main__":
    main()
