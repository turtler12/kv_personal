"""Execute a host's frozen benchmark queue and resume completed task phases."""

import argparse
import fcntl
import subprocess
import sys
from pathlib import Path

from scripts.inkling_confirmation_run import IMAGE, read, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    config = read(a.root / "config.json")
    tasks = read(a.root / "queue.json")
    with (a.root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in tasks:
            source = a.root / "inputs" / name
            out = a.root / "runs" / name
            save(a.root / "queue-status.json", dict(task=name, stage="running"))
            if not (out / "prepared.json").exists():
                cmd = [
                    "sudo",
                    "-n",
                    "docker",
                    "run",
                    "--rm",
                    "--user",
                    "1000:1000",
                    "-e",
                    "PYTHONPATH=/code",
                    "-v",
                    config["code"] + ":/code:ro",
                    "-v",
                    str(a.root) + ":/work",
                    "-v",
                    config["models"] + ":/models:ro",
                    "-v",
                    config["opening"] + ":/opening:ro",
                    "--entrypoint",
                    "python3",
                    IMAGE,
                    "-m",
                    "scripts.inkling_chart100_run",
                    "prepare",
                    "--plan",
                    "/work/inputs/" + name + "/plan.json",
                    "--tokenizer",
                    "/models/Mini/tokenizer.json",
                    "--output",
                    "/work/runs/" + name,
                ]
                cmd += (
                    ["--options", "/work/inputs/" + name + "/options.json"]
                    if (source / "options.json").exists()
                    else ["--opening", "/opening"]
                )
                with (a.root / (name + ".prepare.log")).open("a") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            if (out / "status.json").exists() and read(out / "status.json")["stage"] == "generation_complete":
                continue
            with (a.root / (name + ".supervisor.log")).open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.inkling_chart100_run",
                        "run",
                        "--config",
                        str(a.root / "config.json"),
                        "--output",
                        str(out),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        save(a.root / "queue-status.json", dict(stage="complete", tasks=tasks))


if __name__ == "__main__":
    main()
