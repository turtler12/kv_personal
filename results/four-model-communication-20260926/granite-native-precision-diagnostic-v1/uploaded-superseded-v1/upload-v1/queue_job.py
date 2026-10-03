"""Detached bounded supervisor; one scoped child, no unrelated process signals."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write(path, value):
    with path.open("x") as stream:
        json.dump(
            {
                **value,
                **{
                    k: False
                    for k in (
                        "quality_certified",
                        "qualification_allowed",
                        "route_qualified",
                        "promotion_allowed",
                        "winner_selected",
                    )
                },
            },
            stream,
            indent=2,
            sort_keys=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--monitor", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.protocol.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("protocol binding drift")
    protocol = json.loads(args.protocol.read_text())
    directory = Path(protocol["output"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    if not args.monitor:
        write(
            directory / "dispatch.json",
            {"unix": time.time(), "protocol_sha256": args.sha256},
        )
        with (directory / "monitor.log").open("xb") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--protocol",
                    str(args.protocol),
                    "--sha256",
                    args.sha256,
                    "--monitor",
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        receipt = {
            "monitor_pid": proc.pid,
            "unix": time.time(),
            "output": protocol["output"],
        }
        write(directory / "monitor-launch.json", receipt)
        print(json.dumps(receipt))
        return
    with (directory / "run.log").open("xb") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(args.protocol.parent / "precision_driver.py"),
                "--protocol",
                str(args.protocol),
                "--sha256",
                args.sha256,
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        signals_received = []

        def forward_signal(signum, _frame):
            signals_received.append(signum)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)

        signal.signal(signal.SIGTERM, forward_signal)
        signal.signal(signal.SIGINT, forward_signal)
        write(
            directory / "launch.json",
            {"pid": proc.pid, "monitor_pid": os.getpid(), "started_unix": time.time()},
        )
        timed_out = False
        try:
            code = proc.wait(
                timeout=protocol["queue_timeout_seconds"]
                + protocol["runtime_timeout_seconds"]
                + 120
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                code = proc.wait(timeout=30)
    write(
        directory / "exit.json",
        {
            "unix": time.time(),
            "returncode": code,
            "timed_out": timed_out,
            "pid": proc.pid,
            "signals_received": signals_received,
        },
    )


if __name__ == "__main__":
    main()
