"""Detached bounded supervisor; one scoped child, no unrelated process signals."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def write(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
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
            stream.flush()
            os.fsync(stream.fileno())
        # Publish complete JSON while retaining exclusive creation semantics.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--monitor", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.protocol.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("protocol binding drift")
    protocol = json.loads(args.protocol.read_text())
    directory = Path(protocol["output_root"])
    directory.mkdir(parents=True, exist_ok=True)
    if not args.monitor:
        write(
            directory / "dispatch.json",
            {"unix": time.time(), "protocol_sha256": args.sha256},
        )
        proc = None
        try:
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
                "output": str(directory / "run-v1"),
            }
            write(directory / "monitor-launch.json", receipt)
        except BaseException as exception:
            if proc is not None:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=70)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=10)
                failure = {
                    "monitor_pid": proc.pid,
                    "monitor_returncode": proc.returncode,
                    "monitor_reaped": True,
                    "error": type(exception).__name__,
                }
                try:
                    write(directory / "dispatch-failed.json", failure)
                except OSError:
                    print(json.dumps(failure), file=sys.stderr)
            raise
        print(json.dumps(receipt))
        return
    child = None
    signals_received = []
    timed_out = False
    error = None

    def forward_signal(signum, _frame):
        signals_received.append(signum)
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, forward_signal)
    try:
        with (directory / "run.log").open("xb") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(args.protocol.parent / "multi_source_probe.py"),
                    "--protocol",
                    str(args.protocol),
                    "--protocol-sha256",
                    args.sha256,
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            write(
                directory / "launch.json",
                {
                    "pid": child.pid,
                    "monitor_pid": os.getpid(),
                    "started_unix": time.time(),
                },
            )
            if signals_received:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            child.wait(timeout=protocol["timeout_seconds"] + 60)
    except BaseException as exception:
        timed_out = isinstance(exception, subprocess.TimeoutExpired)
        error = {"type": type(exception).__name__, "message": str(exception)}
    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        if child is not None and child.poll() is None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    if sig == signal.SIGKILL:
                        raise
    write(
        directory / "exit.json",
        {
            "unix": time.time(),
            "returncode": None if child is None else child.returncode,
            "timed_out": timed_out,
            "pid": None if child is None else child.pid,
            "signals_received": signals_received,
            "error": error,
        },
    )


if __name__ == "__main__":
    main()
