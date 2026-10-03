"""Fail-safe local launcher for the one-case native-KeyNorm diagnostic."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
PROTOCOL_SHA = "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d"
FAILURE_SHA = "10afb13d50cfa4f5820ae5a9f3abf19e55a866733aa5db32be5a5d474d46aa26"
DIAGNOSTIC_SHA = "c09044b693842ba42fb42aa198c9b24dd8407244d817dd7bfacc79726568c3df"
FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
WriteJSON = Callable[[Path, Mapping[str, Any]], None]


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _stop(child: subprocess.Popen[Any], sent: list[str]) -> None:
    if child.poll() is not None:
        child.wait()
        return
    for name, seconds in (("SIGTERM", 15.0), ("SIGKILL", 15.0)):
        try:
            os.killpg(child.pid, getattr(signal, name))
            sent.append(name)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=seconds)
            return
        except subprocess.TimeoutExpired:
            continue
    child.wait(timeout=1)


def execute(
    arguments: Sequence[str],
    output: Path,
    environment: Mapping[str, str],
    *,
    timeout_seconds: float = 180.0,
    poll_seconds: float = 0.25,
    receipt_writer: WriteJSON = write_json,
) -> dict[str, Any]:
    """Run one owned process group and reap it on every post-Popen exit path."""

    output.mkdir(parents=True, exist_ok=False)
    requested: list[str] = []
    sent: list[str] = []
    child: subprocess.Popen[Any] | None = None
    primary: BaseException | None = None
    started = time.time()
    timed_out = False
    previous: dict[signal.Signals, Any] = {}

    def record(signum: int, _frame: Any) -> None:
        requested.append(signal.Signals(signum).name)

    for current in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        previous[current] = signal.getsignal(current)
        signal.signal(current, record)
    try:
        with (output / "run.log").open("xb") as log:
            child = subprocess.Popen(
                list(arguments),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(environment),
                start_new_session=True,
                close_fds=True,
            )
            launch = {
                "pid": child.pid,
                "monitor_pid": os.getpid(),
                "started_unix": started,
                "timeout_seconds": timeout_seconds,
                "diagnostic_sha256": DIAGNOSTIC_SHA,
                "original_protocol_sha256": PROTOCOL_SHA,
                "cublas_workspace_config": environment.get("CUBLAS_WORKSPACE_CONFIG"),
                **FLAGS,
            }
            receipt_writer(output / "launch.json", launch)
            deadline = time.monotonic() + timeout_seconds
            while child.poll() is None:
                if requested:
                    raise InterruptedError(
                        "launcher received " + ",".join(requested)
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                time.sleep(min(poll_seconds, remaining))
            if timed_out:
                _stop(child, sent)
            returncode = child.wait()
            result = {
                **launch,
                "finished_unix": time.time(),
                "returncode": returncode,
                "timed_out": timed_out,
                "signals_received": requested,
                "signals_sent": sent,
                "child_reaped": True,
            }
            receipt_writer(output / "exit.json", result)
            if timed_out:
                raise TimeoutError("diagnostic child exceeded 180-second bound")
            if returncode != 0:
                raise ChildProcessError(f"diagnostic child exited {returncode}")
            return result
    except BaseException as error:
        primary = error
        raise
    finally:
        if child is not None:
            try:
                _stop(child, sent)
            except BaseException as cleanup_error:
                if primary is None:
                    raise
                print(
                    f"secondary child cleanup failure: {cleanup_error!r}",
                    file=sys.stderr,
                )
        for current, handler in previous.items():
            signal.signal(current, handler)
        if primary is not None:
            common = {
                "pid": None if child is None else child.pid,
                "monitor_pid": os.getpid(),
                "started_unix": started,
                "finished_unix": time.time(),
                "error_type": type(primary).__name__,
                "error": str(primary),
                "signals_received": requested,
                "signals_sent": sent,
                "child_reaped": child is None or child.poll() is not None,
                "returncode": None if child is None else child.returncode,
                **FLAGS,
            }
            for name in ("error.json", "exit.json"):
                path = output / name
                if path.exists():
                    continue
                try:
                    write_json(path, common)
                except BaseException as receipt_error:
                    print(
                        f"secondary {name} write failure: {receipt_error!r}",
                        file=sys.stderr,
                    )


def main() -> None:
    script = ROOT / "parity_diagnostic.py"
    if hashlib.sha256(script.read_bytes()).hexdigest() != DIAGNOSTIC_SHA:
        raise RuntimeError("diagnostic code changed")
    output = ROOT / "attempt-v1"
    environment = dict(os.environ)
    environment.update(
        CUDA_VISIBLE_DEVICES="GPU-6921986c-762e-7cca-b03f-abc354e13109",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TOKENIZERS_PARALLELISM="false",
    )
    arguments = [
        PYTHON,
        str(script),
        "--code-root",
        str(PARENT / "code-v1"),
        "--parent-protocol",
        str(PARENT / "code-v1/protocol-gh200-v1.json"),
        "--parent-protocol-sha256",
        PROTOCOL_SHA,
        "--parent-failure",
        str(PARENT / "attempt-v1/gh200/run-v1/FAILED.json"),
        "--parent-failure-sha256",
        FAILURE_SHA,
        "--installed-normalization",
        str(PARENT / "installed-normalization-v1.json"),
        "--installed-normalization-sha256",
        "8d21181f1b22d84e20c853c53cd9feb252293eab51be16197a1ed81ecbf5c6a3",
        "--output",
        str(output / "run-v1"),
    ]
    result = execute(arguments, output, environment)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
