"""Launch one detached native-relative transfer run with bounded cleanup."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


RUNTIME_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
TIMEOUT_SECONDS = 3600


class TransferLaunchError(ValueError):
    """Raised when launch evidence differs from the frozen protocol."""


class MonitorInterrupted(RuntimeError):
    """Raised when an external signal interrupts the detached monitor."""


def _interrupt_monitor(signum: int, _frame: Any) -> None:
    try:
        name = signal.Signals(signum).name
    except ValueError:
        name = str(signum)
    raise MonitorInterrupted(f"monitor received {name}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_exclusive(path: Path, value: dict[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _binding(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "bytes"}:
        raise TransferLaunchError(f"{label} binding must have exact path/sha256/bytes fields")
    path_value, digest, size = value["path"], value["sha256"], value["bytes"]
    if not isinstance(path_value, str) or not path_value:
        raise TransferLaunchError(f"{label} binding path is invalid")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise TransferLaunchError(f"{label} binding sha256 is invalid")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise TransferLaunchError(f"{label} binding bytes is invalid")
    path = Path(path_value)
    if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
        raise TransferLaunchError(f"{label} binding differs from disk")
    return value


def _load_protocol(protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    if (
        len(protocol_sha256) != 64
        or any(character not in "0123456789abcdef" for character in protocol_sha256)
        or not protocol_path.is_file()
        or _sha256(protocol_path) != protocol_sha256
    ):
        raise TransferLaunchError("protocol hash differs")
    try:
        protocol = json.loads(protocol_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise TransferLaunchError("protocol is not valid JSON") from error
    if not isinstance(protocol, dict):
        raise TransferLaunchError("protocol must be an object")
    code = protocol.get("code")
    if not isinstance(code, dict) or not {"driver", "launch"}.issubset(code):
        raise TransferLaunchError("protocol code bindings are incomplete")
    driver = _binding(code["driver"], label="driver")
    launch = _binding(code["launch"], label="launch")
    if Path(launch["path"]).resolve() != Path(__file__).resolve():
        raise TransferLaunchError("protocol launch binding does not name this launcher")
    timeout = protocol.get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout != TIMEOUT_SECONDS:
        raise TransferLaunchError("protocol timeout_seconds must equal 3600")
    output_value = protocol.get("output_root")
    if not isinstance(output_value, str) or not output_value:
        raise TransferLaunchError("protocol output_root is invalid")
    output_root = Path(output_value)
    if not output_root.is_dir():
        raise TransferLaunchError("protocol output_root must be an existing directory")
    return {**protocol, "_driver_path": driver["path"], "_output_root": output_root}


def _terminate(process: subprocess.Popen[Any]) -> None:
    """Terminate only the driver's process group created by this monitor."""

    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=20)


def _object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise TransferLaunchError(f"{label} is missing or is not a regular file")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise TransferLaunchError(f"{label} is not valid JSON") from error
    if not isinstance(value, dict):
        raise TransferLaunchError(f"{label} must be an object")
    return value


def finish_success(
    protocol: dict[str, Any],
    prefix: Path,
    protocol_sha256: str,
    driver_pid: int,
) -> dict[str, Any]:
    """Publish terminal success only after artifacts, cleanup, and lock release."""

    result_path = prefix / "result.json"
    result = _object(result_path, label="result")
    result_sha256 = _sha256(result_path)
    completion = _object(prefix / "WORK-COMPLETE.json", label="work completion")
    if (
        result.get("protocol_sha256") != protocol_sha256
        or result.get("quality_certified") is not False
        or completion.get("protocol_sha256") != protocol_sha256
        or completion.get("result_sha256") != result_sha256
        or completion.get("quality_certified") is not False
    ):
        raise TransferLaunchError("work completion does not bind the successful result")

    expected_cleanup = {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }
    for stage in ("source", "initialization_scratch", "recipient"):
        cleanup = _object(prefix / stage / "cleanup.json", label=f"{stage} cleanup")
        if cleanup != expected_cleanup:
            raise TransferLaunchError(f"{stage} cleanup is not strict zero")

    lock_binding = protocol.get("lock")
    if (
        not isinstance(lock_binding, dict)
        or set(lock_binding) != {"path", "device", "inode"}
        or not isinstance(lock_binding.get("path"), str)
        or isinstance(lock_binding.get("device"), bool)
        or not isinstance(lock_binding.get("device"), int)
        or isinstance(lock_binding.get("inode"), bool)
        or not isinstance(lock_binding.get("inode"), int)
    ):
        raise TransferLaunchError("protocol lock binding is invalid")
    lock_path = Path(lock_binding["path"])
    try:
        lock = lock_path.open("r+")
    except OSError as error:
        raise TransferLaunchError("persistent lock cannot be opened") from error
    try:
        stat = os.fstat(lock.fileno())
        if (stat.st_dev, stat.st_ino) != (
            lock_binding["device"],
            lock_binding["inode"],
        ):
            raise TransferLaunchError("persistent lock was replaced")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise TransferLaunchError("persistent lock remains held") from error
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    finally:
        lock.close()

    done = {
        "result_sha256": result_sha256,
        "protocol_sha256": protocol_sha256,
        "driver_pid": driver_pid,
        "exit_code": 0,
        "lock_released": True,
        "quality_certified": False,
    }
    _write_exclusive(prefix / "DONE.json", done)
    return done


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--monitor", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    protocol = _load_protocol(args.protocol, args.protocol_sha256)
    prefix = protocol["_output_root"] / "run-v1"
    command = [
        RUNTIME_PYTHON,
        "-u",
        protocol["_driver_path"],
        "--protocol",
        str(args.protocol),
        "--protocol-sha256",
        args.protocol_sha256,
    ]
    if not args.monitor:
        _write_exclusive(
            prefix.with_suffix(".dispatch.json"),
            {
                "unix": time.time(),
                "command": command,
                "protocol_sha256": args.protocol_sha256,
                "quality_certified": False,
            },
        )
        monitor_command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--protocol",
            str(args.protocol),
            "--protocol-sha256",
            args.protocol_sha256,
            "--monitor",
        ]
        with prefix.with_suffix(".monitor.log").open("x") as log:
            monitor = subprocess.Popen(
                monitor_command,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(json.dumps({"monitor_pid": monitor.pid, "output": str(prefix)}, sort_keys=True))
        return

    process: subprocess.Popen[Any] | None = None
    error: dict[str, str] | None = None
    started = time.time()
    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)
    }
    for signum in previous_handlers:
        signal.signal(signum, _interrupt_monitor)
    try:
        with prefix.with_suffix(".log").open("x") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            _write_exclusive(
                prefix.with_suffix(".launch.json"),
                {
                    "pid": process.pid,
                    "monitor_pid": os.getpid(),
                    "unix": started,
                    "command": command,
                    "protocol_sha256": args.protocol_sha256,
                },
            )
            returncode = process.wait(timeout=TIMEOUT_SECONDS)
            if returncode != 0:
                raise subprocess.CalledProcessError(returncode, command)
            finish_success(protocol, prefix, args.protocol_sha256, process.pid)
    except BaseException as exception:
        error = {"type": type(exception).__name__, "message": str(exception)}
        raise
    finally:
        try:
            if error is not None and process is not None and process.poll() is None:
                try:
                    _terminate(process)
                except BaseException as cleanup_error:
                    error["cleanup_error"] = (
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            _write_exclusive(
                prefix.with_suffix(".exit.json"),
                {
                    "pid": None if process is None else process.pid,
                    "monitor_pid": os.getpid(),
                    "started_unix": started,
                    "finished_unix": time.time(),
                    "returncode": None if process is None else process.returncode,
                    "error": error,
                    "driver_running": process is not None and process.poll() is None,
                    "protocol_sha256": args.protocol_sha256,
                    "quality_certified": False,
                },
            )
        finally:
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)


if __name__ == "__main__":
    main()
