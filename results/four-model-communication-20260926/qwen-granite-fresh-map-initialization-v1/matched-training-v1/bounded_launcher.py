"""Verified-file-descriptor launcher for fresh-map paired training."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence


PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
GPU_UUID = "GPU-6921986c-762e-7cca-b03f-abc354e13109"
LOCK_PATH = Path("/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock")
LOCK_DEVICE = 64769
LOCK_INODE = 19190451
REMOTE_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/matched-training-v1"
TIMEOUT_SECONDS = 3600
INNER_TIMEOUT_SECONDS = 3480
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


def sha256(path: Path) -> str:
    return hashlib.sha256(read_regular(path)).hexdigest()


def read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("regular bound file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError("bound file changed during read")
        return raw
    finally:
        os.close(descriptor)


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary: Path | None = None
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


def _stop_monitor(monitor: subprocess.Popen[Any]) -> None:
    """Allow the monitor to finish its own bounded child cleanup first."""

    if monitor.poll() is not None:
        monitor.wait()
        return
    try:
        os.killpg(monitor.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        monitor.wait(timeout=40.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(monitor.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    monitor.wait(timeout=15.0)


def execute(
    arguments: Sequence[str],
    output: Path,
    environment: Mapping[str, str],
    lock_path: Path,
    lock_device: int,
    lock_inode: int,
    *,
    timeout_seconds: float,
    poll_seconds: float = 0.25,
    receipt_writer: WriteJSON = write_json,
    pre_spawn: Callable[[], None] | None = None,
    pass_fds: Sequence[int] = (),
) -> dict[str, Any]:
    """Hold the original lock and reap the owned process group on every exit."""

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
        with lock_path.open("r") as lock:
            identity = os.fstat(lock.fileno())
            if (identity.st_dev, identity.st_ino) != (lock_device, lock_inode):
                raise RuntimeError("original H100 lock identity changed")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            output.mkdir(parents=True, exist_ok=True)
            run_output = output / "run-v1"
            if run_output.exists():
                raise FileExistsError(f"refusing existing producer output {run_output}")
            try:
                with (output / "run.log").open("xb") as log:
                    if pre_spawn is not None:
                        pre_spawn()
                    child = subprocess.Popen(
                        list(arguments),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(environment),
                        start_new_session=True,
                        close_fds=True,
                        pass_fds=tuple(pass_fds),
                    )
                    launch = {
                        "pid": child.pid,
                        "monitor_pid": os.getpid(),
                        "started_unix": started,
                        "timeout_seconds": timeout_seconds,
                        "config_sha256": environment["PROBE_CONFIG_SHA256"],
                        "cublas_workspace_config": environment.get(
                            "CUBLAS_WORKSPACE_CONFIG"
                        ),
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
                        raise TimeoutError("probe child exceeded configured bound")
                    if returncode != 0:
                        raise ChildProcessError(f"probe child exited {returncode}")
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
    except BaseException as error:
        primary = error
        raise
    finally:
        for current, handler in previous.items():
            signal.signal(current, handler)
        if primary is not None and output.is_dir():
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


def _open_bound_file(
    record: Any, expected: Path
) -> tuple[int, tuple[int, int, int, int]]:
    if (
        not isinstance(record, Mapping)
        or set(record) != {"path", "bytes", "sha256"}
        or Path(str(record["path"])) != expected
        or type(record["bytes"]) is not int
    ):
        raise RuntimeError(f"bound code changed: {expected}")
    descriptor = os.open(expected, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"bound code changed: {expected}")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = expected.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        verified = identity(after)
        if (
            identity(before) != verified
            or verified != identity(current)
            or len(raw) != after.st_size
            or len(raw) != record["bytes"]
            or hashlib.sha256(raw).hexdigest() != record["sha256"]
        ):
            raise RuntimeError(f"bound code changed: {expected}")
        os.lseek(descriptor, 0, os.SEEK_SET)
        return descriptor, verified
    except BaseException:
        os.close(descriptor)
        raise


def _recheck_descriptor(descriptor: int, identity: tuple[int, int, int, int]) -> None:
    current = os.fstat(descriptor)
    if (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
    ) != identity:
        raise RuntimeError("verified executable changed before spawn")


def _descriptor_path(descriptor: int) -> str:
    return f"/proc/self/fd/{descriptor}"


def _dispatch(
    launcher: str,
    config_path: Path,
    config_sha256: str,
    output_parent: Path,
    pre_spawn: Callable[[], None] | None = None,
    pass_fds: Sequence[int] = (),
    receipt_launcher: str | None = None,
) -> Mapping[str, Any]:
    output_parent.mkdir(parents=True, exist_ok=False)
    monitor_log = output_parent / "monitor.log"
    monitor_arguments = [
        PYTHON,
        str(launcher),
        "--config",
        str(config_path),
        "--config-sha256",
        config_sha256,
        "--monitor",
    ]
    receipt_arguments = list(monitor_arguments)
    if receipt_launcher is not None:
        receipt_arguments[1] = receipt_launcher
    monitor: subprocess.Popen[Any] | None = None
    try:
        with monitor_log.open("xb") as log:
            if pre_spawn is not None:
                pre_spawn()
            monitor = subprocess.Popen(
                monitor_arguments,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                pass_fds=tuple(pass_fds),
            )
        receipt = {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-dispatch/v1",
            "monitor_pid": monitor.pid,
            "unix": time.time(),
            "config_sha256": config_sha256,
            "output": str(output_parent / "run-v1"),
            **FLAGS,
        }
        write_json(output_parent / "dispatch.json", receipt)
        write_json(
            output_parent / "monitor-launch.json",
            {
                **receipt,
                "schema": "qwen-granite-fresh-map-initialization-paired-training-monitor-launch/v1",
                "arguments": receipt_arguments,
            },
        )
        return receipt
    except BaseException:
        if monitor is not None:
            _stop_monitor(monitor)
        raise


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--monitor", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    config_path = arguments.config.resolve()
    config_raw = read_regular(config_path)
    if hashlib.sha256(config_raw).hexdigest() != arguments.config_sha256:
        raise RuntimeError("probe config changed")
    config = json.loads(config_raw)
    timeout = config.get("timeout_seconds")
    if (
        config.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-config/v1"
        or timeout != TIMEOUT_SECONDS
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT_SECONDS
        or config.get("lock")
        != {"path": str(LOCK_PATH), "device": LOCK_DEVICE, "inode": LOCK_INODE}
        or config.get("cuda", {}).get("gpu_uuid") != GPU_UUID
        or config.get("output_root") != REMOTE_ROOT + "/attempt-v1"
        or config.get("flags") != FLAGS
    ):
        raise RuntimeError("launcher config contract changed")
    driver = config_path.parent / "training_phase.py"
    launcher = config_path.parent / "bounded_launcher.py"
    driver_fd, driver_identity = _open_bound_file(
        config.get("code", {}).get("driver"), driver
    )
    try:
        launcher_fd, launcher_identity = _open_bound_file(
            config.get("code", {}).get("launcher"), launcher
        )
    except BaseException:
        os.close(driver_fd)
        raise
    output_parent = Path(config["output_root"])
    output = output_parent / "run-v1"
    environment = dict(os.environ)
    environment.update(
        CUDA_VISIBLE_DEVICES=GPU_UUID,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TOKENIZERS_PARALLELISM="false",
        PROBE_CONFIG_SHA256=arguments.config_sha256,
    )
    child_arguments = [
        PYTHON,
        _descriptor_path(driver_fd),
        "--config",
        str(config_path),
        "--config-sha256",
        arguments.config_sha256,
        "--output",
        str(output),
    ]

    def pre_spawn() -> None:
        if sha256(config_path) != arguments.config_sha256:
            raise RuntimeError("probe config changed before spawn")
        _recheck_descriptor(driver_fd, driver_identity)
        _recheck_descriptor(launcher_fd, launcher_identity)

    try:
        if arguments.monitor:
            result = execute(
                child_arguments,
                output_parent,
                environment,
                LOCK_PATH,
                LOCK_DEVICE,
                LOCK_INODE,
                timeout_seconds=float(timeout),
                pre_spawn=pre_spawn,
                pass_fds=(driver_fd,),
            )
        else:
            result = _dispatch(
                _descriptor_path(launcher_fd),
                config_path,
                arguments.config_sha256,
                output_parent,
                pre_spawn=pre_spawn,
                pass_fds=(launcher_fd,),
                receipt_launcher=str(launcher),
            )
    finally:
        os.close(driver_fd)
        os.close(launcher_fd)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
