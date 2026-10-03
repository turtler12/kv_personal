from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("olmo_launch_probe", HERE / "launch_probe.py")
assert SPEC and SPEC.loader
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def _sleep() -> list[str]:
    return [sys.executable, "-c", "import time; time.sleep(60)"]


def _lock(tmp_path: Path) -> tuple[Path, int, int]:
    path = tmp_path / "lock"
    path.write_text("")
    value = path.stat()
    return path, value.st_dev, value.st_ino


def _environment() -> dict[str, str]:
    return {**os.environ, "PROBE_CONFIG_SHA256": "a" * 64}


def _absent(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_receipt_failure_reaps_child_and_releases_lock(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)

    def fail(path: Path, value: object) -> None:
        del value
        assert path.name == "launch.json"
        raise OSError("injected receipt failure")

    with pytest.raises(OSError, match="injected receipt failure"):
        launcher.execute(
            _sleep(),
            tmp_path / "attempt",
            _environment(),
            lock,
            device,
            inode,
            timeout_seconds=5,
            poll_seconds=0.02,
            receipt_writer=fail,
        )
    error = json.loads((tmp_path / "attempt/error.json").read_text())
    assert error["child_reaped"] is True
    assert _absent(error["pid"])
    with lock.open("r") as stream:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_receipt_failure_stops_child_before_releasing_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lock, device, inode = _lock(tmp_path)
    original_stop = launcher._stop
    observed: list[bool] = []

    def checked_stop(child: Any, sent: list[str]) -> None:
        import fcntl

        with lock.open("r") as contender:
            try:
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                observed.append(True)
            else:
                observed.append(False)
        original_stop(child, sent)

    monkeypatch.setattr(launcher, "_stop", checked_stop)

    def fail(_path: Path, _value: object) -> None:
        raise OSError("receipt failed")

    with pytest.raises(OSError, match="receipt failed"):
        launcher.execute(
            _sleep(),
            tmp_path / "attempt",
            _environment(),
            lock,
            device,
            inode,
            timeout_seconds=5,
            receipt_writer=fail,
        )
    assert observed == [True]


def test_busy_or_wrong_lock_creates_no_attempt(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)
    with pytest.raises(RuntimeError, match="lock identity"):
        launcher.execute(
            [sys.executable, "-c", "pass"],
            tmp_path / "wrong",
            _environment(),
            lock,
            device,
            inode + 1,
        )
    assert not (tmp_path / "wrong").exists()

    import fcntl

    with lock.open("r") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            launcher.execute(
                [sys.executable, "-c", "pass"],
                tmp_path / "busy",
                _environment(),
                lock,
                device,
                inode,
            )
    assert not (tmp_path / "busy").exists()


def test_interrupt_reaps_only_owned_process_group(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)

    def interrupt() -> None:
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(InterruptedError, match="SIGTERM"):
        launcher.execute(
            _sleep(),
            tmp_path / "attempt",
            _environment(),
            lock,
            device,
            inode,
            timeout_seconds=5,
            poll_seconds=0.02,
        )
    thread.join(timeout=2)
    error = json.loads((tmp_path / "attempt/error.json").read_text())
    assert error["signals_received"] == ["SIGTERM"]
    assert error["signals_sent"] == ["SIGTERM"]
    assert error["child_reaped"] is True
    assert _absent(error["pid"])


def test_execute_creates_empty_child_output_separate_from_launcher_receipts(
    tmp_path: Path,
) -> None:
    lock, device, inode = _lock(tmp_path)
    output_parent = tmp_path / "attempt-v1"
    child_output = output_parent / "run-v1"
    program = (
        "import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "assert p.is_dir() and not list(p.iterdir()); "
        "(p/'observed.json').write_text(json.dumps({'empty':True}))"
    )
    result = launcher.execute(
        [sys.executable, "-c", program, str(child_output)],
        output_parent,
        _environment(),
        lock,
        device,
        inode,
        timeout_seconds=5,
    )
    assert result["returncode"] == 0
    assert json.loads((child_output / "observed.json").read_text()) == {"empty": True}
    assert (output_parent / "run.log").is_file()
    assert (output_parent / "launch.json").is_file()
    assert not (child_output / "launch.json").exists()


def test_main_constructs_exact_driver_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "source_feasibility.py"
    driver.write_text("driver")
    copied_launcher = code / "launch_probe.py"
    copied_launcher.write_bytes((HERE / "launch_probe.py").read_bytes())
    config = {
        "schema": "olmo-granite-source-capacity-config/v1",
        "timeout_seconds": 600,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": "/home/ubuntu/model-mesh-20260926/olmo-granite-source-capacity-v1/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {
            "driver": {
                "path": str(driver),
                "bytes": driver.stat().st_size,
                "sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
            },
            "launcher": {
                "path": str(copied_launcher),
                "bytes": copied_launcher.stat().st_size,
                "sha256": hashlib.sha256(copied_launcher.read_bytes()).hexdigest(),
            },
        },
    }
    config_path = code / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, Any] = {}

    def fake_dispatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.update(args=args, kwargs=kwargs)
        return {"monitor_pid": 123}

    monkeypatch.setattr(launcher, "_dispatch", fake_dispatch)
    monkeypatch.setattr(launcher, "__file__", str(copied_launcher))
    launcher.main(["--config", str(config_path), "--config-sha256", digest])
    assert observed["args"] == (
        copied_launcher,
        config_path,
        digest,
        Path(config["output_root"]),
    )


def test_monitor_main_constructs_exact_driver_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "source_feasibility.py"
    driver.write_text("driver")
    copied_launcher = code / "launch_probe.py"
    copied_launcher.write_bytes((HERE / "launch_probe.py").read_bytes())
    output_parent = tmp_path / "attempt-v1"
    output_parent.mkdir()
    config = {
        "schema": "olmo-granite-source-capacity-config/v1",
        "timeout_seconds": 600,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": str(output_parent),
        "flags": launcher.FLAGS,
        "code": {
            "driver": {
                "path": str(driver), "bytes": driver.stat().st_size,
                "sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
            },
            "launcher": {
                "path": str(copied_launcher), "bytes": copied_launcher.stat().st_size,
                "sha256": hashlib.sha256(copied_launcher.read_bytes()).hexdigest(),
            },
        },
    }
    config_path = code / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, Any] = {}

    def fake_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.update(args=args, kwargs=kwargs)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    monkeypatch.setattr(launcher, "__file__", str(copied_launcher))
    monkeypatch.setattr(
        launcher,
        "LOCK_PATH",
        Path(config["lock"]["path"]),
    )
    monkeypatch.setattr(launcher, "main", launcher.main)
    original_output = "/home/ubuntu/model-mesh-20260926/olmo-granite-source-capacity-v1/attempt-v1"
    config["output_root"] = original_output
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    launcher.main(["--config", str(config_path), "--config-sha256", digest, "--monitor"])
    assert observed["args"][0] == [
        launcher.PYTHON, str(driver), "--config", str(config_path),
        "--config-sha256", digest, "--output", original_output + "/run-v1",
    ]
    assert observed["args"][1] == Path(original_output)
    assert observed["args"][2]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_dispatch_returns_monitor_pid_and_publishes_exact_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observed: dict[str, Any] = {}

    class Monitor:
        pid = 456

    def fake_popen(arguments: list[str], **kwargs: Any) -> Monitor:
        observed.update(arguments=arguments, kwargs=kwargs)
        return Monitor()

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    copied = tmp_path / "launch_probe.py"
    copied.write_text("launcher")
    config = tmp_path / "protocol-h100-v1.json"
    config.write_text("{}")
    result = launcher._dispatch(copied, config, "b" * 64, tmp_path / "attempt-v1")
    assert result["monitor_pid"] == 456
    assert observed["arguments"] == [
        launcher.PYTHON,
        str(copied),
        "--config",
        str(config),
        "--config-sha256",
        "b" * 64,
        "--monitor",
    ]
    dispatch = json.loads((tmp_path / "attempt-v1/dispatch.json").read_text())
    monitor = json.loads((tmp_path / "attempt-v1/monitor-launch.json").read_text())
    assert dispatch["output"].endswith("/attempt-v1/run-v1")
    assert monitor["arguments"] == observed["arguments"]


def test_dispatch_receipt_failure_reaps_monitor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Monitor:
        pid = 789

    stopped: list[int] = []
    writes = 0

    def fake_popen(_arguments: list[str], **_kwargs: Any) -> Monitor:
        return Monitor()

    def flaky_write(path: Path, value: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("monitor receipt failed")
        launcher.write_json(path, value)  # type: ignore[arg-type]

    def fake_stop(child: Monitor) -> None:
        stopped.append(child.pid)

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher, "write_json", flaky_write)
    monkeypatch.setattr(launcher, "_stop_monitor", fake_stop)
    with pytest.raises(OSError, match="monitor receipt failed"):
        launcher._dispatch(
            tmp_path / "launch_probe.py",
            tmp_path / "protocol-h100-v1.json",
            "c" * 64,
            tmp_path / "attempt-v1",
        )
    assert stopped == [789]


def test_monitor_stop_allows_owned_ignore_term_child_cleanup(tmp_path: Path) -> None:
    child_pid = tmp_path / "child.pid"
    program = (
        "import os,signal,subprocess,sys,time\n"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'])\n"
        f"open({str(child_pid)!r},'w').write(str(child.pid))\n"
        "def stop(*_):\n"
        " os.kill(child.pid,signal.SIGKILL); child.wait(); raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        "time.sleep(60)\n"
    )
    monitor = subprocess.Popen(
        [sys.executable, "-c", program], start_new_session=True
    )
    deadline = time.monotonic() + 2
    while not child_pid.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert child_pid.exists()
    owned_pid = int(child_pid.read_text())
    launcher._stop_monitor(monitor)
    assert monitor.poll() == 0
    assert _absent(owned_pid)
