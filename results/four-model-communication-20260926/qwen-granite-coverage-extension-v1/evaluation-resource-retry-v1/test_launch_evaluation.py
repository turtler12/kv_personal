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
SPEC = importlib.util.spec_from_file_location("route_capture_launch", HERE / "launch_evaluation.py")
assert SPEC and SPEC.loader
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def _lock(tmp_path: Path) -> tuple[Path, int, int]:
    path = tmp_path / "lock"
    path.write_text("")
    value = path.stat()
    return path, value.st_dev, value.st_ino


def _environment() -> dict[str, str]:
    return {"PATH": os.defpath, "PROBE_CONFIG_SHA256": "a" * 64}


def _absent(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_execute_keeps_lock_until_child_reaped_on_receipt_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lock, device, inode = _lock(tmp_path)
    original_stop = launcher._stop
    held: list[bool] = []

    def checked_stop(child: Any, sent: list[str]) -> None:
        import fcntl

        with lock.open("r") as contender:
            try:
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
        original_stop(child, sent)

    def fail(_path: Path, _value: object) -> None:
        raise OSError("receipt failed")

    monkeypatch.setattr(launcher, "_stop", checked_stop)
    with pytest.raises(OSError, match="receipt failed"):
        launcher.execute(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path / "attempt-v1",
            _environment(),
            lock,
            device,
            inode,
            timeout_seconds=5,
            receipt_writer=fail,
        )
    assert held == [True]
    error = json.loads((tmp_path / "attempt-v1/error.json").read_text())
    assert error["child_reaped"] is True
    assert _absent(error["pid"])


def test_interrupt_reaps_owned_process_group(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)

    def interrupt() -> None:
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(InterruptedError, match="SIGTERM"):
        launcher.execute(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path / "attempt-v1",
            _environment(),
            lock,
            device,
            inode,
            timeout_seconds=5,
            poll_seconds=0.01,
        )
    thread.join(timeout=2)
    error = json.loads((tmp_path / "attempt-v1/error.json").read_text())
    assert error["signals_received"] == ["SIGTERM"]
    assert error["child_reaped"] is True


def test_execute_gives_driver_an_absent_run_directory(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)
    parent = tmp_path / "attempt-v1"
    child = parent / "run-v1"
    program = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "assert not p.exists(); p.mkdir(); (p/'ok').write_text('ok')"
    )
    result = launcher.execute(
        [sys.executable, "-c", program, str(child)],
        parent,
        _environment(),
        lock,
        device,
        inode,
        timeout_seconds=5,
    )
    assert result["returncode"] == 0
    assert (child / "ok").read_text() == "ok"
    assert (parent / "launch.json").is_file()
    assert not (child / "launch.json").exists()


def test_execute_refuses_existing_producer_output(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)
    parent = tmp_path / "attempt-v1"
    (parent / "run-v1").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="existing producer output"):
        launcher.execute(
            [sys.executable, "-c", "raise AssertionError('must not run')"],
            parent,
            _environment(),
            lock,
            device,
            inode,
            timeout_seconds=5,
        )


def _bound(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_main_constructs_exact_eval_phase_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "eval_phase.py"
    driver.write_text("driver")
    collector = code / "collect_evaluation.py"
    collector.write_text("collector")
    copied_launcher = code / "launch_evaluation.py"
    copied_launcher.write_bytes((HERE / "launch_evaluation.py").read_bytes())
    config = {
        "schema": "qwen-granite-coverage-extension-evaluation-config/v1",
        "timeout_seconds": 1800,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": launcher.REMOTE_ROOT + "/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {"driver": _bound(driver), "launcher": _bound(copied_launcher), "collector": _bound(collector)},
    }
    config_path = code / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, Any] = {}

    def fake_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.update(args=(args[0], args[1]), kwargs=kwargs)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    monkeypatch.setattr(launcher, "__file__", str(copied_launcher))
    launcher.main(
        ["--config", str(config_path), "--config-sha256", digest, "--monitor"]
    )
    assert observed["args"][0] == [
        launcher.PYTHON,
        str(driver),
        "--config",
        str(config_path),
        "--config-sha256",
        digest,
        "--output",
        launcher.REMOTE_ROOT + "/attempt-v1/run-v1",
    ]
    assert observed["args"][1] == Path(launcher.REMOTE_ROOT + "/attempt-v1")
    assert observed["kwargs"]["timeout_seconds"] == 1800.0


def test_wrong_timeout_or_output_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "eval_phase.py"
    driver.write_text("driver")
    collector = code / "collect_evaluation.py"
    collector.write_text("collector")
    copied_launcher = code / "launch_evaluation.py"
    copied_launcher.write_bytes((HERE / "launch_evaluation.py").read_bytes())
    base = {
        "schema": "qwen-granite-coverage-extension-evaluation-config/v1",
        "timeout_seconds": 1800,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": launcher.REMOTE_ROOT + "/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {"driver": _bound(driver), "launcher": _bound(copied_launcher), "collector": _bound(collector)},
    }
    monkeypatch.setattr(launcher, "__file__", str(copied_launcher))
    for mutation in ({"timeout_seconds": 1799}, {"output_root": "/tmp/wrong"}):
        config = {**base, **mutation}
        path = code / ("protocol-" + next(iter(mutation)) + ".json")
        path.write_text(json.dumps(config))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(RuntimeError, match="launcher config contract"):
            launcher.main(["--config", str(path), "--config-sha256", digest])


def test_dispatch_failure_allows_monitor_owned_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    child_pid = tmp_path / "child.pid"
    program = (
        "import os,signal,subprocess,sys,time\n"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'])\n"
        "def stop(*_):\n"
        " os.kill(child.pid,signal.SIGKILL); child.wait(); raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        f"open({str(child_pid)!r},'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    monitor = subprocess.Popen([sys.executable, "-c", program], start_new_session=True)
    deadline = time.monotonic() + 2
    while not child_pid.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert child_pid.exists()
    launcher._stop_monitor(monitor)
    assert monitor.poll() == 0
    assert _absent(int(child_pid.read_text()))


@pytest.mark.parametrize('before_handlers', [True, False])
def test_real_execute_cancellation_before_handlers_or_after_child(
    tmp_path: Path, before_handlers: bool
) -> None:
    """Exercise production ordering, not a synthetic spawn-before-handler monitor."""
    lock, device, inode = _lock(tmp_path)
    marker = tmp_path / 'ready'
    spawned = tmp_path / 'spawned'
    child_pid = tmp_path / 'child.pid'
    output = tmp_path / 'attempt-v1'
    child = (
        "import os,time; "
        f"open({str(child_pid)!r},'w').write(str(os.getpid())); "
        f"open({str(marker)!r},'w').write('child-running'); "
        "time.sleep(60)"
    )
    script = (
        "import importlib.util,pathlib,signal,sys,time\n"
        f"spec=importlib.util.spec_from_file_location('actual_launcher',{str(HERE / 'launch_evaluation.py')!r})\n"
        "m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)\n"
        "original_spawn=m.subprocess.Popen\n"
        "def tracked_spawn(*a,**kw):\n"
        f" pathlib.Path({str(spawned)!r}).write_text('spawned');return original_spawn(*a,**kw)\n"
        "m.subprocess.Popen=tracked_spawn\n"
    )
    if before_handlers:
        script += (
            "original_signal=signal.signal\n"
            "def delayed_signal(*a,**kw):\n"
            f" pathlib.Path({str(marker)!r}).write_text('before-first-handler');time.sleep(60)\n"
            " return original_signal(*a,**kw)\n"
            "signal.signal=delayed_signal\n"
        )
    script += (
        "try:\n"
        f" m.execute([sys.executable,'-c',{child!r}],pathlib.Path({str(output)!r}),"
        f"{_environment()!r},pathlib.Path({str(lock)!r}),{device},{inode},"
        "timeout_seconds=30,poll_seconds=0.01)\n"
        "except InterruptedError: pass\n"
    )
    monitor = subprocess.Popen([sys.executable, '-c', script], start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        launcher._stop_monitor(monitor)
        assert monitor.poll() is not None
        if before_handlers:
            assert not spawned.exists()
            assert not child_pid.exists()
        else:
            assert spawned.exists()
            assert _absent(int(child_pid.read_text()))
            receipt = json.loads((output / 'error.json').read_text())
            assert receipt['child_reaped'] is True
            assert receipt['signals_received'] == ['SIGTERM']
    finally:
        if monitor.poll() is None:
            launcher._stop_monitor(monitor)
