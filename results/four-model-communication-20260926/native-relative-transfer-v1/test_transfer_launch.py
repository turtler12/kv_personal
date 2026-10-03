from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("transfer_launch", HERE / "transfer_launch.py")
assert SPEC is not None and SPEC.loader is not None
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}


def protocol(tmp_path: Path) -> tuple[Path, str, Path]:
    driver = tmp_path / "driver.py"
    driver.write_text("raise SystemExit(0)\n")
    output = tmp_path / "output"
    output.mkdir()
    value = {
        "code": {"driver": binding(driver), "launch": binding(HERE / "transfer_launch.py")},
        "output_root": str(output),
        "timeout_seconds": 3600,
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(value, sort_keys=True))
    return path, sha(path), output


class FakeProcess:
    next_pid = 4700

    def __init__(self, command: list[str], *, returncode: int | None = 0) -> None:
        self.command = command
        self.pid = FakeProcess.next_pid
        FakeProcess.next_pid += 1
        self.returncode = returncode
        self.wait_timeouts: list[int] = []

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: int) -> int:
        self.wait_timeouts.append(timeout)
        assert self.returncode is not None
        return self.returncode


def test_dispatch_writes_exclusive_evidence_and_detaches_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path, digest, output = protocol(tmp_path)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def popen(command: list[str], **kwargs: Any) -> FakeProcess:
        calls.append((command, kwargs))
        return FakeProcess(command)

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    launch.main(["--protocol", str(path), "--protocol-sha256", digest])

    dispatch = json.loads((output / "run-v1.dispatch.json").read_text())
    assert dispatch["command"] == [
        launch.RUNTIME_PYTHON,
        "-u",
        json.loads(path.read_text())["code"]["driver"]["path"],
        "--protocol",
        str(path),
        "--protocol-sha256",
        digest,
    ]
    assert dispatch["quality_certified"] is False
    assert calls[0][0][-1] == "--monitor"
    assert calls[0][1]["start_new_session"] is True
    assert json.loads(capsys.readouterr().out)["output"] == str(output / "run-v1")
    with pytest.raises(FileExistsError):
        launch.main(["--protocol", str(path), "--protocol-sha256", digest])


def test_monitor_runs_driver_in_own_session_and_writes_launch_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, output = protocol(tmp_path)
    processes: list[FakeProcess] = []

    def popen(command: list[str], **kwargs: Any) -> FakeProcess:
        assert kwargs["start_new_session"] is True
        process = FakeProcess(command, returncode=0)
        processes.append(process)
        return process

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    launch.main(
        ["--protocol", str(path), "--protocol-sha256", digest, "--monitor"]
    )

    launched = json.loads((output / "run-v1.launch.json").read_text())
    exited = json.loads((output / "run-v1.exit.json").read_text())
    assert launched["pid"] == processes[0].pid
    assert launched["command"] == processes[0].command
    assert processes[0].wait_timeouts == [3600]
    assert exited["returncode"] == 0
    assert exited["driver_running"] is False
    assert exited["error"] is None
    assert exited["quality_certified"] is False


def test_timeout_terminates_only_spawned_driver_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest, output = protocol(tmp_path)

    class TimeoutProcess(FakeProcess):
        def __init__(self, command: list[str]) -> None:
            super().__init__(command, returncode=None)

        def wait(self, timeout: int) -> int:
            self.wait_timeouts.append(timeout)
            if timeout == 3600:
                raise subprocess.TimeoutExpired(self.command, timeout)
            self.returncode = -signal.SIGTERM
            return self.returncode

    process = TimeoutProcess([])
    monkeypatch.setattr(launch.subprocess, "Popen", lambda command, **_kwargs: process)
    signals: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(launch.os, "killpg", lambda pid, sig: signals.append((pid, sig)))

    with pytest.raises(subprocess.TimeoutExpired):
        launch.main(
            ["--protocol", str(path), "--protocol-sha256", digest, "--monitor"]
        )
    assert signals == [(process.pid, signal.SIGTERM)]
    assert process.wait_timeouts == [3600, 20]
    exited = json.loads((output / "run-v1.exit.json").read_text())
    assert exited["error"]["type"] == "TimeoutExpired"
    assert exited["returncode"] == -signal.SIGTERM
    assert exited["driver_running"] is False


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_monitor_signal_terminates_only_owned_driver_group_and_writes_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals
) -> None:
    path, digest, output = protocol(tmp_path)

    class InterruptedProcess(FakeProcess):
        def __init__(self, command: list[str]) -> None:
            super().__init__(command, returncode=None)

        def wait(self, timeout: int) -> int:
            self.wait_timeouts.append(timeout)
            if timeout == 3600:
                launch._interrupt_monitor(signum, None)
            self.returncode = -signal.SIGTERM
            return self.returncode

    process = InterruptedProcess([])
    monkeypatch.setattr(launch.subprocess, "Popen", lambda command, **_kwargs: process)
    signals: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(launch.os, "killpg", lambda pid, sig: signals.append((pid, sig)))

    with pytest.raises(launch.MonitorInterrupted, match=signum.name):
        launch.main(
            ["--protocol", str(path), "--protocol-sha256", digest, "--monitor"]
        )
    assert signals == [(process.pid, signal.SIGTERM)]
    assert process.wait_timeouts == [3600, 20]
    exited = json.loads((output / "run-v1.exit.json").read_text())
    assert exited["error"]["type"] == "MonitorInterrupted"
    assert signum.name in exited["error"]["message"]
    assert exited["returncode"] == -signal.SIGTERM
    assert exited["driver_running"] is False


@pytest.mark.parametrize("mutation", ["hash", "launch", "driver", "timeout", "output"])
def test_protocol_and_code_bindings_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    path, digest, output = protocol(tmp_path)
    value = json.loads(path.read_text())
    supplied_digest = digest
    if mutation == "hash":
        supplied_digest = "0" * 64
    elif mutation == "launch":
        value["code"]["launch"]["sha256"] = "0" * 64
    elif mutation == "driver":
        value["code"]["driver"]["bytes"] += 1
    elif mutation == "timeout":
        value["timeout_seconds"] = 3599
    else:
        value["output_root"] = str(output / "missing")
    if mutation != "hash":
        path.write_text(json.dumps(value, sort_keys=True))
        supplied_digest = sha(path)
    monkeypatch.setattr(
        launch.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("invalid protocol reached dispatch"),
    )
    with pytest.raises(launch.TransferLaunchError):
        launch.main(
            ["--protocol", str(path), "--protocol-sha256", supplied_digest]
        )
