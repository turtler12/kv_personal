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
    lock = tmp_path / "persistent.lock"
    lock.touch()
    lock_stat = lock.stat()
    value = {
        "code": {"driver": binding(driver), "launch": binding(HERE / "transfer_launch.py")},
        "output_root": str(output),
        "timeout_seconds": 3600,
        "lock": {
            "path": str(lock),
            "device": lock_stat.st_dev,
            "inode": lock_stat.st_ino,
        },
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(value, sort_keys=True))
    return path, sha(path), output


def completed_run(output: Path, protocol_sha256: str) -> Path:
    run = output / "run-v1"
    (run / "source").mkdir(parents=True)
    (run / "initialization_scratch").mkdir()
    (run / "recipient").mkdir()
    result = {
        "schema": "natural-distillation-pilot-result/v1",
        "protocol_sha256": protocol_sha256,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    (run / "result.json").write_text(json.dumps(result, sort_keys=True))
    completion = {
        "protocol_sha256": protocol_sha256,
        "result_sha256": sha(run / "result.json"),
        "quality_certified": False,
    }
    (run / "WORK-COMPLETE.json").write_text(json.dumps(completion, sort_keys=True))
    cleanup = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    for stage in ("source", "initialization_scratch", "recipient"):
        (run / stage / "cleanup.json").write_text(json.dumps(cleanup, sort_keys=True))
    return run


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
    run = completed_run(output, digest)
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
    done = json.loads((run / "DONE.json").read_text())
    assert done == {
        "driver_pid": processes[0].pid,
        "exit_code": 0,
        "lock_released": True,
        "protocol_sha256": digest,
        "quality_certified": False,
        "result_sha256": sha(run / "result.json"),
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("completion_hash", "work completion"),
        ("source_cleanup", "source cleanup"),
        ("scratch_cleanup", "initialization_scratch cleanup"),
        ("missing_recipient", "recipient cleanup"),
        ("lock_inode", "persistent lock was replaced"),
    ],
)
def test_monitor_refuses_done_when_success_barrier_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    message: str,
) -> None:
    path, digest, output = protocol(tmp_path)
    run = completed_run(output, digest)
    if mutation == "completion_hash":
        receipt = json.loads((run / "WORK-COMPLETE.json").read_text())
        receipt["result_sha256"] = "0" * 64
        (run / "WORK-COMPLETE.json").write_text(json.dumps(receipt))
    elif mutation == "source_cleanup":
        (run / "source/cleanup.json").write_text(
            json.dumps({"allocated_bytes": 1, "reserved_bytes": 0, "strict_zero": False})
        )
    elif mutation == "scratch_cleanup":
        (run / "initialization_scratch/cleanup.json").write_text(
            json.dumps({"allocated_bytes": 1, "reserved_bytes": 0, "strict_zero": False})
        )
    elif mutation == "missing_recipient":
        (run / "recipient/cleanup.json").unlink()
    else:
        value = json.loads(path.read_text())
        value["lock"]["inode"] += 1
        path.write_text(json.dumps(value, sort_keys=True))
        digest = sha(path)
        result = json.loads((run / "result.json").read_text())
        result["protocol_sha256"] = digest
        (run / "result.json").write_text(json.dumps(result, sort_keys=True))
        receipt = json.loads((run / "WORK-COMPLETE.json").read_text())
        receipt["protocol_sha256"] = digest
        receipt["result_sha256"] = sha(run / "result.json")
        (run / "WORK-COMPLETE.json").write_text(json.dumps(receipt, sort_keys=True))

    monkeypatch.setattr(
        launch.subprocess,
        "Popen",
        lambda command, **_kwargs: FakeProcess(command, returncode=0),
    )
    with pytest.raises(launch.TransferLaunchError, match=message):
        launch.main(["--protocol", str(path), "--protocol-sha256", digest, "--monitor"])
    assert not (run / "DONE.json").exists()
    exit_record = json.loads((output / "run-v1.exit.json").read_text())
    assert exit_record["returncode"] == 0
    assert exit_record["error"]["type"] == "TransferLaunchError"


def test_finish_success_requires_released_actual_lock(
    tmp_path: Path,
) -> None:
    path, digest, output = protocol(tmp_path)
    run = completed_run(output, digest)
    value = json.loads(path.read_text())
    held = Path(value["lock"]["path"]).open("r+")
    try:
        launch.fcntl.flock(held.fileno(), launch.fcntl.LOCK_EX | launch.fcntl.LOCK_NB)
        with pytest.raises(launch.TransferLaunchError, match="remains held"):
            launch.finish_success(value, run, digest, 9182)
        assert not (run / "DONE.json").exists()
    finally:
        launch.fcntl.flock(held.fileno(), launch.fcntl.LOCK_UN)
        held.close()
    assert Path(value["lock"]["path"]).exists()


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
