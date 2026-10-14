from __future__ import annotations

import importlib.util
import fcntl
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "research" / "paper_replication" / "run_after.py"
SPEC = importlib.util.spec_from_file_location("paper_run_after", MODULE_PATH)
assert SPEC and SPEC.loader
run_after = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_after
SPEC.loader.exec_module(run_after)


class FakeClock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _spec(tmp_path: Path, command: list[str]) -> dict:
    return {
        "schema": "paper-replication-run-after-spec.v1",
        "timeout_seconds": 3,
        "poll_seconds": 1,
        "prerequisites": [
            {
                "path": str(tmp_path / "pipeline.json"),
                "expected": {"complete": True},
                "failure_conditions": [
                    {"json_path": "phases.*.exit_code", "op": "not_equals", "value": 0}
                ],
            },
            {
                "path": str(tmp_path / "gpu-exit.json"),
                "expected": {"exit_code": 0},
                "failure_conditions": [
                    {"json_path": "exit_code", "op": "not_equals", "value": 0}
                ],
            },
            {
                "path": str(tmp_path / "setup-fa2-status.json"),
                "expected": {"phase": "complete"},
                "failure_conditions": [
                    {"json_path": "phase", "op": "equals", "value": "failed"}
                ],
            },
            {
                "path": str(tmp_path / "setup-fa2-manifest.json"),
                "expected": {
                    "verification.flash_attn_version": "2.8.3",
                    "verification.after_cuda_initialized": False,
                },
            },
        ],
        "required_files": [str(tmp_path / "runtime-fa2" / "bin" / "python")],
        "command": command,
    }


def _ready(tmp_path: Path) -> None:
    _write(tmp_path / "pipeline.json", {
        "complete": True, "phases": [{"name": "fit", "exit_code": 0}]})
    _write(tmp_path / "gpu-exit.json", {"exit_code": 0})
    _write(tmp_path / "setup-fa2-status.json", {"phase": "complete"})
    _write(tmp_path / "setup-fa2-manifest.json", {
        "verification": {"flash_attn_version": "2.8.3",
                         "after_cuda_initialized": False}})
    required = tmp_path / "runtime-fa2" / "bin" / "python"
    required.parent.mkdir(parents=True)
    required.write_text("fixture")


def test_waiting_state_does_not_launch_before_every_dependency(tmp_path: Path) -> None:
    marker = tmp_path / "launched"
    spec = _spec(tmp_path, [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"])
    inspection = run_after.inspect_prerequisites(spec)
    assert inspection["ready"] is False
    assert inspection["failed"] is False
    assert not marker.exists()
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    _write(spec_path, spec)
    clock = FakeClock()
    sleeps = []

    def become_ready(seconds: float) -> None:
        assert not marker.exists()
        sleeps.append(seconds)
        _ready(tmp_path)
        clock.sleep(seconds)

    assert run_after.run(spec_path, state_path, clock=clock, sleep=become_ready) == 0
    assert sleeps == [1]
    assert marker.read_text() == "x"


def test_known_failed_prerequisite_fails_fast_without_launch(tmp_path: Path) -> None:
    marker = tmp_path / "launched"
    spec = _spec(tmp_path, [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"])
    _write(tmp_path / "pipeline.json", {
        "phases": [{"name": "fit", "exit_code": 7}]})
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    _write(spec_path, spec)
    clock = FakeClock()
    assert run_after.run(spec_path, state_path, clock=clock, sleep=clock.sleep) == 3
    state = json.loads(state_path.read_text())
    assert state["phase"] == "failed"
    assert state["reason"] == "known-prerequisite-failure"
    assert not marker.exists()


def test_timeout_is_bounded_and_never_launches(tmp_path: Path) -> None:
    marker = tmp_path / "launched"
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    _write(spec_path, _spec(
        tmp_path, [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"]))
    clock = FakeClock()
    assert run_after.run(spec_path, state_path, clock=clock, sleep=clock.sleep) == 124
    state = json.loads(state_path.read_text())
    assert state["phase"] == "timeout"
    assert state["polls"] == 4
    assert not marker.exists()


def test_dependency_observed_ready_after_deadline_is_not_dispatched(tmp_path: Path) -> None:
    marker = tmp_path / "launched"
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    _write(spec_path, _spec(
        tmp_path, [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"]))
    clock = FakeClock()

    def become_ready_too_late(_seconds: float) -> None:
        clock.value += 4
        _ready(tmp_path)

    assert run_after.run(
        spec_path, state_path, clock=clock, sleep=become_ready_too_late) == 124
    assert json.loads(state_path.read_text())["phase"] == "timeout"
    assert not marker.exists()


def test_ready_command_executes_once_and_completed_state_is_idempotent(tmp_path: Path) -> None:
    marker = tmp_path / "launches.txt"
    command = [sys.executable, "-c", f"open({str(marker)!r}, 'a').write('launch\\n')"]
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    _write(spec_path, _spec(tmp_path, command))
    _ready(tmp_path)
    assert run_after.run(spec_path, state_path) == 0
    assert marker.read_text().splitlines() == ["launch"]
    state = json.loads(state_path.read_text())
    assert state["phase"] == "complete"
    assert state["command"] == command

    assert run_after.run(spec_path, state_path) == 0
    assert marker.read_text().splitlines() == ["launch"]


def test_running_state_refuses_ambiguous_second_execution(tmp_path: Path) -> None:
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    spec = _spec(tmp_path, [sys.executable, "-c", "pass"])
    payload = json.dumps(spec).encode()
    spec_path.write_bytes(payload)
    _write(state_path, {"spec_sha256": __import__("hashlib").sha256(payload).hexdigest(),
                        "phase": "running", "pid": 123})
    with pytest.raises(RuntimeError, match="refusing a second execution"):
        run_after.run(spec_path, state_path)


def test_held_sibling_lock_refuses_before_state_or_command_dispatch(tmp_path: Path) -> None:
    marker = tmp_path / "launched"
    spec_path, state_path = tmp_path / "spec.json", tmp_path / "state.json"
    _write(spec_path, _spec(
        tmp_path, [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"]))
    _ready(tmp_path)
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="refusing concurrent launch"):
            run_after.run(spec_path, state_path)
    assert not state_path.exists()
    assert not marker.exists()
