from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("capacity_wait", HERE / "capacity_wait.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(module: ModuleType, **changes: object) -> dict[str, object]:
    value: dict[str, object] = {
        "unix": 10.0,
        "requested_uuid": module.TARGET_UUID,
        "gpus": [{"uuid": module.TARGET_UUID, "free_mib": 60_000}],
        "compute_apps": [
            {"gpu_uuid": module.TARGET_UUID, "pid": module.PROTECTED_PID, "used_mib": 1}
        ],
        "protected_pid": module.PROTECTED_PID,
        "protected_pid_present": True,
        "lock": {
            "path": module.LOCK_PATH,
            "device": module.LOCK_DEVICE,
            "inode": module.LOCK_INODE,
            "expected_device": module.LOCK_DEVICE,
            "expected_inode": module.LOCK_INODE,
            "exclusive_available": True,
        },
        "markers": {"attempt_exists": False, "dispatch_exists": False, "run_exists": False},
    }
    value.update(changes)
    return value


def test_capacity_admission_is_exact() -> None:
    module = load()
    assert module.assess(snapshot(module)) == {
        "ready": True,
        "terminal": False,
        "reason": "capacity_ready",
    }


@pytest.mark.parametrize(
    ("changes", "reason", "terminal"),
    [
        ({"compute_apps": [
            {"gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e", "pid": 68068, "used_mib": 1},
            {"gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e", "pid": 99, "used_mib": 2},
        ]}, "foreign_compute_owner", False),
        ({"gpus": [{"uuid": "wrong", "free_mib": 60_000}]}, "wrong_gpu_uuid", True),
        ({"gpus": [{"uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e", "free_mib": 51_199}]}, "insufficient_free_memory", False),
        ({"protected_pid_present": False, "compute_apps": []}, "protected_service_missing", False),
        ({"markers": {"attempt_exists": True, "dispatch_exists": True, "run_exists": False}}, "existing_attempt_marker", True),
    ],
)
def test_capacity_refusals(
    changes: dict[str, object], reason: str, terminal: bool
) -> None:
    module = load()
    assert module.assess(snapshot(module, **changes)) == {
        "ready": False,
        "terminal": terminal,
        "reason": reason,
    }


def test_ready_snapshot_dispatches_exactly_once_and_persists_receipts(
    tmp_path: Path,
) -> None:
    module = load()
    launched: list[str] = []
    terminal = module.wait_and_run(
        tmp_path / "receipts",
        query=lambda _operator: snapshot(module),
        launch=lambda _operator: launched.append("h100"),
        clock=lambda: 10.0,
    )
    assert launched == ["h100"]
    assert terminal["status"] == "operator_dispatched"
    polls = [json.loads(line) for line in (tmp_path / "receipts/polls.jsonl").read_text().splitlines()]
    assert len(polls) == 1 and polls[0]["decision"]["ready"] is True
    assert json.loads((tmp_path / "receipts/terminal.json").read_text()) == terminal


def test_existing_attempt_never_calls_operator(tmp_path: Path) -> None:
    module = load()
    launched: list[str] = []
    with pytest.raises(module.CapacityWaitError, match="existing_attempt_marker"):
        module.wait_and_run(
            tmp_path / "receipts",
            query=lambda _operator: snapshot(
                module,
                markers={"attempt_exists": True, "dispatch_exists": False, "run_exists": False},
            ),
            launch=lambda _operator: launched.append("h100"),
            clock=lambda: 10.0,
        )
    assert launched == []


def test_three_query_errors_stop_without_launch(tmp_path: Path) -> None:
    module = load()
    launched: list[str] = []

    def broken(_operator: object) -> dict[str, object]:
        raise OSError("bounded synthetic query failure")

    with pytest.raises(module.CapacityWaitError, match="three consecutive"):
        module.wait_and_run(
            tmp_path / "receipts",
            query=broken,
            launch=lambda _operator: launched.append("h100"),
            sleep=lambda _seconds: None,
            clock=lambda: 10.0,
        )
    assert launched == []
    terminal = json.loads((tmp_path / "receipts/terminal.json").read_text())
    assert terminal["status"] == "query_errors"


def test_ready_after_query_error_is_not_launched(tmp_path: Path) -> None:
    module = load()
    launched: list[str] = []
    calls = 0

    def intermittent(_operator: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("synthetic transient SSH failure")
        return snapshot(module)

    with pytest.raises(module.CapacityWaitError, match="prior query error"):
        module.wait_and_run(
            tmp_path / "receipts",
            query=intermittent,
            launch=lambda _operator: launched.append("h100"),
            sleep=lambda _seconds: None,
            clock=lambda: 10.0,
        )
    assert launched == []
