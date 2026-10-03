from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("launch_parity_v1", HERE / "launch_parity_v1.py")
assert SPEC is not None and SPEC.loader is not None
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def _sleep() -> list[str]:
    return [sys.executable, "-c", "import time; time.sleep(60)"]


def _absent(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_launch_receipt_failure_reaps_owned_child_and_preserves_primary(tmp_path: Path) -> None:
    def fail_launch(path: Path, value: object) -> None:
        del value
        assert path.name == "launch.json"
        raise OSError("injected launch receipt failure")

    with pytest.raises(OSError, match="injected launch receipt failure"):
        launcher.execute(
            _sleep(),
            tmp_path / "run",
            os.environ,
            timeout_seconds=5,
            poll_seconds=0.02,
            receipt_writer=fail_launch,
        )
    error = json.loads((tmp_path / "run/error.json").read_text())
    exit_record = json.loads((tmp_path / "run/exit.json").read_text())
    assert error["error_type"] == "OSError"
    assert error["child_reaped"] is True
    assert exit_record["pid"] == error["pid"]
    assert _absent(error["pid"])


def test_interrupt_request_reaps_only_owned_group(tmp_path: Path) -> None:
    untouched = os.getpid()

    def interrupt() -> None:
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(InterruptedError, match="SIGTERM"):
        launcher.execute(
            _sleep(),
            tmp_path / "run",
            os.environ,
            timeout_seconds=5,
            poll_seconds=0.02,
        )
    thread.join(timeout=2)
    error = json.loads((tmp_path / "run/error.json").read_text())
    assert error["signals_received"] == ["SIGTERM"]
    assert error["signals_sent"] == ["SIGTERM"]
    assert error["child_reaped"] is True
    assert _absent(error["pid"])
    assert os.getpid() == untouched


def test_success_writes_durable_launch_and_exit(tmp_path: Path) -> None:
    result = launcher.execute(
        [sys.executable, "-c", "pass"],
        tmp_path / "run",
        os.environ,
        timeout_seconds=5,
        poll_seconds=0.02,
    )
    launch = json.loads((tmp_path / "run/launch.json").read_text())
    exit_record = json.loads((tmp_path / "run/exit.json").read_text())
    assert result["returncode"] == 0
    assert exit_record["pid"] == launch["pid"]
    assert exit_record["child_reaped"] is True
    assert not (tmp_path / "run/error.json").exists()


def test_nonzero_child_preserves_exit_and_error(tmp_path: Path) -> None:
    with pytest.raises(ChildProcessError, match="exited 7"):
        launcher.execute(
            [sys.executable, "-c", "raise SystemExit(7)"],
            tmp_path / "run",
            os.environ,
            timeout_seconds=5,
            poll_seconds=0.02,
        )
    error = json.loads((tmp_path / "run/error.json").read_text())
    exit_record = json.loads((tmp_path / "run/exit.json").read_text())
    assert exit_record["returncode"] == 7
    assert error["error_type"] == "ChildProcessError"
    assert error["child_reaped"] is True


def test_main_binds_exact_parent_failure_and_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, Any] = {}

    def fake_execute(arguments: list[str], output: Path, environment: dict[str, str]) -> dict[str, Any]:
        observed.update(arguments=arguments, output=output, environment=environment)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    launcher.main()
    arguments = observed["arguments"]
    assert arguments == [
        launcher.PYTHON,
        str(HERE / "parity_diagnostic.py"),
        "--code-root",
        str(HERE.parent / "code-v1"),
        "--parent-protocol",
        str(HERE.parent / "code-v1/protocol-gh200-v1.json"),
        "--parent-protocol-sha256",
        launcher.PROTOCOL_SHA,
        "--parent-failure",
        str(HERE.parent / "attempt-v1/gh200/run-v1/FAILED.json"),
        "--parent-failure-sha256",
        launcher.FAILURE_SHA,
        "--installed-normalization",
        str(HERE.parent / "installed-normalization-v1.json"),
        "--installed-normalization-sha256",
        "8d21181f1b22d84e20c853c53cd9feb252293eab51be16197a1ed81ecbf5c6a3",
        "--output",
        str(HERE / "attempt-v1/run-v1"),
    ]
    assert observed["output"] == HERE / "attempt-v1"
    assert observed["environment"]["CUDA_VISIBLE_DEVICES"] == (
        "GPU-6921986c-762e-7cca-b03f-abc354e13109"
    )
    assert observed["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
