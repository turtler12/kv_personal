from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("launch_parity_v2", HERE / "launch_parity_v2.py")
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
