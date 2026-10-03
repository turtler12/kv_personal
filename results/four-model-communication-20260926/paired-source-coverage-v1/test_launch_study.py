from __future__ import annotations

import importlib.util
from pathlib import Path
import signal
from typing import Any


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("coverage_launch_test", HERE / "launch_study.py")
assert SPEC is not None and SPEC.loader is not None
LAUNCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCH)


class Process:
    def __init__(self, *, running: bool = True) -> None:
        self.pid = 4312
        self.returncode = None if running else 0
        self.waits = 0

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: int) -> int:
        assert timeout == 20
        self.waits += 1
        self.returncode = -signal.SIGTERM
        return self.returncode


def test_timeout_cleanup_signals_only_owned_process_group(monkeypatch: Any) -> None:
    process = Process()
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(LAUNCH.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    LAUNCH.terminate(process)
    assert signals == [(process.pid, signal.SIGTERM)]
    assert process.waits == 1


def test_completed_process_is_not_signaled(monkeypatch: Any) -> None:
    process = Process(running=False)
    monkeypatch.setattr(
        LAUNCH.os, "killpg", lambda *_args: (_ for _ in ()).throw(AssertionError()),
    )
    LAUNCH.terminate(process)
