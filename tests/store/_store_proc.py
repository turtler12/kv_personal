"""Run a snippet of Python in a child process that imports the new ``kvt`` (for kill / SIGTERM / atexit tests)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def spawn(code: str) -> subprocess.Popen[str]:
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], cwd=str(REPO), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def wait_for(proc: subprocess.Popen[str], marker: str, timeout: float = 60.0) -> None:
    """Block until the child prints ``marker`` on a line of its stdout."""
    assert proc.stdout is not None
    import select
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        r, _, _ = select.select([proc.stdout], [], [], max(0.0, end - time.monotonic()))
        if not r:
            break
        line = proc.stdout.readline()
        if not line:
            break
        if line.strip() == marker:
            return
    proc.kill()
    _, err = proc.communicate()
    raise AssertionError(f"child never printed {marker!r}; stderr:\n{err}")
