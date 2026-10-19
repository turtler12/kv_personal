"""``kvt run|status|stop``: one process ticking every 5 s; step subprocesses ``python -m kvt step <key>``; retries
with backoff; OOM halves only ``"auto"`` knobs; push after each step and every ``push_every_s``. Owner: agent J. STUB."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

_OWNER = "agent J: kvt/pipeline/runner.py"


def run(pipeline: Path, *, plan_only: bool, takeover: bool) -> int:
    raise NotImplementedError(_OWNER)


def status(pipeline: Path, *, as_json: bool) -> int:
    raise NotImplementedError(_OWNER)


def stop(pattern: str, *, mode: Literal["finalize", "pause"]) -> int:
    raise NotImplementedError(_OWNER)
