"""Slow-path reports: every fallback from a fast path to a slower one calls :func:`report`, which logs one WARNING per
(what, why) and appends it to the step's ``$KVT_SLOW_LOG`` file that ``kvt status`` / ``scripts/board.py`` turn into
alerts (``docs/FASTPATHS.md``). A ``refusable`` report raises :class:`SlowPathRefused` under ``[speed] slow_paths =
"refuse"``."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path

from kvt import paths

log = logging.getLogger(__name__)

_SEEN: set[tuple[str, str]] = set()


class SlowPathRefused(RuntimeError):
    """A refusable slow path was taken under ``[speed] slow_paths = "refuse"``."""


def report(what: str, why: str, *, refusable: bool = False) -> None:
    """Report that this process takes slow path ``what`` because ``why`` (once per pair)."""
    key = (what, why)
    if key not in _SEEN:
        _SEEN.add(key)
        log.warning("SLOW PATH %s: %s", what, why)
        path = paths.slow_log()
        if path is not None:
            line = json.dumps({"what": what, "why": why, "refusable": refusable, "pid": os.getpid(),
                               "time": time.time()})
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError as e:
                log.warning("slow path file %s not written: %s", path, e)
    if refusable and paths.slow_paths() == "refuse":
        raise SlowPathRefused(f"slow path refused: {what} ({why}); set [speed] slow_paths = \"warn\" to run it anyway")


def read(path: Path) -> list[dict[str, object]]:
    """The distinct reports of one slow-path file (first of each (what, why)); none when it is missing."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    out: dict[tuple[str, str], dict[str, object]] = {}
    for item in _lines(text):
        out.setdefault((str(item.get("what")), str(item.get("why"))), item)
    return list(out.values())


def _lines(text: str) -> Iterator[dict[str, object]]:
    for ln in text.splitlines():
        try:
            item = json.loads(ln)
        except ValueError:
            continue   # a line still being written
        if isinstance(item, dict):
            yield item
