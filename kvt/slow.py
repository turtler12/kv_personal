"""Slow paths are refused or loud: every fallback from a fast path calls :func:`report`, which logs one WARNING per
(what, why), appends it to the step's ``$KVT_SLOW_LOG`` file (``kvt status`` / ``scripts/board.py`` alerts, SLOW
badge) and, for a hot path, raises :class:`SlowPathError` unless ``[speed] allow_slow`` matches it or
``KVT_ALLOW_FALLBACK=1`` (``docs/FASTPATHS.md``). CUDA paths only: a CPU run is not a fallback."""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from kvt import paths

log = logging.getLogger(__name__)

_SEEN: set[tuple[str, str]] = set()
_ALLOW: list[str] = []   # [speed] allow_slow of the running step (configure)


class SlowPathError(RuntimeError):
    """A hot-path fallback that ``[speed] allow_slow`` / ``KVT_ALLOW_FALLBACK`` does not allow."""


def configure(allow: Iterable[str]) -> None:
    """The running step's ``[speed] allow_slow`` patterns (fnmatch over the report's ``what``)."""
    _ALLOW[:] = list(allow)


def allowed(what: str) -> bool:
    """Whether slow path ``what`` may run: ``KVT_ALLOW_FALLBACK=1`` or an ``allow_slow`` pattern (configured or
    ``$KVT_ALLOW_SLOW`` from the runner) matches it."""
    pats = [*_ALLOW, *paths.allow_slow()]
    return paths.allow_fallback() or any(fnmatch.fnmatchcase(what, p) for p in pats)


def report(what: str, why: str, *, hot: bool = True) -> None:
    """This process takes slow path ``what`` because ``why``: logged and filed once per pair; a ``hot`` one raises
    unless allowed."""
    key = (what, why)
    ok = not hot or allowed(what)
    if key not in _SEEN:
        _SEEN.add(key)
        log.warning("SLOW PATH %s: %s%s", what, why, "" if ok else " (refused)")
        write({"what": what, "why": why, "hot": hot, "allowed": ok})
    if not ok:
        raise SlowPathError(f"slow path {what}: {why}. Fix the fast path, or allow it: [speed] allow_slow = "
                            f"[\"{what}\"] (or {paths.ENV_SLOW_ANY}=1)")


def write(item: Mapping[str, object]) -> None:
    """Append ``item`` (+ pid, time) to ``$KVT_SLOW_LOG`` when set."""
    path = paths.slow_log()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**item, "pid": os.getpid(), "time": time.time()}) + "\n")
    except OSError as e:
        log.warning("slow path file %s not written: %s", path, e)


def read(path: Path) -> list[dict[str, object]]:
    """The distinct reports of one slow-path file (first of each (what, why)); none when it is missing."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    out: dict[tuple[str, str], dict[str, object]] = {}
    for item in _lines(text):
        if "what" in item:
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
