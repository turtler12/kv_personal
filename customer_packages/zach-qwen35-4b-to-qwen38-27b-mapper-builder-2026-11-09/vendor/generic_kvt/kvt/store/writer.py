"""One active pod per pipeline and no two pipelines writing one output: claims in ``<durable>/WRITERS/<pipeline>.json``.

A fresh foreign claim or output clash raises :class:`WriterHeld` unless ``takeover``; every claim file operation
gives up after :data:`TIMEOUT_S`.
"""

from __future__ import annotations

import calendar
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import TypeVar

from kvt import paths

UNREADABLE = "<unreadable claim>"
_BEAT = threading.Lock()

TIMEOUT_S = 30.0
CLAIM_TRIES = 3
T = TypeVar("T")


class WriterHeld(RuntimeError):
    """Another pod or pipeline holds this pipeline or its outputs."""


class ClaimTimeout(TimeoutError):
    """A claim file operation timed out."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _age_s(claim: dict[str, object]) -> float | None:
    """Seconds since the claim's heartbeat; None when missing or unparsable."""
    hb = claim.get("heartbeat")
    try:
        return time.time() - calendar.timegm(time.strptime(str(hb), "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return None


def _stale(claim: dict[str, object], stale_after_s: float | None) -> bool:
    age = _age_s(claim)
    return stale_after_s is not None and age is not None and age > stale_after_s


def _timed(fn: Callable[[], T], what: str) -> T:
    """``fn()`` in a daemon thread, raising :class:`ClaimTimeout` after :data:`TIMEOUT_S`."""
    out: list[T] = []
    err: list[BaseException] = []

    def body() -> None:
        try:
            out.append(fn())
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller
            err.append(e)

    t = threading.Thread(target=body, name="kvt-claim", daemon=True)
    t.start()
    t.join(TIMEOUT_S)
    if t.is_alive():
        raise ClaimTimeout(f"{what}: durable did not answer within {TIMEOUT_S:.0f} s")
    if err:
        raise err[0]
    return out[0]


def read_claim(path: Path) -> dict[str, object] | None:
    """The claim at ``path`` or None; an unreadable claim counts as held by an unknown pod."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    return obj if isinstance(obj, dict) else {"pod": UNREADABLE, "pipeline": None, "heartbeat": None}


def _write(path: Path, claim: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(claim, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)


def _clashes(pipeline: str, outputs: Collection[str], stale_after_s: float | None,
             siblings: Collection[str] = ()) -> list[str]:
    """One line per other (non-sibling) pipeline's fresh, unreleased claim listing one of ``outputs``."""
    root = paths.durable(paths.WRITERS)
    want, out = set(outputs), []
    for path in sorted(root.glob("*.json")) if root.is_dir() else ():
        c = read_claim(path)
        if path.stem == pipeline or path.stem in siblings or c is None or c.get("released") or _stale(c, stale_after_s):
            continue
        shared = sorted(want.intersection(c.get("outputs") or ()))   # type: ignore[arg-type]
        if "outputs" not in c:
            out.append(f"{path.stem}: unreadable claim {path}")
        elif shared:
            out.append(f"{path.stem} on pod {c.get('pod')!r} (heartbeat {c.get('heartbeat')!r}) writes {len(shared)} "
                       f"of them, e.g. {shared[:3]}")
    return out


def claim(pipeline: str, pod_id: str, *, takeover: bool, outputs: Collection[str],
          stale_after_s: float | None = None, siblings: Collection[str] = ()) -> dict[str, object] | None:
    """Claim ``pipeline`` for ``pod_id`` (``siblings`` may share outputs); returns the previous claim."""
    for i in range(CLAIM_TRIES):   # a geesefs stall usually clears within a minute: retry before failing the runner
        try:
            return _timed(lambda: _claim(pipeline, pod_id, takeover, outputs, stale_after_s, siblings),
                          f"claim {pipeline}")
        except ClaimTimeout:
            if i + 1 == CLAIM_TRIES:
                raise
    raise AssertionError("unreachable")


def _claim(pipeline: str, pod_id: str, takeover: bool, outputs: Collection[str],
           stale_after_s: float | None, siblings: Collection[str]) -> dict[str, object] | None:
    path = paths.writer_path(pipeline)
    have = read_claim(path)
    prev = None if have is None or have.get("released") else str(have.get("pod"))
    if prev is not None and prev != pod_id and not takeover and not _stale(have, stale_after_s):  # type: ignore[arg-type]
        raise WriterHeld(f"{path} is held by pod {prev!r} (last heartbeat {have.get('heartbeat')!r}, fresh); "  # type: ignore[union-attr]
                         "stop it, or run with --takeover")
    clash = _clashes(pipeline, outputs, stale_after_s, siblings)
    if clash and not takeover:
        raise WriterHeld("another running pipeline writes outputs of this plan:\n  " + "\n  ".join(clash)
                         + "\nrun them one after another (or --takeover if that pod is gone)")
    takeover_of = prev if prev is not None and prev != pod_id else (have or {}).get("takeover_of")
    _write(path, {"pipeline": pipeline, "pod": pod_id, "host": socket.gethostname(), "pid": os.getpid(),
                  "heartbeat": _now(), "takeover_of": takeover_of, "outputs": sorted(set(outputs)),
                  "released": None})
    back = read_claim(path)
    if back is None or back.get("pod") != pod_id:
        raise WriterHeld(f"{path}: claim lost to pod {None if back is None else back.get('pod')!r} on read-back")
    return have


def heartbeat(pipeline: str, pod_id: str) -> None:
    """Refresh the heartbeat; :class:`WriterHeld` if ``pod_id`` no longer holds the claim."""
    def body() -> None:
        path = paths.writer_path(pipeline)
        with _BEAT:   # the runner's threads never write one claim at once
            have = read_claim(path)
            if have is not None and have.get("pod") == UNREADABLE:   # a torn read: look once more, else transient
                time.sleep(1.0)
                have = read_claim(path)
                if have is not None and have.get("pod") == UNREADABLE:
                    raise OSError(f"{path}: claim unreadable")
            if have is None or have.get("pod") != pod_id or have.get("released"):
                raise WriterHeld(f"{path} is now held by {None if have is None else have.get('pod')!r}, not {pod_id!r}")
            _write(path, {**have, "heartbeat": _now(), "pid": os.getpid()})

    _timed(body, f"heartbeat {pipeline}")


def release(pipeline: str, pod_id: str) -> None:
    """Mark this pod's claim of ``pipeline`` released; another pod's claim is left alone."""
    def body() -> None:
        path = paths.writer_path(pipeline)
        have = read_claim(path)
        if have is not None and have.get("pod") == pod_id and not have.get("released"):
            _write(path, {**have, "released": _now()})

    _timed(body, f"release {pipeline}")
