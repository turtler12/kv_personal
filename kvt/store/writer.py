"""One active pod per durable tree (DECISIONS #3, critic #15): ``<durable>/WRITER`` (``kvt.paths.writer_path``) holds
``{"pipeline", "pod", "host", "pid", "heartbeat", "takeover_of"}``.

* ``kvt run`` calls :func:`claim` at start. No claim, or this pod's own claim: (re)claimed. Another pod's claim is
  refused with :class:`WriterHeld`, however old its heartbeat (DECISIONS #22: a stale WRITER is only ever taken over
  by hand, ``kvt run --takeover``, which records ``takeover_of``).
* The runner's single I/O thread calls :func:`heartbeat` every :data:`HEARTBEAT_S` and before each push batch; once
  the claim names another pod (a takeover elsewhere) it raises :class:`WriterHeld` and this pod stops pushing.
* The claim is written straight to durable (the one exception to hot-first writes; ``paths.pushable("WRITER")`` is
  False), as one small whole-file write, and read back: geesefs has no O_EXCL / fcntl guarantees, so a simultaneous
  claim by two pods resolves to the last writer and the other one sees it on read-back or at its next heartbeat.
* The claim is never deleted (a later run of the same pod simply reclaims it).

The pod id is the host name (a RunPod container's host name is its pod id), so ids never come from an env knob.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

from kvt import paths

HEARTBEAT_S = 60.0
"""Runner heartbeat period of the WRITER claim (recorded for ``kvt status``; staleness never auto-takes over)."""


class WriterHeld(RuntimeError):
    """Another pod holds the durable tree."""


def pod_id() -> str:
    """This pod's id: the host name."""
    return socket.gethostname()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_claim(path: Path | None = None) -> dict[str, object] | None:
    """The current claim, None if there is none. An unreadable claim counts as held by an unknown pod."""
    path = paths.writer_path() if path is None else path
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return {"pod": "<unreadable WRITER>", "pipeline": None, "heartbeat": None}
    return obj if isinstance(obj, dict) else {"pod": "<malformed WRITER>", "pipeline": None, "heartbeat": None}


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


def claim(pipeline: str, pod_id: str, *, takeover: bool) -> None:
    """Claim the durable tree for ``pipeline`` run by ``pod_id``; refuse another pod's claim unless ``takeover``."""
    path = paths.writer_path()
    have = read_claim(path)
    prev = None if have is None else str(have.get("pod"))
    if prev is not None and prev != pod_id and not takeover:
        raise WriterHeld(f"{path} is held by pod {prev!r} (pipeline {have.get('pipeline')!r}, last heartbeat "  # type: ignore[union-attr]
                         f"{have.get('heartbeat')!r}); stop it, or run with --takeover")  # type: ignore[union-attr]
    takeover_of = prev if prev is not None and prev != pod_id else (have or {}).get("takeover_of")
    _write(path, {"pipeline": pipeline, "pod": pod_id, "host": socket.gethostname(), "pid": os.getpid(),
                  "heartbeat": _now(), "takeover_of": takeover_of})
    back = read_claim(path)
    if back is None or back.get("pod") != pod_id:
        raise WriterHeld(f"{path}: claim lost to pod {None if back is None else back.get('pod')!r} on read-back")


def heartbeat(pod_id: str) -> None:
    """Refresh the claim's heartbeat; raise :class:`WriterHeld` if the tree is no longer claimed by ``pod_id``."""
    path = paths.writer_path()
    have = read_claim(path)
    if have is None or have.get("pod") != pod_id:
        raise WriterHeld(f"{path} is now held by {None if have is None else have.get('pod')!r}, not {pod_id!r}")
    _write(path, {**have, "heartbeat": _now(), "pid": os.getpid()})
