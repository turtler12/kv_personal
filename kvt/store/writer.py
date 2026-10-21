"""One active pod per pipeline, and no two running pipelines writing the same output: ``<durable>/WRITERS/
<pipeline>.json`` (``kvt.paths.writer_path``) holds ``{"pipeline", "pod", "host", "pid", "heartbeat", "takeover_of",
"outputs", "released"}``.

* ``kvt run`` calls :func:`claim` at start with the plan's logical output keys
  (``kvt.pipeline.dag.Dag.output_keys``). This pipeline's own claim: no claim, a released one or this pod's is
  (re)claimed; another pod's live claim is refused with :class:`WriterHeld`, however old its heartbeat (a stale claim
  is only ever taken over by hand, ``kvt run --takeover``, which records ``takeover_of``). Every other pipeline's
  unreleased claim that lists one of this plan's output keys is refused too (``--takeover`` overrides that as well,
  for a claim whose pod is gone). Pipelines with disjoint outputs (Qwen ladder, Mistral, GLM) run at the same time on
  separate pods sharing one durable tree: pushes never delete or truncate.
* The runner's single I/O thread calls :func:`heartbeat` every ``globals [runner] heartbeat_s`` and before each push
  batch; once the claim names another pod (a takeover elsewhere) it raises :class:`WriterHeld` and this pod stops
  pushing. On exit the runner calls :func:`release`.
* Claims are written straight to durable (the one exception to hot-first writes; ``paths.pushable`` is False), as one
  small whole-file write, and read back: geesefs has no O_EXCL / fcntl guarantees, so a simultaneous claim by two pods
  resolves to the last writer and the other one sees it on read-back or at its next heartbeat.

The pod id is ``kvt.paths.pod_id()`` (``$KVT_POD``, else the host name). GPU ids are per pod (one runner per pod).
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Collection
from pathlib import Path

from kvt import paths


class WriterHeld(RuntimeError):
    """Another pod holds this pipeline, or another running pipeline writes one of its outputs."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_claim(path: Path) -> dict[str, object] | None:
    """The claim at ``path``, None if there is none. An unreadable claim counts as held by an unknown pod."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    return obj if isinstance(obj, dict) else {"pod": "<unreadable claim>", "pipeline": None, "heartbeat": None}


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


def _clashes(pipeline: str, outputs: Collection[str]) -> list[str]:
    """Every other pipeline's unreleased claim that lists one of ``outputs`` (one line each)."""
    root = paths.durable(paths.WRITERS)
    want, out = set(outputs), []
    for path in sorted(root.glob("*.json")) if root.is_dir() else ():
        c = read_claim(path)
        if path.stem == pipeline or c is None or c.get("released"):
            continue
        shared = sorted(want.intersection(c.get("outputs") or ()))   # type: ignore[arg-type]
        if "outputs" not in c:
            out.append(f"{path.stem}: unreadable claim {path}")
        elif shared:
            out.append(f"{path.stem} on pod {c.get('pod')!r} (heartbeat {c.get('heartbeat')!r}) writes {len(shared)} "
                       f"of them, e.g. {shared[:3]}")
    return out


def claim(pipeline: str, pod_id: str, *, takeover: bool, outputs: Collection[str]) -> dict[str, object] | None:
    """Claim ``pipeline`` (writing ``outputs``) for ``pod_id`` (module doc); returns the previous claim."""
    path = paths.writer_path(pipeline)
    have = read_claim(path)
    prev = None if have is None or have.get("released") else str(have.get("pod"))
    if prev is not None and prev != pod_id and not takeover:
        raise WriterHeld(f"{path} is held by pod {prev!r} (last heartbeat {have.get('heartbeat')!r}); "  # type: ignore[union-attr]
                         "stop it, or run with --takeover")
    clash = _clashes(pipeline, outputs)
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
    """Refresh the claim's heartbeat; raise :class:`WriterHeld` if ``pipeline`` is no longer claimed by ``pod_id``."""
    path = paths.writer_path(pipeline)
    have = read_claim(path)
    if have is None or have.get("pod") != pod_id or have.get("released"):
        raise WriterHeld(f"{path} is now held by {None if have is None else have.get('pod')!r}, not {pod_id!r}")
    _write(path, {**have, "heartbeat": _now(), "pid": os.getpid()})


def release(pipeline: str, pod_id: str) -> None:
    """Mark this pod's claim of ``pipeline`` released (the runner exited); another pod's claim is left alone."""
    path = paths.writer_path(pipeline)
    have = read_claim(path)
    if have is not None and have.get("pod") == pod_id and not have.get("released"):
        _write(path, {**have, "released": _now()})
