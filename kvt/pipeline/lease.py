"""``<hot>/_hot/LEASE``: who holds this pod's runner (owner, pipelines, checkout, pid, heartbeat, ETA), one JSON line.

Written by ``kvt up`` / ``kvt run``, refreshed by the runner, removed when it exits; ``scripts/pod.sh`` reads it over
ssh before ``deploy`` / ``setup`` / ``up`` (``scripts/podguard.py`` decides)."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from kvt import paths

BEAT_S = 30.0
FRESH_S = 300.0
"""A lease whose heartbeat is younger than this holds the pod even after its pid is gone (the owner may restart)."""


def lease_path() -> Path:
    return paths.hot_only() / "LEASE"


def read(path: Path | None = None) -> dict[str, object] | None:
    try:
        got = json.loads((path or lease_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


class Lease:
    """This process's lease; :meth:`update` sets fields, :meth:`write` (or the :meth:`start` thread) writes it."""

    def __init__(self, pipelines: Sequence[str], *, pid: int | None = None, checkout: Path | None = None,
                 clock=time.time) -> None:
        self.clock = clock
        self.path = lease_path()
        now = clock()
        self.data: dict[str, object] = {
            "owner": paths.run_owner(), "pipelines": list(pipelines), "pid": os.getpid() if pid is None else pid,
            "checkout": str(paths.repo_root() if checkout is None else checkout), "pod": paths.pod_id(),
            "hot": str(paths.hot_root()), "started": now, "heartbeat": now, "eta_s": None, "counts": {}}
        self._lock = threading.Lock()
        self._halt = threading.Event()

    def update(self, **fields: object) -> None:
        with self._lock:
            self.data.update(fields)

    def write(self) -> None:
        """Refresh the heartbeat and write the file atomically (never raises; nothing after :meth:`release`)."""
        with self._lock:
            if self._halt.is_set():
                return
            self.data["heartbeat"] = self.clock()
            text = json.dumps(self.data, sort_keys=True, default=str) + "\n"
            tmp = self.path.with_name(f".LEASE.{os.getpid()}.tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                with contextlib.suppress(OSError):
                    tmp.unlink()

    def start(self, every_s: float = BEAT_S) -> Lease:
        """Write now and every ``every_s`` on a daemon thread until :meth:`release`."""
        self.write()

        def loop() -> None:
            while not self._halt.wait(every_s):
                with contextlib.suppress(Exception):   # a bad beat never ends the beats (nor touches the runner)
                    self.write()

        threading.Thread(target=loop, name="kvt-lease", daemon=True).start()
        return self

    def release(self) -> None:
        """Stop the beats and remove the file if it is still this lease's (same pid)."""
        with self._lock:
            self._halt.set()
            remove(int(self.data["pid"]))   # type: ignore[call-overload]


def remove(pid: int) -> bool:
    """Remove the lease when ``pid`` holds it; True when removed."""
    cur = read()
    if cur is None or cur.get("pid") != pid:
        return False
    with contextlib.suppress(OSError):
        lease_path().unlink()
        return True
    return False
