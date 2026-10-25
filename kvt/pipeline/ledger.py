"""``_hot/ledger.sqlite``: the runner's hot, advisory record of every step (SCHEMAS.md section 11): status, attempt,
pid / pgid, GPU set, heartbeat, exit code, a step's out-of-memory count and widened layout, and an event log.

**Advisory.** ``Step.done()`` (a pure predicate on durable outputs) is authoritative: on start the runner re-checks
every node and a ``done`` row whose outputs are gone is re-run. The ledger only carries what a predicate cannot know:
which process runs a step, how often it was tried and how often it ran out of memory.

**Liveness.** A running step's heartbeat is refreshed every ``globals [runner] heartbeat_s`` by the runner while the
child is alive, and by the child itself through :class:`StepHeartbeat`. A row whose pid is dead, or whose heartbeat
is older than ``stale_after_s`` without a verifiable live process, is requeued (``kvt.pipeline.runner``).

**Stop requests** (``kvt stop <glob> --finalize|--pause``) are ``meta`` rows ``stop:<step_key>`` = mode, read by the
step through :class:`LedgerStopSignal` (the ``kvt.train.base.StopSignal`` of training loops).

**OOM.** ``oom:<step_key>`` counts a step's GPU out-of-memory failures (the runner launches it with memory scale
``0.5 ** count``, ``kvt.models.placement.mem_scale``); ``layout:<step_key>`` = the wider layout the runner gave it
after repeated OOMs. Both are cleared when the step is done.

One connection per operation (sqlite3 connections are per thread; the runner, its I/O thread and step children all
write), WAL journal, 30 s busy timeout. The file lives on local disk only (fcntl/sqlite locks are unsafe on geesefs).
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import typing
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal

from kvt import paths
from kvt.pipeline.base import StepKey

SCHEMA = "kvt-ledger-v1"
STATUSES = ("pending", "ready", "running", "done", "failed", "blocked", "paused")
StopMode = Literal["finalize", "pause"]
COLUMNS = ("kind", "phase", "status", "attempt", "pid", "pgid", "gpus", "started", "heartbeat", "finished", "rc",
           "error", "log")

_DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS steps(
  step_key TEXT PRIMARY KEY, kind TEXT NOT NULL, phase TEXT,
  status TEXT NOT NULL CHECK (status IN ('pending','ready','running','done','failed','blocked','paused')),
  attempt INTEGER NOT NULL DEFAULT 0, pid INTEGER, pgid INTEGER, gpus TEXT,
  started REAL, heartbeat REAL, finished REAL, rc INTEGER, error TEXT, log TEXT);
CREATE TABLE IF NOT EXISTS knobs(step_key TEXT NOT NULL, knob TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY (step_key, knob));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, step_key TEXT,
  event TEXT NOT NULL, detail TEXT);
"""


class LedgerError(RuntimeError):
    """The ledger file belongs to another schema or a write was malformed."""


class Ledger:
    """The runner ledger at ``path`` (default ``kvt.paths.ledger_path()``)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(paths.ledger_path() if path is None else path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(_DDL)
            have = c.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            if have is None:
                c.execute("INSERT INTO meta(key, value) VALUES ('schema', ?)", (SCHEMA,))
            elif have[0] != SCHEMA:
                raise LedgerError(f"{self.path}: schema {have[0]!r}, expected {SCHEMA!r}")

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        c.row_factory = sqlite3.Row
        try:
            yield c
        finally:
            c.close()

    # -- meta ---------------------------------------------------------------------------------------------------------
    def meta(self, key: str) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row[0]

    def set_meta(self, key: str, value: str | None) -> None:
        """Set (or, with None, remove) one meta value."""
        with self._conn() as c:
            if value is None:
                c.execute("DELETE FROM meta WHERE key=?", (key,))
            else:
                c.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                          (key, value))

    # -- steps --------------------------------------------------------------------------------------------------------
    def ensure(self, key: StepKey, phase: str | None) -> None:
        """Add a ``pending`` row for ``key`` unless it exists."""
        with self._conn() as c:
            c.execute("INSERT OR IGNORE INTO steps(step_key, kind, phase, status) VALUES (?, ?, ?, 'pending')",
                      (str(key), key.kind, phase))

    def row(self, key: StepKey | str) -> dict[str, object] | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM steps WHERE step_key=?", (str(key),)).fetchone()
        return None if r is None else _row(r)

    def rows(self) -> list[dict[str, object]]:
        with self._conn() as c:
            return [_row(r) for r in c.execute("SELECT * FROM steps ORDER BY step_key")]

    def status(self, key: StepKey) -> str:
        r = self.row(key)
        return "pending" if r is None else str(r["status"])

    def mark(self, key: StepKey, status: str, **fields: object) -> None:
        """Set ``status`` (and any other columns given) of ``key``; the row is created if missing."""
        if status not in STATUSES:
            raise LedgerError(f"bad status {status!r}")
        bad = set(fields) - set(COLUMNS)
        if bad:
            raise LedgerError(f"unknown ledger column(s) {sorted(bad)}")
        if "gpus" in fields and fields["gpus"] is not None and not isinstance(fields["gpus"], str):
            fields["gpus"] = json.dumps(list(fields["gpus"]))  # type: ignore[call-overload]
        self.ensure(key, typing.cast(str | None, fields.get("phase")))
        cols = {"status": status, **fields}
        sets = ", ".join(f"{k}=?" for k in cols)
        with self._conn() as c:
            c.execute(f"UPDATE steps SET {sets} WHERE step_key=?", (*cols.values(), str(key)))

    def heartbeat(self, key: StepKey | str, ts: float | None = None) -> None:
        with self._conn() as c:
            c.execute("UPDATE steps SET heartbeat=? WHERE step_key=?", (time.time() if ts is None else ts, str(key)))

    # -- events -------------------------------------------------------------------------------------------------------
    def event(self, key: StepKey | str | None, event: str, detail: Mapping[str, object] | None = None,
              ts: float | None = None) -> dict[str, object]:
        """Append one event; returns it as the ``events.jsonl`` line object (SCHEMAS.md section 12)."""
        ts = time.time() if ts is None else ts
        d = dict(detail or {})
        with self._conn() as c:
            c.execute("INSERT INTO events(ts, step_key, event, detail) VALUES (?, ?, ?, ?)",
                      (ts, None if key is None else str(key), event, json.dumps(d, sort_keys=True)))
        return {"ts": ts, "step_id": None if key is None else str(key), "event": event,
                "attempt": d.get("attempt"), "detail": d}

    def events(self, key: StepKey | str | None = None) -> list[dict[str, object]]:
        q, args = "SELECT * FROM events", ()
        if key is not None:
            q, args = q + " WHERE step_key=?", (str(key),)
        with self._conn() as c:
            return [{"ts": r["ts"], "step_key": r["step_key"], "event": r["event"], "detail": json.loads(r["detail"])}
                    for r in c.execute(q + " ORDER BY id", args)]

    # -- out of memory ------------------------------------------------------------------------------------------------
    def ooms(self, key: StepKey | str) -> int:
        """How often ``key`` ran out of GPU memory since it was last done."""
        return int(self.meta(f"oom:{key}") or 0)

    def add_oom(self, key: StepKey | str) -> int:
        n = self.ooms(key) + 1
        self.set_meta(f"oom:{key}", str(n))
        return n

    def layout(self, key: StepKey | str) -> tuple[int, int] | None:
        """(gpus, tensor-parallel degree) the runner widened ``key`` to after OOMs, None = as planned."""
        v = self.meta(f"layout:{key}")
        return None if v is None else typing.cast(tuple[int, int], tuple(json.loads(v)))

    def layouts(self) -> dict[str, tuple[int, int]]:
        """Every widened layout, by step key."""
        with self._conn() as c:
            rows = c.execute("SELECT key, value FROM meta WHERE key LIKE 'layout:%'").fetchall()
        return {r[0][len("layout:"):]: typing.cast(tuple[int, int], tuple(json.loads(r[1]))) for r in rows}

    def set_layout(self, key: StepKey | str, gpus: int, tp: int) -> None:
        self.set_meta(f"layout:{key}", json.dumps([gpus, tp]))

    def clear_oom(self, key: StepKey | str) -> None:
        for m in (f"oom:{key}", f"layout:{key}"):
            self.set_meta(m, None)

    # -- stop requests ------------------------------------------------------------------------------------------------
    def request_stop(self, key: StepKey | str, mode: StopMode) -> None:
        if mode not in ("finalize", "pause"):
            raise LedgerError(f"bad stop mode {mode!r}")
        self.set_meta(f"stop:{key}", mode)

    def stop_request(self, key: StepKey | str) -> StopMode | None:
        v = self.meta(f"stop:{key}")
        return typing.cast(StopMode, v) if v in ("finalize", "pause") else None

    def clear_stop(self, key: StepKey | str) -> None:
        self.set_meta(f"stop:{key}", None)


def _row(r: sqlite3.Row) -> dict[str, object]:
    d = dict(r)
    d["gpus"] = None if d["gpus"] is None else tuple(json.loads(d["gpus"]))
    return d


# ------------------------------------------------------------------------------------------------- child helpers
class StepHeartbeat:
    """Context manager for the step process (``kvt step <key>``): refreshes the ledger heartbeat of ``key`` every
    ``every_s`` (``globals [runner] heartbeat_s``) from a daemon thread."""

    def __init__(self, key: StepKey | str, ledger: Ledger, every_s: float) -> None:
        self.key, self.every_s = str(key), every_s
        self.ledger = ledger
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"heartbeat-{self.key}", daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            with contextlib.suppress(sqlite3.Error):
                self.ledger.heartbeat(self.key)

    def __enter__(self) -> StepHeartbeat:
        self.ledger.heartbeat(self.key)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


class LedgerStopSignal:
    """``kvt.train.base.StopSignal`` backed by the ledger's ``stop:<step_key>`` request (read at most every
    ``poll_s`` seconds)."""

    def __init__(self, key: StepKey | str, ledger: Ledger | None = None, poll_s: float = 5.0) -> None:
        self.key, self.poll_s = str(key), poll_s
        self.ledger = Ledger() if ledger is None else ledger
        self._last = -float("inf")
        self._value: Literal["none", "finalize", "pause"] = "none"

    def requested(self) -> Literal["none", "finalize", "pause"]:
        now = time.monotonic()
        if self._value == "none" and now - self._last >= self.poll_s:
            self._last = now
            self._value = self.ledger.stop_request(self.key) or "none"
        return self._value
