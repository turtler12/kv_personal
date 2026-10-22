"""``_hot/ledger.sqlite``: the runner's hot, advisory record of every step (SCHEMAS.md section 11): status, attempt,
pid / pgid, GPU set, heartbeat, exit code, the resolved or OOM-halved ``"auto"`` speed knobs, and an event log.

**Advisory.** ``Step.done()`` (a pure predicate on durable outputs) is authoritative: on start the runner re-checks
every node and a ``done`` row whose outputs are gone is re-run. The ledger only carries what a predicate cannot know:
which process runs a step, how often it was tried, and which knobs it was given.

**Liveness.** A running step's heartbeat is refreshed every ``globals [runner] heartbeat_s`` by the runner while the
child is alive, and by the child itself through :class:`StepHeartbeat`. A row whose pid is dead, or whose heartbeat
is older than ``stale_after_s`` without a verifiable live process, is requeued (``kvt.pipeline.runner``).

**Stop requests** (``kvt stop <glob> --finalize|--pause``) are ``meta`` rows ``stop:<step_key>`` = mode, read by the
step through :class:`LedgerStopSignal` (the ``kvt.train.base.StopSignal`` of training loops).

**OOM.** :func:`halve_auto` halves only the knobs that are ``"auto"`` in the step's ``SpeedConfig`` (recipe fields
and explicitly set knobs never change). A step records what it resolved each ``"auto"`` knob to with
:meth:`Ledger.record_knobs`; :func:`effective_speed` hands the stored values back on the next attempt.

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
from dataclasses import fields as dc_fields
from dataclasses import replace
from pathlib import Path
from typing import Literal

from kvt import paths
from kvt.config.schema import SpeedConfig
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

    # -- knobs --------------------------------------------------------------------------------------------------------
    def knobs(self, key: StepKey | str) -> dict[str, object]:
        """The stored (resolved or halved) knob values of ``key``."""
        with self._conn() as c:
            return {r["knob"]: json.loads(r["value"])
                    for r in c.execute("SELECT knob, value FROM knobs WHERE step_key=?", (str(key),))}

    def record_knobs(self, key: StepKey | str, values: Mapping[str, object]) -> None:
        """Store knob values (a step records what it resolved each ``"auto"`` knob to; the runner stores halvings)."""
        names = {f.name for f in dc_fields(SpeedConfig)}
        bad = set(values) - names
        if bad:
            raise LedgerError(f"unknown speed knob(s) {sorted(bad)}")
        with self._conn() as c:
            c.executemany("INSERT INTO knobs(step_key, knob, value) VALUES (?, ?, ?) "
                          "ON CONFLICT(step_key, knob) DO UPDATE SET value=excluded.value",
                          [(str(key), k, json.dumps(v)) for k, v in values.items()])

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


# ------------------------------------------------------------------------------------------------- speed knobs
UNHALVED = frozenset({"tensor_parallel"})
"""``"auto"`` speed knobs an OOM never halves (:func:`halve_auto`)."""


def _knob_type(name: str) -> type:
    """The non-"auto" value type of a SpeedConfig knob (int, float, bool or str)."""
    tp = typing.get_type_hints(SpeedConfig)[name]
    args = [a for a in typing.get_args(tp) if typing.get_origin(a) is not Literal] or [tp]
    return typing.cast(type, args[0])


def effective_speed(base: SpeedConfig, knobs: Mapping[str, object]) -> SpeedConfig:
    """``base`` with the ledger's stored knob values applied (values of unknown knobs are refused)."""
    names = {f.name for f in dc_fields(SpeedConfig)}
    bad = set(knobs) - names
    if bad:
        raise LedgerError(f"unknown speed knob(s) {sorted(bad)}")
    return replace(base, **knobs) if knobs else base


def halve_auto(base: SpeedConfig, resolved: Mapping[str, object]) -> dict[str, object]:
    """The knob values to store after an OOM. Only knobs that are ``"auto"`` in ``base`` change:

    * int knobs (batches, chunk, slots, workers): the resolved value halved, at least 1 (not halvable below 1);
    * float knobs (memo / cache GB): the resolved value halved;
    * ``recompute`` -> True, ``cuda_graphs`` -> False, ``moments_device`` -> ``"cpu"`` (the memory-lean setting).

    A numeric ``"auto"`` knob the step never resolved (no ``resolved`` entry) cannot be halved and is left out.
    ``tensor_parallel`` never changes here: it is the step's layout (planned with the DAG), not a memory knob."""
    out: dict[str, object] = {}
    for name in base.auto_fields():
        if name in UNHALVED:
            continue
        tp = _knob_type(name)
        have = resolved.get(name)
        if name == "recompute":
            out[name] = True
        elif name == "cuda_graphs":
            out[name] = False
        elif name == "moments_device":
            out[name] = "cpu"
        elif tp is int and isinstance(have, int) and not isinstance(have, bool) and have > 1:
            out[name] = have // 2
        elif tp is float and isinstance(have, int | float) and not isinstance(have, bool) and have > 0:
            out[name] = float(have) / 2
    return {k: v for k, v in out.items() if resolved.get(k) != v}
