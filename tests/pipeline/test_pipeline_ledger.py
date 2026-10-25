"""The runner ledger (SCHEMAS.md section 11) and its out-of-memory state."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from kvt.pipeline.base import StepKey
from kvt.pipeline.ledger import (
    SCHEMA,
    Ledger,
    LedgerError,
    LedgerStopSignal,
    StepHeartbeat,
)

K = StepKey("fit", "0123456789abcdef")


def test_schema_tables(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.sqlite")
    c = sqlite3.connect(led.path)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"meta", "steps", "knobs", "events"} <= tables
    assert led.meta("schema") == SCHEMA
    c.execute("UPDATE meta SET value='other' WHERE key='schema'")
    c.commit()
    with pytest.raises(LedgerError):
        Ledger(led.path)


def test_mark_rows_events_knobs(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.sqlite")
    assert led.status(K) == "pending"
    led.mark(K, "running", attempt=1, pid=123, pgid=123, gpus=[2, 3], started=1.0, heartbeat=1.0)
    row = led.row(K)
    assert row["status"] == "running" and row["gpus"] == (2, 3) and row["kind"] == "fit"
    with pytest.raises(LedgerError):
        led.mark(K, "bogus")
    with pytest.raises(LedgerError):
        led.mark(K, "done", nonsense=1)
    led.heartbeat(K, 5.0)
    assert led.row(K)["heartbeat"] == 5.0
    line = led.event(K, "start", {"attempt": 1})
    assert line["event"] == "start" and line["attempt"] == 1 and line["step_id"] == str(K)
    assert [e["event"] for e in led.events(K)] == ["start"]
    assert led.ooms(K) == 0 and led.layout(K) is None
    assert led.add_oom(K) == 1 and led.add_oom(K) == 2
    led.set_layout(K, 2, 2)
    assert led.layout(K) == (2, 2) and led.layouts() == {str(K): (2, 2)}
    led.clear_oom(K)
    assert led.ooms(K) == 0 and led.layout(K) is None


def test_stop_signal_and_heartbeat_thread(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.sqlite")
    led.ensure(K, None)
    sig = LedgerStopSignal(K, led, poll_s=0.0)
    assert sig.requested() == "none"
    led.request_stop(K, "finalize")
    assert sig.requested() == "finalize"
    led.clear_stop(K)
    assert led.stop_request(K) is None
    led.mark(K, "running", heartbeat=0.0)
    with StepHeartbeat(K, led, every_s=0.05):
        time.sleep(0.2)
    assert led.row(K)["heartbeat"] > time.time() - 5
