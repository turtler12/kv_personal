"""The runner ledger (SCHEMAS.md section 11) and the OOM knob rules."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from kvt.config.schema import SpeedConfig
from kvt.pipeline.base import StepKey
from kvt.pipeline.ledger import (
    SCHEMA,
    Ledger,
    LedgerError,
    LedgerStopSignal,
    StepHeartbeat,
    effective_speed,
    halve_auto,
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
    assert line["event"] == "start" and line["attempt"] == 1 and line["step_key"] == str(K)
    assert [e["event"] for e in led.events(K)] == ["start"]
    led.record_knobs(K, {"train_batch": 8, "teacher_memo_gb": 12.0})
    assert led.knobs(K) == {"train_batch": 8, "teacher_memo_gb": 12.0}
    with pytest.raises(LedgerError):
        led.record_knobs(K, {"not_a_knob": 1})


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


def test_halve_auto_only_touches_auto_knobs() -> None:
    base = SpeedConfig(heldout_batch=4, cuda_graphs=True)
    got = halve_auto(base, {"train_batch": 8, "heldout_batch": 4, "teacher_memo_gb": 24.0, "ring_slots": 1})
    assert got["train_batch"] == 4 and got["teacher_memo_gb"] == 12.0
    assert "heldout_batch" not in got and "cuda_graphs" not in got      # explicit: never changed
    assert "ring_slots" not in got                                     # already 1: cannot halve
    assert "eval_batch" not in got                                     # never resolved: cannot halve
    assert got["recompute"] is True and got["moments_device"] == "cpu"
    sp = effective_speed(base, got)
    assert sp.train_batch == 4 and sp.heldout_batch == 4 and sp.recompute is True
    # a second OOM halves again from the stored value; nothing left -> empty
    again = halve_auto(base, {**got, "train_batch": 1, "teacher_memo_gb": 0.0})
    assert again == {}
    with pytest.raises(LedgerError):
        effective_speed(base, {"bogus": 1})
