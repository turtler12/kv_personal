"""kvt.store.rowlog: torn last line, mid-file corruption, dedup, shards, header checks, flush policy, and the
flush on SIGTERM / atexit / a writer SIGKILLed mid-line."""

from __future__ import annotations

import json
import logging
import signal

import pytest
from _store_proc import spawn, wait_for

from kvt.store.rowlog import (
    RowLog,
    RowLogError,
    read_rowlog,
    read_union,
    read_with_shards,
    rows_of_pass,
    shard_path,
    shard_paths,
    todo,
)

H = {"format": "kvt-results-v1", "result_key": "abc", "created": "t0", "shard": None}


def _row(i: int, pass_: str = "first", **kw) -> dict:
    return {"rid": f"q{i}|{pass_}", "id": f"q{i}", "pass": pass_, **kw}


def test_write_read_dedup(tmp_path):
    p = tmp_path / "r" / "x.jsonl"
    with RowLog(p, H) as rl:
        assert rl.append(_row(1, v=1))
        assert not rl.append(_row(1, v=2))  # first wins
        assert rl.append(_row(1, "retry", v=3))
        assert rl.present() == {"q1|first", "q1|retry"}
    header, rows = read_rowlog(p)
    assert header == H
    assert rows["q1|first"]["v"] == 1 and rows["q1|retry"]["v"] == 3
    assert set(rows_of_pass(rows, "retry")) == {"q1|retry"}
    with pytest.raises(ValueError):
        rows_of_pass(rows, "third")
    # duplicates already on disk (e.g. two writers' shards copied together): first wins on read too
    with open(p, "a") as fh:
        fh.write(json.dumps(_row(1, v=9)) + "\n")
    assert read_rowlog(p)[1]["q1|first"]["v"] == 1


def test_resume_and_todo(tmp_path):
    p = tmp_path / "x.jsonl"
    with RowLog(p, H) as rl:
        for i in range(5):
            rl.append(_row(i))
    with RowLog(p, {**H, "created": "t1"}) as rl:  # provenance may differ
        assert rl.header["created"] == "t0"  # the file keeps its own header
        wanted = [f"q{i}|first" for i in range(8)]
        assert rl.todo(wanted) == ["q5|first", "q6|first", "q7|first"]
        rl.append(_row(5))
    assert todo(["a", "b", "a", "c"], {"b"}) == ["a", "c"]
    assert len(read_rowlog(p)[1]) == 6


def test_header_mismatch_refused(tmp_path):
    p = tmp_path / "x.jsonl"
    RowLog(p, H).close()
    with pytest.raises(RowLogError, match="result_key"):
        RowLog(p, {**H, "result_key": "zzz"})
    with pytest.raises(RowLogError, match="created"):
        RowLog(p, {**H, "created": "t9"}, key_fields=("created",))


def test_one_writer_per_file(tmp_path):
    p = tmp_path / "x.jsonl"
    with RowLog(p, H):
        with pytest.raises(RowLogError, match="another writer"):
            RowLog(p, H)
    RowLog(p, H).close()  # released on close


def test_torn_last_line_dropped_then_cut_on_append(tmp_path, caplog):
    p = tmp_path / "x.jsonl"
    with RowLog(p, H) as rl:
        rl.append(_row(1))
        rl.append(_row(2))
    good = p.read_bytes()
    p.write_bytes(good + b'{"rid": "q3|first", "id": "q')
    with caplog.at_level(logging.WARNING):
        _, rows = read_rowlog(p)
    assert set(rows) == {"q1|first", "q2|first"} and "torn" in caplog.text
    assert p.read_bytes().endswith(b'"id": "q')  # the reader never modifies the file
    with RowLog(p, H) as rl:
        assert rl.present() == {"q1|first", "q2|first"}
        rl.append(_row(3))
    assert p.read_bytes().startswith(good)
    assert set(read_rowlog(p)[1]) == {"q1|first", "q2|first", "q3|first"}
    # a complete-but-unterminated last line and a newline-terminated garbage last line are torn too
    for tail in (json.dumps(_row(4)).encode(), b"\x00\x00\x00\n"):
        p.write_bytes(good + tail)
        assert set(read_rowlog(p)[1]) == {"q1|first", "q2|first"}


def test_midfile_corruption_raises_and_is_never_rewritten(tmp_path):
    p = tmp_path / "x.jsonl"
    with RowLog(p, H) as rl:
        rl.append(_row(1))
    bad = p.read_bytes() + b"{not json\n" + (json.dumps(_row(2)) + "\n").encode()
    p.write_bytes(bad)
    with pytest.raises(RowLogError, match="line 3"):
        read_rowlog(p)
    with pytest.raises(RowLogError):
        RowLog(p, H)
    assert p.read_bytes() == bad
    p.write_bytes(p.read_bytes().replace(b"{not json", b'{"x": 1}'))
    with pytest.raises(RowLogError, match="rid"):
        read_rowlog(p)
    p.write_bytes((json.dumps(_row(1)) + "\n").encode() * 2)
    with pytest.raises(RowLogError, match="header"):
        read_rowlog(p)


def test_empty_and_torn_header(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b"")
    assert read_rowlog(p) == ({}, {})
    p.write_bytes(b'{"header": {"form')
    assert read_rowlog(p) == ({}, {})
    with RowLog(p, H) as rl:
        rl.append(_row(1))
    assert read_rowlog(p)[0] == H
    with pytest.raises(FileNotFoundError):
        read_rowlog(tmp_path / "missing.jsonl")


def test_shards_union(tmp_path):
    base = tmp_path / "rk.jsonl"
    assert shard_path(base, 2).name == "rk.shard2.jsonl"
    with RowLog(base, H) as rl:
        rl.append(_row(1, src="base"))
    for i in (10, 2):
        with RowLog(shard_path(base, i), {**H, "shard": i}) as rl:
            rl.append(_row(1, src=f"s{i}"))
            rl.append(_row(100 + i, src=f"s{i}"))
    (tmp_path / "rk.shardx.jsonl").write_text("ignored")
    assert [p.name for p in shard_paths(base)] == ["rk.shard2.jsonl", "rk.shard10.jsonl"]
    header, rows = read_with_shards(base)
    assert header["shard"] is None
    assert rows["q1|first"]["src"] == "base"
    assert set(rows) == {"q1|first", "q102|first", "q110|first"}
    # base missing: shards alone; shard order decides the winner
    base.unlink()
    _, rows = read_with_shards(base)
    assert rows["q1|first"]["src"] == "s2"
    assert read_union([tmp_path / "nope.jsonl"]) == ({}, {})
    with RowLog(shard_path(base, 3), {**H, "result_key": "other"}) as rl:
        rl.append(_row(7))
    with pytest.raises(RowLogError, match="header mismatch"):
        read_with_shards(base)


def test_flush_policy(tmp_path, monkeypatch):
    p = tmp_path / "x.jsonl"
    rl = RowLog(p, H, flush_rows=3, flush_s=1000.0)
    rl.append(_row(1))
    rl.append(_row(2))
    assert read_rowlog(p)[1] == {}  # buffered
    assert rl.present() == {"q1|first", "q2|first"}  # but present
    rl.append(_row(3))
    assert len(read_rowlog(p)[1]) == 3
    import kvt.store.rowlog as mod

    t = [mod.time.monotonic()]
    monkeypatch.setattr(mod.time, "monotonic", lambda: t[0])
    rl.flush_s = 30.0
    rl.flush()
    rl.append(_row(4))
    assert len(read_rowlog(p)[1]) == 3
    t[0] += 31.0
    rl.append(_row(5))
    assert len(read_rowlog(p)[1]) == 5
    rl.close()
    rl.close()
    with pytest.raises(RowLogError):
        rl.append(_row(6))
    with pytest.raises(ValueError):
        RowLog(tmp_path / "y.jsonl", H).append({"id": "no rid"})


_CHILD_HEAD = """
    import os, signal, sys, time
    from pathlib import Path
    from kvt.store.rowlog import RowLog
    p = Path({p!r})
    H = {{"format": "f", "result_key": "k"}}
"""


def test_sigterm_flushes_and_terminates(tmp_path):
    p = tmp_path / "x.jsonl"
    proc = spawn(_CHILD_HEAD.format(p=str(p)) + """
    rl = RowLog(p, H)
    for i in range(5):
        rl.append({"rid": str(i)})
    print("READY", flush=True)
    time.sleep(60)
    """)
    wait_for(proc, "READY")
    assert read_rowlog(p)[1] == {}
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGTERM  # default disposition kept
    assert set(read_rowlog(p)[1]) == {"0", "1", "2", "3", "4"}


def test_sigterm_chains_previous_handler(tmp_path):
    p = tmp_path / "x.jsonl"
    proc = spawn(_CHILD_HEAD.format(p=str(p)) + """
    def mine(s, f):
        print("MINE", flush=True)
        sys.exit(3)
    signal.signal(signal.SIGTERM, mine)
    rl = RowLog(p, H)
    rl.append({"rid": "a"})
    print("READY", flush=True)
    time.sleep(60)
    """)
    wait_for(proc, "READY")
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 3 and "MINE" in out
    assert set(read_rowlog(p)[1]) == {"a"}


def test_atexit_flushes(tmp_path):
    p = tmp_path / "x.jsonl"
    proc = spawn(_CHILD_HEAD.format(p=str(p)) + """
    rl = RowLog(p, H)
    for i in range(3):
        rl.append({"rid": str(i)})
    """)
    proc.communicate(timeout=60)
    assert proc.returncode == 0
    assert set(read_rowlog(p)[1]) == {"0", "1", "2"}


def test_sigkill_mid_line_then_resume(tmp_path):
    """A writer killed in the middle of writing a row leaves a torn last line; the reader drops it and the next
    writer cuts it and resumes with todo = wanted - present."""
    p = tmp_path / "x.jsonl"
    proc = spawn(_CHILD_HEAD.format(p=str(p)) + """
    import kvt.store.rowlog as mod
    real = mod._write_all
    def slow(fd, data):
        if b'"rid":"40"' in data:      # the second batch: write half of it, then hang
            real(fd, data[: len(data) // 2 + 7])
            print("MID", flush=True)
            time.sleep(60)
        real(fd, data)
    mod._write_all = slow
    rl = RowLog(p, H)
    for i in range(64):
        rl.append({"rid": str(i), "pad": "x" * 50})
    """)
    wait_for(proc, "MID")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=30)
    assert not p.read_bytes().endswith(b"\n")
    _, rows = read_rowlog(p)
    n_first = len(rows)
    assert 32 <= n_first < 64 and set(rows) == {str(i) for i in range(n_first)}
    with RowLog(p, {"format": "f", "result_key": "k"}) as rl:
        for rid in rl.todo([str(i) for i in range(64)]):
            rl.append({"rid": rid, "pad": "y"})
    _, rows = read_rowlog(p)
    assert set(rows) == {str(i) for i in range(64)}
    assert rows["0"]["pad"] == "x" * 50 and rows["63"]["pad"] == "y"
