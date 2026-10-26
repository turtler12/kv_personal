"""Push: ledger quick check, one-pass stream + hash, sidecar written last, never deletes / truncates, hot-only and
temporaries skipped, resume slots latest-only with SLOT.json last and only when asked, probe failure."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from kvt import paths
from kvt.store import atomic, sync


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    hot, dur = tmp_path / "hot", tmp_path / "durable"
    hot.mkdir()
    dur.mkdir()
    monkeypatch.setenv(paths.ENV_HOT, str(hot))
    monkeypatch.setenv(paths.ENV_DURABLE, str(dur))
    return hot, dur


def put(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_push_copies_with_sidecar_last(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    hot, dur = roots
    put(hot, "maps/p/k/record.json", b'{"a": 1}')
    put(hot, "results/e/native/m/r.jsonl", b'{"header": {}}\n{"rid": "1"}\n')
    order: list[tuple[str, bool]] = []
    real = atomic.write_sidecar

    def spy(path: Path, sha_: str | None = None) -> str:
        p = Path(path)
        order.append((p.name, p.exists() and sha(p.read_bytes()) == sha_))
        return real(path, sha_)

    monkeypatch.setattr(sync.atomic, "write_sidecar", spy)
    rep = sync.push_report()
    assert sorted(rep.copied) == ["maps/p/k/record.json", "results/e/native/m/r.jsonl"]
    assert order and all(ok for _, ok in order)            # the data file was complete when its sidecar was written
    assert atomic.read_sidecar(dur / "maps/p/k/record.json") == sha(b'{"a": 1}')
    assert sync.push() == 0                                 # ledger quick check: nothing changed


def test_growing_jsonl_is_recopied_whole(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    f = put(hot, "results/e/native/m/r.jsonl", b'{"header": {}}\n')
    sync.push()
    with open(f, "ab") as fh:
        fh.write(b'{"rid": "1"}\n')
    assert sync.push_report().copied == ["results/e/native/m/r.jsonl"]   # durable was a prefix: allowed
    assert (dur / "results/e/native/m/r.jsonl").read_bytes() == f.read_bytes()
    out = dur / "results/e/native/m/r.jsonl"
    assert atomic.read_sidecar(out) == atomic.sha256_file(out)


def test_never_deletes(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    f = put(hot, "maps/p/k/map.safetensors", b"x" * 100)
    sync.push()
    f.unlink()
    sync.push()
    assert (dur / "maps/p/k/map.safetensors").read_bytes() == b"x" * 100


def test_never_truncates_another_writers_file(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    put(dur, "runs/p/events.jsonl", b"line1\nline2\nline3\n")
    atomic.write_sidecar(dur / "runs/p/events.jsonl")
    put(hot, "runs/p/events.jsonl", b"other\n")            # a fresh pod that did not restore it
    rep = sync.push_report()
    assert rep.copied == [] and rep.refused and rep.refused[0][0] == "runs/p/events.jsonl"
    assert (dur / "runs/p/events.jsonl").read_bytes() == b"line1\nline2\nline3\n"
    put(hot, "runs/p/events.jsonl", b"line1\nline2\nline3\nline4\n")   # extends it: allowed
    assert sync.push_report().copied == ["runs/p/events.jsonl"]
    # no sidecar (a torn push) and larger than hot: refused; smaller: overwritten
    put(dur, "maps/q/k/record.json", b"torn-but-long" * 10)
    put(hot, "maps/q/k/record.json", b"short")
    assert sync.push_report().refused[0][0] == "maps/q/k/record.json"
    put(dur, "maps/q/k/record.json", b"t")
    assert sync.push_report().copied == ["maps/q/k/record.json"]


def test_own_file_may_shrink_and_identical_is_skipped(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    f = put(hot, "runs/p/status.json", b'{"long": "status text"}')
    sync.push()
    f.write_bytes(b"{}")
    assert sync.push_report().copied == ["runs/p/status.json"]       # durable holds our last push
    put(dur, "maps/x/k/record.json", b"same")
    atomic.write_sidecar(dur / "maps/x/k/record.json")
    put(hot, "maps/x/k/record.json", b"same")
    rep = sync.push_report()
    assert rep.copied == [] and not rep.refused


def test_hot_only_writer_and_temporaries_never_pushed(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    put(hot, "_hot/ledger.sqlite", b"db")
    put(hot, "WRITERS/p.json", b"{}")
    put(hot, "maps/p/k/.map.safetensors.host.1.abcd.tmp", b"partial")
    put(hot, "maps/p/k/.tmpfxapxM", b"partial")          # safetensors' Rust tempfile while a save is in progress
    put(hot, "maps/p/k/map.safetensors.sha256", b"x")
    put(hot, "maps/p/k/record.json", b"{}")
    put(hot, "policy/r/ak/_raw/x.json", b"{}")
    put(hot, "envs/x.tar", b"x")
    assert sync.push_report().copied == ["maps/p/k/record.json"]
    assert not (dur / "_hot").exists() and not (dur / "WRITERS").exists()
    # explicit relpaths limit the scope
    put(hot, "results/a.jsonl", b"1")
    put(hot, "results/b.jsonl", b"2")
    assert sync.push_report(["results/a.jsonl"]).copied == ["results/a.jsonl"]


def _slot(hot: Path, job: str, name: str, slot: str, seq: int, payload: bytes, *, consistent: bool = True) -> None:
    d = hot / "resume" / job / name / slot
    d.mkdir(parents=True, exist_ok=True)
    (d / "tensors.safetensors").write_bytes(payload)
    (d / "state.json").write_bytes(b"{}")
    files = {"tensors.safetensors": sha(payload if consistent else b"other"), "state.json": sha(b"{}")}
    (d / "SLOT.json").write_text(json.dumps({"seq": seq, "job_key": job, "name": name, "fields": {}, "files": files}))


def test_resume_latest_slot_only_slot_json_last(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    hot, dur = roots
    _slot(hot, "own/j1", "stage2", "A", 3, b"old")
    _slot(hot, "own/j1", "stage2", "B", 4, b"new")
    (hot / "resume/own/j1/stage2/stale-abc-seq1").mkdir()
    (hot / "resume/own/j1/stage2/stale-abc-seq1/x").write_bytes(b"stale")
    assert sync.push_report(resume=False).copied == []            # periodic pushes leave resume slots on hot
    sidecars: list[str] = []
    real = atomic.write_sidecar
    monkeypatch.setattr(sync.atomic, "write_sidecar",
                        lambda path, sha_=None: sidecars.append(Path(path).relative_to(dur).as_posix()) or real(path, sha_))
    rep = sync.push_report()
    assert sorted(rep.copied) == ["resume/own/j1/stage2/B/SLOT.json", "resume/own/j1/stage2/B/state.json",
                                  "resume/own/j1/stage2/B/tensors.safetensors"]
    assert sidecars[-1] == "resume/own/j1/stage2/B/SLOT.json"
    assert not (dur / "resume/own/j1/stage2/A").exists() and not (dur / "resume/own/j1/stage2/stale-abc-seq1").exists()
    # a slot whose files do not match its SLOT.json (being rewritten) is skipped this round
    _slot(hot, "own/j1", "stage2", "A", 5, b"newer", consistent=False)
    assert sync.push_report().copied == []
    _slot(hot, "own/j1", "stage2", "A", 5, b"newer")
    assert sync.push_report().copied[-1] == "resume/own/j1/stage2/A/SLOT.json"
    # durable now holds both A (seq 5) and B (seq 4): the older good state survives
    assert (dur / "resume/own/j1/stage2/B/SLOT.json").exists()


def test_real_checkpoint_round_trip(roots: tuple[Path, Path]) -> None:
    import torch

    from kvt.store.checkpoint import Checkpoint

    hot, dur = roots
    ck = Checkpoint("job", {"f": 1}, owner="run0")
    ck.save("stage2", {"w": torch.ones(3)}, {"step": 1})
    ck.save("stage2", {"w": torch.zeros(3)}, {"step": 2})
    sync.push()
    got = Checkpoint("job", {"f": 1}, root=dur / "resume" / "run0" / "job").load("stage2")
    assert got is not None and got[1] == {"step": 2}


def test_probe_failure_raises(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    hot, dur = roots
    monkeypatch.setenv(paths.ENV_DURABLE, str(dur / "missing"))
    put(hot, "maps/p/k/record.json", b"{}")
    with pytest.raises(sync.DurableUnavailable):
        sync.push()
    assert not os.path.exists(dur / "missing")


def test_file_changed_while_streamed_is_pushed_next_round(roots: tuple[Path, Path],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-JSONL file that changes while it is streamed gets no sidecar and no ledger row; the next push redoes it."""
    hot, dur = roots
    f = put(hot, "maps/p/r/map.safetensors", b"a" * 100)
    real = sync.os.pread
    hit = [False]

    def touch(fd: int, n: int, off: int) -> bytes:
        out = real(fd, n, off)
        if not hit[0]:
            hit[0] = True
            os.utime(f, ns=(1, 1))
        return out

    monkeypatch.setattr(sync.os, "pread", touch)
    assert sync.push() == 0 and atomic.read_sidecar(dur / "maps/p/r/map.safetensors") is None
    monkeypatch.setattr(sync.os, "pread", real)
    assert sync.push() == 1 and atomic.read_sidecar(dur / "maps/p/r/map.safetensors") == sha(b"a" * 100)
    assert sync.push() == 0


def test_stage1_moments_stay_hot_by_default(roots: tuple[Path, Path]) -> None:
    """globals [runner] push_stats = false (default): neither the moments file nor its mid-pass resume slots are
    pushed (a 306 GB file pushes for ~40 min over geesefs); its record.json and other resume slots are; a durable copy
    pushed earlier is left alone."""
    from kvt.config.load import load_globals

    hot, dur = roots
    assert load_globals().runner.push_stats is False and sync.push_stats() is False
    put(hot, "stats/p/k/moments.safetensors", b"m" * 10)
    put(hot, "stats/p/k/record.json", b"{}")
    put(dur, "stats/p/old/moments.safetensors", b"o")
    _slot(hot, "k/j", "moments", "A", 1, b"mom")
    _slot(hot, "r/j", "stage2", "A", 1, b"s2")
    rep = sync.push_report()
    assert sorted(rep.copied) == ["resume/r/j/stage2/A/SLOT.json", "resume/r/j/stage2/A/state.json",
                                  "resume/r/j/stage2/A/tensors.safetensors", "stats/p/k/record.json"]
    assert not (dur / "stats/p/k/moments.safetensors").exists() and not (dur / "resume/k").exists()
    assert (dur / "stats/p/old/moments.safetensors").read_bytes() == b"o"


def test_stage1_base_pushed_by_a_plain_push(roots: tuple[Path, Path]) -> None:
    """A periodic / done push (resume=False) still copies stage-1 bases; resume slots wait for resume=True."""
    hot, dur = roots
    put(hot, "resume/o/j/stage1_map.safetensors", b"map")
    put(hot, "resume/o/j/stage1_record.json", b"{}")
    _slot(hot, "o/j", "stage2", "A", 1, b"s2")
    assert sorted(sync.push_report(resume=False).copied) == ["resume/o/j/stage1_map.safetensors",
                                                             "resume/o/j/stage1_record.json"]
    assert (dur / "resume/o/j/stage1_map.safetensors").read_bytes() == b"map"
