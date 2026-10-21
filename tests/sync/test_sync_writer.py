"""The per-pipeline pod claim: claim, reclaim, refuse, manual takeover, heartbeat after a takeover, release, and the
refusal of a second running pipeline that writes an output of this one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvt import paths
from kvt.store import writer
from kvt.store.writer import WriterHeld


@pytest.fixture
def durable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(paths.ENV_DURABLE, str(tmp_path / "durable"))
    monkeypatch.setenv(paths.ENV_HOT, str(tmp_path / "hot"))
    return tmp_path / "durable"


def test_claim_reclaim_refuse_takeover(durable: Path) -> None:
    writer.claim("p1", "pod-a", takeover=False, outputs=["fit:x"])
    c = json.loads((durable / "WRITERS" / "p1.json").read_text())
    assert c["pod"] == "pod-a" and c["pipeline"] == "p1" and c["takeover_of"] is None and c["outputs"] == ["fit:x"]
    assert set(c) == {"pipeline", "pod", "host", "pid", "heartbeat", "takeover_of", "outputs", "released"}
    writer.claim("p1", "pod-a", takeover=False, outputs=["fit:x"])   # same pod: reclaims
    with pytest.raises(WriterHeld, match="pod-a"):
        writer.claim("p1", "pod-b", takeover=False, outputs=["fit:x"])
    writer.heartbeat("p1", "pod-a")
    writer.claim("p1", "pod-b", takeover=True, outputs=["fit:x"])
    c = json.loads((durable / "WRITERS" / "p1.json").read_text())
    assert c["pod"] == "pod-b" and c["takeover_of"] == "pod-a"
    with pytest.raises(WriterHeld, match="pod-b"):
        writer.heartbeat("p1", "pod-a")                                # the old pod learns it lost the pipeline
    writer.heartbeat("p1", "pod-b")
    writer.release("p1", "pod-a")                                      # not its claim: a no-op
    assert not writer.read_claim(paths.writer_path("p1"))["released"]
    writer.release("p1", "pod-b")
    writer.claim("p1", "pod-c", takeover=False, outputs=["fit:x"])   # a released claim is free
    assert not paths.pushable("WRITERS/p1.json")


def test_pipelines_run_together_unless_outputs_overlap(durable: Path) -> None:
    writer.claim("ladder", "pod-a", takeover=False, outputs=["fit:l", "native:shared"])
    writer.claim("mistral", "pod-b", takeover=False, outputs=["fit:m"])          # disjoint: both run
    with pytest.raises(WriterHeld, match="ladder on pod 'pod-a'.*native:shared"):
        writer.claim("task", "pod-c", takeover=False, outputs=["fit:t", "native:shared"])
    assert not paths.writer_path("task").exists()
    writer.release("ladder", "pod-a")
    writer.claim("task", "pod-c", takeover=False, outputs=["fit:t", "native:shared"])   # ladder stopped: free
    with pytest.raises(WriterHeld, match="task"):
        writer.claim("ladder", "pod-a", takeover=False, outputs=["fit:l", "native:shared"])
    writer.claim("ladder", "pod-a", takeover=True, outputs=["fit:l", "native:shared"])  # by hand: overrides


def test_unreadable_claim_needs_takeover(durable: Path) -> None:
    (durable / "WRITERS").mkdir(parents=True)
    (durable / "WRITERS" / "p.json").write_text("{torn")
    (durable / "WRITERS" / "q.json").write_text("{torn")
    with pytest.raises(WriterHeld):
        writer.claim("p", "pod-a", takeover=False, outputs=[])
    writer.claim("p", "pod-a", takeover=True, outputs=[])               # q: unreadable, ignored only by --takeover
    assert writer.read_claim(paths.writer_path("p"))["pod"] == "pod-a"
