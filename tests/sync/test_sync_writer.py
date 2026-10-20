"""The one-active-pod WRITER claim: claim, reclaim, refuse, manual takeover, heartbeat after a takeover."""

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
    writer.claim("p1", "pod-a", takeover=False)
    c = json.loads((durable / "WRITER").read_text())
    assert c["pod"] == "pod-a" and c["pipeline"] == "p1" and c["takeover_of"] is None
    assert set(c) == {"pipeline", "pod", "host", "pid", "heartbeat", "takeover_of"}
    writer.claim("p2", "pod-a", takeover=False)                 # same pod: reclaims (new pipeline)
    with pytest.raises(WriterHeld, match="pod-a"):
        writer.claim("p3", "pod-b", takeover=False)
    writer.heartbeat("pod-a")
    writer.claim("p3", "pod-b", takeover=True)
    c = json.loads((durable / "WRITER").read_text())
    assert c["pod"] == "pod-b" and c["takeover_of"] == "pod-a"
    with pytest.raises(WriterHeld, match="pod-b"):
        writer.heartbeat("pod-a")                                # the old pod learns it lost the tree
    writer.heartbeat("pod-b")


def test_unreadable_claim_needs_takeover(durable: Path) -> None:
    durable.mkdir(parents=True)
    (durable / "WRITER").write_text("{torn")
    with pytest.raises(WriterHeld):
        writer.claim("p", "pod-a", takeover=False)
    writer.claim("p", "pod-a", takeover=True)
    assert writer.read_claim()["pod"] == "pod-a"
    assert not paths.pushable("WRITER")
