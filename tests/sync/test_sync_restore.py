"""Restore: only what is asked, sidecar-verified, skip when the sha matches, keep hot files that extend durable,
displace (never delete) differing hot files, SLOT.json last, never durable -> durable, no re-push afterwards."""

from __future__ import annotations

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


def durable(dur: Path, rel: str, data: bytes, *, sidecar: bool = True) -> Path:
    p = dur / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    if sidecar:
        atomic.write_sidecar(p)
    return p


def test_restore_only_requested_and_verified(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    durable(dur, "maps/p/k/record.json", b"rec")
    durable(dur, "maps/p/k/map.safetensors", b"map")
    durable(dur, "maps/p/other/record.json", b"x")
    durable(dur, "results/e/native/m/r.jsonl", b"torn", sidecar=False)
    rep = sync.restore_report(["maps/p/k", "results/e"])
    assert sorted(rep.copied) == ["maps/p/k/map.safetensors", "maps/p/k/record.json"]
    assert rep.refused and rep.refused[0][0] == "results/e/native/m/r.jsonl"
    assert (hot / "maps/p/k/record.json").read_bytes() == b"rec"
    assert not (hot / "maps/p/other").exists() and not (hot / "maps/p/k/record.json.sha256").exists()
    assert sync.push() == 0                     # recorded in the push ledger: nothing goes back up


def test_skip_when_sha_matches_and_keep_extending_hot(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    durable(dur, "results/e/native/m/r.jsonl", b"row1\n")
    (hot / "results/e/native/m").mkdir(parents=True)
    (hot / "results/e/native/m/r.jsonl").write_bytes(b"row1\n")
    rep = sync.restore_report(["results"])
    assert rep.copied == [] and rep.skipped == 1
    (hot / "results/e/native/m/r.jsonl").write_bytes(b"row1\nrow2\n")      # hot is ahead of durable
    assert sync.restore_report(["results"]).copied == []
    assert (hot / "results/e/native/m/r.jsonl").read_bytes() == b"row1\nrow2\n"


def test_differing_hot_file_is_displaced_not_deleted(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    durable(dur, "maps/p/k/record.json", b"durable")
    (hot / "maps/p/k").mkdir(parents=True)
    (hot / "maps/p/k/record.json").write_bytes(b"local edit")
    assert sync.restore_report(["maps"]).copied == ["maps/p/k/record.json"]
    assert (hot / "maps/p/k/record.json").read_bytes() == b"durable"
    kept = list(paths.restore_displaced_dir().rglob("record.json.*"))
    assert len(kept) == 1 and kept[0].read_bytes() == b"local edit"


def test_corrupt_durable_file_is_not_restored(roots: tuple[Path, Path]) -> None:
    hot, dur = roots
    p = durable(dur, "maps/p/k/record.json", b"good")
    p.write_bytes(b"bad!")
    rep = sync.restore_report(["maps"])
    assert rep.copied == [] and "does not match its sidecar" in rep.refused[0][1]
    assert not (hot / "maps/p/k/record.json").exists()


def test_slot_json_restored_last() -> None:
    rels = ["resume/j/stage2/A/SLOT.json", "resume/j/stage2/A/state.json", "resume/j/stage2/A/tensors.safetensors"]
    order = sorted(rels, key=lambda r: (str(Path(r).parent), Path(r).name == "SLOT.json", r))
    assert order[-1].endswith("SLOT.json")


def test_slot_order_in_restore(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    hot, dur = roots
    for f in ("SLOT.json", "state.json", "tensors.safetensors"):
        durable(dur, f"resume/j/stage2/A/{f}", f.encode())
    seen: list[str] = []
    real = sync._copy_verified

    def spy(src: Path, dest: Path, want: str) -> bool:
        seen.append(dest.name)
        return real(src, dest, want)

    monkeypatch.setattr(sync, "_copy_verified", spy)
    sync.restore(["resume/j"])
    assert seen[-1] == "SLOT.json" and len(seen) == 3


def test_never_durable_to_durable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_DURABLE, str(tmp_path / "vol"))
    monkeypatch.setenv(paths.ENV_HOT, str(tmp_path / "vol" / "hot"))
    (tmp_path / "vol" / "hot").mkdir(parents=True)
    with pytest.raises(ValueError, match="durable -> hot only"):
        sync.restore(["maps"])


def test_restore_pipeline_scope(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """data/ first (bodies read the data pins to name their inputs), then runs/<p>/ + every node's inputs and outputs,
    then resume state only of the nodes not done after that."""
    from kvt.pipeline.base import Resources, StepKey
    from kvt.pipeline.dag import Dag, Node, StepSpec
    from kvt.pipeline.runner import restore_pipeline

    hot, dur = roots
    monkeypatch.setattr(sync, "probe", lambda: None)

    class Body:
        def __init__(self, out: str, resume: str) -> None:
            self.out, self.resume = out, resume

        def outputs(self) -> tuple[str, ...]:
            return (self.out,)

        def inputs(self) -> tuple[str, ...]:
            if not (hot / "data/pin/MANIFEST.json").is_file():   # like read_pin on a fresh pod
                raise FileNotFoundError("data/pin/MANIFEST.json")
            return ()

        def resume_rels(self) -> tuple[str, ...]:
            return (self.resume,)

        def done(self) -> bool:
            return (hot / self.out).exists()

    for rel in ("data/pin/MANIFEST.json", "runs/p/plan.json", "maps/p/a/record.json", "resume/a/j/stage2/A/SLOT.json",
                "resume/b/j/stage2/A/SLOT.json", "other/x"):
        durable(dur, rel, b"x")
    nodes = {}
    for name in ("a", "b"):
        k = StepKey("fit", f"p/{name}")
        nodes[k] = Node(key=k, deps=(), phase=None, res=Resources(0, 1, 1.0), label=name,
                        spec=StepSpec(kind="fit", phase=None, out=name, extent={}, args={}),
                        _body=Body(f"maps/p/{name}/record.json", f"resume/{name}"))   # type: ignore[arg-type]
    rep = restore_pipeline(Dag(steps=nodes, pipeline="p"))
    assert sorted(rep.copied) == ["data/pin/MANIFEST.json", "maps/p/a/record.json", "resume/b/j/stage2/A/SLOT.json",
                                  "runs/p/plan.json"]


def test_restore_skips_durable_moments_unless_push_stats(roots: tuple[Path, Path],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """With push_stats off a restore copies a stats dir's record.json but not its moments (nor a moments resume
    slot): the stats node is then not done (no hot moments), so it recaptures when a fit still needs it and is
    skipped otherwise. Durable is never touched. With push_stats on, the moments come back."""
    hot, dur = roots
    for rel in ("stats/p/k/moments.safetensors", "stats/p/k/record.json", "resume/k/j/moments/A/SLOT.json"):
        durable(dur, rel, b"x")
    rep = sync.restore_report(["stats/p/k", "resume/k/j"])
    assert rep.copied == ["stats/p/k/record.json"] and not rep.refused
    assert not (hot / "stats/p/k/moments.safetensors").exists() and not (hot / "resume").exists()
    assert (dur / "stats/p/k/moments.safetensors").is_file()
    monkeypatch.setattr(sync, "push_stats", lambda: True)
    rep = sync.restore_report(["stats/p/k", "resume/k/j"])
    assert sorted(rep.copied) == ["resume/k/j/moments/A/SLOT.json", "stats/p/k/moments.safetensors"]
