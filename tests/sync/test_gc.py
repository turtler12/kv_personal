"""Hot cache cleanup: ``release_hot`` after a node is done and ``kvt gc``."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt import paths
from kvt.store import gc


@pytest.fixture
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "hot"
    h.mkdir()
    monkeypatch.setenv(paths.ENV_HOT, str(h))
    monkeypatch.setenv(paths.ENV_DURABLE, str(tmp_path / "durable"))
    return h


def put(p: Path, n: int = 10) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * n)
    return p


def test_release_hot_keeps_what_a_pending_node_shares(hot: Path) -> None:
    from kvt.pipeline.base import Resources, StepKey
    from kvt.pipeline.dag import Dag, Node, StepSpec
    from kvt.pipeline.runner import release_hot

    class Body:
        def __init__(self, resume: tuple[str, ...]) -> None:
            self.resume = resume

        def resume_rels(self) -> tuple[str, ...]:
            return self.resume

    a, b = StepKey("fit", "p/a"), StepKey("control", "p/b")
    dag = Dag(steps={k: Node(key=k, deps=(), phase=None, res=Resources(0, 1, 1.0), label=k.name,
                             spec=StepSpec(kind=k.kind, phase=None, out=k.name, extent={}, args={}),
                             _body=Body(r))  # type: ignore[arg-type]
                     for k, r in ((a, ("resume/s/m", "resume/s/shared")), (b, ("resume/s/shared",)))}, pipeline="p")
    for r in ("resume/s/m", "resume/s/shared"):
        put(hot / r / "moments/A/x")
    gone = release_hot(dag, a, {a: "done", b: "running"})
    assert gone == [hot / "resume/s/m"] and (hot / "resume/s/shared").is_dir()
    assert release_hot(dag, b, {a: "done", b: "done"}) == [hot / "resume/s/shared"]
    st = StepKey("stats", "p/s")
    dag.steps[st] = Node(key=st, deps=(), phase=None, res=Resources(0, 1, 1.0), label="s",
                         spec=StepSpec(kind="stats", phase=None, out="s", extent={}, args={}),
                         _body=Body(("resume/s/m2",)))  # type: ignore[arg-type]
    put(hot / "resume/s/m2/moments/A/x")
    assert release_hot(dag, st, {a: "done", b: "done", st: "done"}) == []   # a stats node drops only its moments unit
    put(hot / "resume/s/m/stage1_map.safetensors")
    put(hot / "resume/s/m/stage2/A/x")
    assert release_hot(dag, a, {a: "done", b: "done"}) == [hot / "resume/s/m"]
    assert sorted(p.name for p in (hot / "resume/s/m").iterdir()) == ["stage1_map.safetensors"]   # the base stays


def test_gc_removes_unused_caches_only(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hh = hot / "_hot"
    put(hh / "slots/m/e.safetensors", 1 << 20)
    put(hh / "teacher/r1/t.safetensors")
    put(hh / "teacher/r2/t.safetensors")
    put(hot / "resume/o/used/stage2/A/x")
    put(hot / "resume/o/old/stage2/A/x")
    put(hot / "stats/p/k1/moments.safetensors")
    put(hot / "stats/p/k2/moments.safetensors")
    put(hot / "stats/p/k2/record.json")
    put(hot / "maps/p/k/map.safetensors")
    monkeypatch.setattr(gc, "pending_uses", lambda plans, gpus=None: ({"resume/o/used"}, {"stats/p/k1"}, {"r1"}))
    lines: list[str] = []
    assert gc.gc([], dry_run=True, log=lines.append) > 0 and (hh / "slots").is_dir()
    gc.gc([], dry_run=False, log=lines.append)
    left = sorted(p.relative_to(hot).as_posix() for p in hot.rglob("*") if p.is_file())
    assert left == ["_hot/teacher/r1/t.safetensors", "maps/p/k/map.safetensors", "resume/o/used/stage2/A/x",
                    "stats/p/k1/moments.safetensors", "stats/p/k2/record.json"]
    assert lines[-1].startswith("gc: freed")


def test_gc_keeps_everything_when_a_plan_fails(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    put(hot / "resume/o/old/stage2/A/x")
    put(hot / "_hot/teacher/r1/t.safetensors")

    def boom(plans: object, gpus: object = None) -> None:
        raise RuntimeError("no tokenizer")

    monkeypatch.setattr(gc, "pending_uses", boom)
    assert gc.candidates([], log=lambda s: None) == []
