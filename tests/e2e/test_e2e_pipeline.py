"""CPU end-to-end gate (phase 3): a tiny GQA pair and a tiny MLA pair through every step body of a real pipeline DAG:
answers (local / mocked OpenRouter) -> stats -> fit (2 docs, 3 stage-2 steps) -> natives -> screen -> score -> plot ->
full (2 shards) -> score -> plot; then a fit killed mid stage 2 resumes to the identical map and the identical final
plot table."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt.evals import benches
from tests.e2e import e2e_util as E


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _tree(tmp: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    from kvt.pipeline.dag import load_context, plan

    monkeypatch.setenv("KVT_HOT", str(tmp / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp / "durable"))
    monkeypatch.setitem(benches.BENCHES, "tinybench", E.FakeBench(name="tinybench", eval_items=E.bench_items()))
    E.fake_openrouter(monkeypatch)
    pipe = E.build_tree(tmp, tiny)
    ctx = load_context(pipe, root=pipe.parent.parent)
    dag = plan(ctx)
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    return pipe, dag


def _numbers(t: dict) -> list:
    return [(g["eval"], [(b["arm"], b["status"], b["have"], b["stat"], b["result_key"]) for b in g["bars"]])
            for g in t["groups"]]


def test_pipeline_end_to_end_and_resume(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import paths
    from kvt.store import checkpoint

    pipe, dag = _tree(tmp_path / "a", tiny, monkeypatch)
    kinds = {k.kind for k in dag.steps}
    assert {"answers", "stats", "fit", "native", "eval", "score", "plot", "weights"} <= kinds
    assert any("shard" in k.name for k in dag.steps), "full evals are sharded over the 2 GPUs"
    logs: list[str] = []
    ran = E.run_all(dag, logs)
    assert ran and E.run_all(dag, logs) == []               # everything done; a second pass runs nothing
    full = {p: E.table(pipe, p) for p in ("tiny-gqa", "tiny-mla")}
    for p, t in full.items():
        assert E.table(pipe, p, "screen")
        bars = [b for g in t["groups"] for b in g["bars"]]
        assert bars and all(b["status"] == "ok" for b in bars), [(b["arm"], b["status"]) for b in bars]
    maps = sorted(paths.hot("maps").glob("*/*/record.json"))
    assert len(maps) == 2

    # kill the GQA fit after its first stage-2 resume save, then resume: same map, same final table
    pipe_b, dag_b = _tree(tmp_path / "b", tiny, monkeypatch)
    logs_b: list[str] = []
    E.run_all(dag_b, logs_b, kinds=("weights", "answers", "stats"))
    real_save, calls = checkpoint.Checkpoint.save, {"n": 0}

    def crashing(self, name, tensors, state):  # noqa: ANN001, ANN202
        real_save(self, name, tensors, state)
        if name == "stage2":
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt("killed mid stage 2")

    fit_key = next(k for k in dag_b.steps if k.kind == "fit" and E.PAIRS["gqa"] in k.name)
    monkeypatch.setattr(checkpoint.Checkpoint, "save", crashing)
    with pytest.raises(KeyboardInterrupt):
        dag_b.steps[fit_key].run(E.step_ctx(logs_b))
    monkeypatch.setattr(checkpoint.Checkpoint, "save", real_save)
    dag_b.steps[fit_key]._body = None
    assert not dag_b.steps[fit_key].done()
    E.run_all(dag_b, logs_b)
    assert any("restored" in s or "resum" in s for s in logs_b), logs_b[-20:]
    digests = {r.parent.parent.name: r.read_text() for r in maps}
    maps_b = sorted(paths.hot("maps").glob("*/*/record.json"))
    assert [m.parent.name for m in maps_b] == [m.parent.name for m in maps]    # same run keys
    import json

    assert [json.loads(m.read_text())["digest"] for m in maps_b] == \
        [json.loads(m.read_text())["digest"] for m in maps], digests.keys()
    for p in full:
        assert _numbers(E.table(pipe_b, p)) == _numbers(full[p])
