"""Round-2 iteration loop (CPU): what a ``kvt run`` after a recipe edit resolves once instead of per node or per run.

* the hot doc-set cache returns exactly the selection (ids, families, split, sha), is a miss when the pool changes,
  and a new plan context reads it without encoding the pool;
* ``fit_inputs`` and the eval items are resolved once per plan context: the runner's reconcile over every node
  selects each doc set once and loads each eval's items once;
* ``nodes`` (``kvt step``) builds the same DAG as ``plan`` (``kvt run``) without its config checks;
* stage 1 is owned by a key without stage-2 fields: a fit that changes only the stage-2 lr restores the sibling's
  base, and its map equals a fit of that recipe from scratch;
* the runner launches a dependent as soon as its dependency's process exits, not at the next tick;
* ready eval nodes of one arm that no GPU takes now run in one process after its own node, each marked done as it
  finishes (its dependents start before the process ends); a failed one is retried alone; a restarted runner adopts
  the whole process.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch

from kvt.evals import benches
from tests.e2e import e2e_util as E

GQA = E.PAIRS["gqa"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _tree(root: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    """The e2e tree under ``root`` with a second GQA map that changes only the stage-2 lr, and a third that changes
    the stage-1 band."""
    from kvt.pipeline.dag import load_context

    monkeypatch.setenv("KVT_HOT", str(root / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(root / "durable"))
    monkeypatch.setitem(benches.BENCHES, "tinybench", E.FakeBench(name="tinybench", eval_items=E.bench_items()))
    E.fake_openrouter(monkeypatch)
    pipe = E.build_tree(root, tiny)
    recipes = pipe.parent.parent / "recipes.toml"
    extra = {"kvl_lr": {"stage2.optim.lr": 0.003}, "kvl_nu": {"stage1.nu": 1}}
    recipes.write_text(recipes.read_text() + "".join(
        f'\n[maps.{m}]\npreset = "kvlingo"\nevals = "selection"\noverride = {E._toml_value({**E.MAP_OVERRIDE, **o})}\n'
        for m, o in extra.items()))
    pipe.write_text(pipe.read_text().replace('maps = ["kvl"]', 'maps = ["kvl", "kvl_lr", "kvl_nu"]', 1))
    return pipe, load_context(pipe, root=pipe.parent.parent)


def _docs_args(ctx, pair: str = GQA):  # noqa: ANN001, ANN202
    p = ctx.pairs[pair]
    src, tgt = ctx.models[p.source], ctx.models[p.receiver]
    return p.maps["kvl"].method.stage1.docs, src, tgt, ctx.tokenizer(tgt.name)


def _count(monkeypatch: pytest.MonkeyPatch, module: object, name: str) -> list[int]:
    calls: list[int] = []
    real = getattr(module, name)

    def counted(*a, **k):  # noqa: ANN002, ANN003, ANN202
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_doc_set_cache_equals_selection(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import paths
    from kvt.data import corpora
    from kvt.fit import doc_set
    from kvt.pipeline.dag import load_context
    from tests.data.g_data_util import POOL_PROV, write_pin

    pipe, ctx = _tree(tmp_path, tiny, monkeypatch)
    cfg, src, tgt, tok = _docs_args(ctx)
    want = corpora.stage1_docs(cfg, src, tgt, tok, ctx.rules.docs)
    assert doc_set(ctx, cfg, src, tgt, tok) == want                     # miss: selects and writes the file
    assert len(list(paths.tokcache_dir().glob("docset-*.npz"))) == 1
    calls = _count(monkeypatch, corpora, "stage1_docs")
    ctx2 = load_context(pipe, root=pipe.parent.parent)                  # a new process
    got = doc_set(ctx2, *_docs_args(ctx2))
    assert got == want and calls == []                                  # the hot file, no encoding
    assert got.train == want.train and got.select == want.select and got.sha == want.sha
    assert [d.family for d in got.train] == [d.family for d in want.train]
    write_pin(paths.hot_root(), "tiny-pool", [{"id": f"p{i}", "family": "web", "text": E._ids(60, 50 + i)}
                                             for i in range(6)], provenance=POOL_PROV)
    ctx3 = load_context(pipe, root=pipe.parent.parent)
    changed = doc_set(ctx3, *_docs_args(ctx3))
    assert calls == [1] and changed.sha != want.sha                    # another pool is another key
    assert changed == corpora.stage1_docs(*_docs_args(ctx3)[:3], ctx3.tokenizer(tgt.name), ctx3.rules.docs)


def test_reconcile_resolves_each_input_once(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.data import corpora
    from kvt.fit import fit_inputs
    from kvt.pipeline.dag import nodes, plan

    _, ctx = _tree(tmp_path, tiny, monkeypatch)
    selects = _count(monkeypatch, corpora, "stage1_docs")
    bench = benches.BENCHES["tinybench"]
    loads = _count(monkeypatch, bench, "items")
    dag = plan(ctx)
    bare = nodes(ctx)
    assert {str(k): n.digest for k, n in bare.steps.items()} == {str(k): n.digest for k, n in dag.steps.items()}
    assert {str(k): n.deps for k, n in bare.steps.items()} == {str(k): n.deps for k, n in dag.steps.items()}
    for n in dag.steps.values():          # the runner's reconcile: every node's done() in one context
        n.done()
        n.outputs()
    assert len(selects) == 2                                            # one doc set per pair (kvl_nu shares it)
    item_sets = {(n.spec.args["eval"], n.spec.args.get("items", "eval")) for n in dag.steps.values()
                 if n.key.kind in ("eval", "native", "score")}
    assert 0 < len(loads) <= len(item_sets)
    assert fit_inputs(ctx, GQA, "kvl") is fit_inputs(ctx, GQA, "kvl")


class _NoStop:
    @staticmethod
    def requested() -> str:
        return "none"


def _fit(ctx, name: str, logs: list[str]) -> torch.Tensor:  # noqa: ANN001
    from kvt import paths
    from kvt.fit import fit, fit_inputs
    from kvt.maps.artifact import SlotMap

    rkey = fit(fit_inputs(ctx, GQA, name), speed=E.SPEED, stop=_NoStop(), log=logs.append, devices=("cpu",))
    m = SlotMap.load(paths.hot(paths.map_file_rel(GQA, rkey)))
    return torch.cat([t.flatten() for lm in m.layers for t in lm.tensors().values()])


def test_stage2_knob_reuses_stage1(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.fit import fit_inputs
    from kvt.pipeline.dag import plan

    _, ctx = _tree(tmp_path / "a", tiny, monkeypatch)
    fa, fb, fnu = (fit_inputs(ctx, GQA, m) for m in ("kvl", "kvl_lr", "kvl_nu"))
    assert fa.stage1_key == fb.stage1_key and fa.run_key != fb.run_key
    assert fnu.stage1_key != fa.stage1_key and fnu.stats_key == fa.stats_key
    E.run_all(plan(ctx), [], kinds=("weights", "answers", "stats"))
    logs: list[str] = []
    _fit(ctx, "kvl", logs)
    assert not any("stage 1 restored" in s for s in logs)
    logs.clear()
    reused = _fit(ctx, "kvl_lr", logs)
    assert any("stage 1 restored" in s for s in logs), logs

    _, ctx_b = _tree(tmp_path / "b", tiny, monkeypatch)                  # the lr recipe alone, from scratch
    E.run_all(plan(ctx_b), [], kinds=("weights", "answers", "stats"))
    logs.clear()
    scratch = _fit(ctx_b, "kvl_lr", logs)
    assert not any("stage 1 restored" in s for s in logs)
    torch.testing.assert_close(reused, scratch, rtol=1e-5, atol=1e-6)


def _native_rows(ctx, dag, keys: list) -> list[dict]:  # noqa: ANN001
    from kvt.store.rowlog import read_with_shards

    out = []
    for k in keys:
        n = dag.steps[k]
        n._body = None
        _, rows = read_with_shards(n.body().base())
        out.append({rid: {f: v for f, v in r.items() if f != "served"} for rid, r in rows.items()})
    return out


def test_batched_step_process_writes_the_same_rows(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two native evals of one model (choice, generate) in one ``kvt step`` process (the runner gave it the second)
    load the model once and write the rows two separate processes write."""
    import os

    from kvt.models import registry
    from kvt.pipeline import steps
    from kvt.pipeline.dag import plan
    from kvt.pipeline.ledger import Ledger

    def natives(ctx):  # noqa: ANN001, ANN202
        dag = plan(ctx)
        recv = ctx.pairs[GQA].receiver
        got = sorted((k for k, n in dag.steps.items() if k.kind == "native" and n.phase == "screen"
                      and n.spec.args["model"] == recv and n.spec.args["arm"] == "native"), key=str)
        assert len(got) == 2
        return dag, got

    loads = _count(monkeypatch, registry, "load")
    pipe, ctx = _tree(tmp_path / "a", tiny, monkeypatch)
    dag, keys = natives(ctx)
    led = Ledger()
    led.mark(keys[1], "running", pid=os.getpid(), attempt=1)          # what the runner does for a batch member
    assert steps.run_step(pipe, str(keys[0]), from_runner=True) == 0
    assert len(loads) == 1 and all(led.row(k)["status"] == "done" for k in keys)
    batched = _native_rows(ctx, dag, keys)

    loads.clear()
    pipe_b, ctx_b = _tree(tmp_path / "b", tiny, monkeypatch)
    dag_b, keys_b = natives(ctx_b)
    for k in keys_b:
        assert steps.run_step(pipe_b, str(k), from_runner=True) == 0
    assert len(loads) == 2
    alone = _native_rows(ctx_b, dag_b, keys_b)
    assert [k.name for k in keys] == [k.name for k in keys_b]
    assert batched == alone and all(batched)


def _runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: dict, gpus: int = 1, tick_s: float = 0.02):  # noqa: ANN202
    from kvt import paths
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import Runner
    from kvt.pipeline.scheduler import Scheduler
    from tests.pipeline import test_pipeline_runner as T

    monkeypatch.setenv(paths.ENV_POD, "pod-t")
    monkeypatch.setenv("PYTHONPATH", str(T.REPO))
    spec = tmp_path / "spec"
    spec.mkdir(exist_ok=True)
    led = Ledger(tmp_path / "ledger.sqlite")
    dag, keys = T.make_dag(spec, steps, led)
    p = T.pipe(gpus)

    def make() -> Runner:
        return Runner(dag, pipeline=p, rules=T.RULES, ledger=led, scheduler=Scheduler(p.gpus), tick_s=tick_s,
                      command=lambda k: [sys.executable, str(T.FAKE), "step", str(k), str(spec)], cwd=T.REPO)

    return make, led, keys, spec


def test_runner_launches_dependent_on_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.pipeline.runner import EXIT_OK

    make, *_ = _runner(tmp_path, monkeypatch, {"a": {"sleep": 0.2}, "b": {"sleep": 0.2, "deps": ["a"]},
                                               "c": {"sleep": 0.2, "deps": ["b"]}}, tick_s=30.0)
    r = make()
    r.start()
    t0 = time.monotonic()
    assert r.loop(final_push=False) == EXIT_OK
    assert time.monotonic() - t0 < 20.0                                 # 3 chained steps, not 3 ticks of 30 s


def test_runner_batches_one_arm_in_one_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.pipeline.runner import EXIT_OK
    from tests.pipeline import test_pipeline_runner as T

    steps = {f"e{i}": {"gpus": 1, "sleep": 0.3} for i in range(4)}
    steps["e2"]["plan"] = ["crash", "ok"]                               # fails in the batch, retried alone
    steps["s1"] = {"kind": "score", "deps": ["e1"], "sleep": 0.0}
    steps["fit"] = {"kind": "fit", "gpus": 1, "sleep": 0.0}             # never shares a process
    make, led, keys, spec = _runner(tmp_path, monkeypatch, steps)
    assert T.drive(make()) == EXIT_OK
    rs = {r["key"]: r for r in T.runs(spec)}
    evals = [str(keys[f"e{i}"]) for i in range(4)]
    first = [r for r in T.runs(spec) if r["key"] in evals and r["launch"] == 1]
    assert len({r["pid"] for r in first}) == 1 and len(first) == 3    # e0, e1, e3 in one process; e2 crashed there
    assert rs[evals[2]]["launch"] == 2 and rs[evals[2]]["pid"] != first[0]["pid"]
    assert rs[str(keys["fit"])]["pid"] not in {r["pid"] for r in first}
    last = max(r["t1"] for r in first)
    assert rs[str(keys["s1"])]["t0"] < last                             # the score did not wait for the batch
    assert all(led.row(k)["status"] == "done" for k in keys.values())


def test_batches_spread_over_the_pod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """8 ready evals of one arm, 4 GPUs of which 3 look busy (a step just exited): one process takes 2, the rest wait."""
    steps = {f"e{i}": {"gpus": 1, "sleep": 0.3} for i in range(8)}
    make, *_ = _runner(tmp_path, monkeypatch, steps, gpus=4)
    r = make()
    r.start()
    r.sched.foreign = {1, 2, 3}
    r.tick()
    assert len(r.children) == 1 and len(next(iter(r.children.values())).batch) == 1


def test_batch_oom_scales_only_that_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.pipeline.runner import EXIT_OK
    from tests.pipeline import test_pipeline_runner as T

    steps = {f"e{i}": {"gpus": 1, "sleep": 0.2} for i in range(3)}
    steps["e1"]["plan"] = ["oom", "ok"]                                 # one batch process: e1 OOMs, e2 crashes
    steps["e2"]["plan"] = ["crash", "ok"]
    make, led, keys, _ = _runner(tmp_path, monkeypatch, steps)
    assert T.drive(make()) == EXIT_OK
    halved = {n for n, k in keys.items() if any("mem_scale" in e["detail"] for e in led.events(k))}
    assert halved == {"e1"}


def test_restarted_runner_adopts_a_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.pipeline.runner import EXIT_OK

    make, led, keys, spec = _runner(tmp_path, monkeypatch, {f"e{i}": {"gpus": 1, "sleep": 0.6} for i in range(3)})
    a = make()
    a.start()
    a.tick()                                                            # launches e0 with e1, e2 in its process
    assert len(a.children) == 1 and len(next(iter(a.children.values())).batch) == 2
    b = make()                                                          # runner a dies; b takes over the ledger
    b.start()
    assert len(b.children) == 1 and len(next(iter(b.children.values())).batch) == 2
    t0 = time.time()
    while b.tick():
        assert time.time() - t0 < 60
        time.sleep(0.02)
    assert b.exit_code() == EXIT_OK
    from tests.pipeline import test_pipeline_runner as T

    assert len(T.runs(spec)) == 3 and len({r["pid"] for r in T.runs(spec)}) == 1


def test_perf_loop_stage(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.config import load
    from kvt.perf import loop

    pipe, _ = _tree(tmp_path, tiny, monkeypatch)
    monkeypatch.setattr(load, "config_root", lambda: pipe.parent.parent)
    got = loop(GQA, "kvl")
    assert got["pipeline"] == pipe.stem and 0 < got["done"] < got["steps"]       # only the weights are there
    assert {"plan_s", "nodes_s", "fit_inputs_first_s", "select_docs_uncached_s", "fit_inputs_new_process_s",
            "fit_inputs_memo_s", "reconcile_s"} <= set(got)
