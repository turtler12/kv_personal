"""Generate / traces mode through ``run_loaded`` with a scripted generator: first pass + out-of-budget retry (budget,
salt), loops never retried, row fields, retry merge, resume, shards, task-split ids, the OpenRouter pin."""

from __future__ import annotations

import pytest
from h_evals_util import ChatTok, FakeBench, Scripted, item, make_spec, rules_with

from kvt.config.schema import BackendId, OpenRouterEndpoint, SpeedConfig
from kvt.engine.base import item_seed
from kvt.evals import benches
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.generate import merge_retry, retry_budget, shard_items
from kvt.evals.run import Loaded, run_loaded
from kvt.store.rowlog import read_rowlog, read_with_shards, shard_paths
from tests.fakes.fake_adapter import FakeConfig, fake_spec

MODEL = fake_spec(FakeConfig())
TOK = ChatTok(61)
ARM = ArmId(kind="native", label="native:receiver", model=MODEL.name, backend=BackendId(kind="hf"))
LOOP = [7, 8, 9, 10] * 6          # one 4-token block repeated: is_looping
RULES = rules_with(context_cap=200)
THINK, CLOSE = 59, 60             # ChatTok's reasoning marker ids


def endpoint() -> OpenRouterEndpoint:
    return OpenRouterEndpoint(name="ep", model=MODEL.name, slug="x/y", provider="p", quantization="fp8", reasoning={},
                              effort="high", thinking_modes=("on", "off"), reasoning_returned="full", rpm=10, workers=1)


def script(req):  # noqa: ANN001, ANN201
    """it1 runs out of budget on the first pass; it2 loops; everyone else answers B."""
    i = req.row_id.split("|")[0]
    if req.row_id == "it1|first":
        return list(range(100, 100 + req.max_new)), "thinking forever", "length"
    if i == "it2":
        return LOOP, "loop", "length"
    return [THINK, 11, 12, CLOSE, 13, 2], "<think>\nhm\n</think>\n\nAnswer: B<|im_end|>", "stop"


@pytest.fixture
def bench(monkeypatch):
    b = FakeBench(name="fakebench", task="fake",
                  eval_items=[item(i, doc=f"d{i % 2}") for i in range(6)],
                  tasks={"task_train": [item(10 + i) for i in range(3)], "task_val": [item(20)]})
    monkeypatch.setitem(benches.BENCHES, "fakebench", b)
    return b


def run(spec, gen, *, n=6, items="eval", shard=None, n_shards=1, arm=ARM):  # noqa: ANN001, ANN201
    loaded = Loaded(model=MODEL, tok=TOK, generator=gen)
    return run_loaded(spec, arm, loaded, models={MODEL.name: MODEL}, n=n, items=items, shard=shard, n_shards=n_shards,
                      speed=SpeedConfig(), rules=RULES, code_commit="abc")


def rows_of(path):  # noqa: ANN001, ANN201
    _, rows = read_with_shards(path)
    return {rid: ResultRow.from_json(r) for rid, r in rows.items()}


def test_first_pass_retry_and_rows(roots, bench):
    spec = make_spec()
    gen = Scripted(script)
    path = run(spec, gen)
    rows = rows_of(path)
    assert sorted(rows) == sorted([f"it{i}|first" for i in range(6)] + ["it1|retry"])
    retry = [r for r in gen.calls if r.row_id.endswith("|retry")]
    assert len(retry) == 1                                             # the loop (it2) is not retried
    r = retry[0]
    assert r.max_new == retry_budget(spec, len(r.prompt_ids), RULES) == 48      # never clipped (kvt.evals.lengths)
    assert r.seed == item_seed(0, "it1", "retry_of_max_new=16")
    first = next(c for c in gen.calls if c.row_id == "it0|first")
    assert first.seed == item_seed(0, "it0", "") and first.max_new == 16 and first.thinking
    assert first.stop_loops and first.prefix is not None and first.prefix.length > 0
    assert first.sampling == MODEL.sampling.think
    ok = rows["it0|first"]
    assert (ok.pred, ok.correct, ok.finish, ok.looped, ok.think_closed) == ("B", True, "stop", False, True)
    assert ok.think_tokens == 3 and ok.gen_ids is None and ok.sampler
    assert rows["it2|first"].looped and rows["it2|first"].correct is False
    oob = rows["it1|first"]
    assert (oob.finish, oob.looped, oob.pred, oob.think_closed, oob.think_tokens) == ("length", False, None, False, 16)
    merged = merge_retry(rows)
    assert merged["it1"].pass_ == "retry" and merged["it0"].pass_ == "first" and len(merged) == 6
    header, _ = read_rowlog(path)
    assert header["result_key"] == path.stem and header["code_commit"] == "abc" and header["served_pin"] is None
    assert header["globals"]["evals"]["context_cap"] == 200 and "loop" in header["globals"]


def test_resume_and_growing_n(roots, bench):
    spec = make_spec()
    run(spec, Scripted(script), n=3)
    again = Scripted(script)
    run(spec, again, n=3)
    assert again.calls == []
    more = Scripted(script)
    path = run(spec, more, n=6)
    assert sorted(c.row_id for c in more.calls) == ["it3|first", "it4|first", "it5|first"]
    assert len(rows_of(path)) == 7


def test_shards_union_and_no_redo(roots, bench):
    spec = make_spec()
    parts = shard_items(bench.eval_items, 2)
    assert sorted(it.id for p in parts for it in p) == sorted(it.id for it in bench.eval_items)
    assert all(len({it.context for it in p}) == 1 for p in parts)       # a document stays in one shard
    for s in range(2):
        path = run(spec, Scripted(script), shard=s, n_shards=2)
    assert len(shard_paths(path)) == 2 and not path.exists()
    assert len(rows_of(path)) == 7
    whole = Scripted(script)
    run(spec, whole)
    assert whole.calls == []
    with pytest.raises(ValueError, match="bad shard"):
        run(spec, Scripted(script), shard=2, n_shards=2)


def test_traces_keep_ids_no_retry(roots, bench):
    spec = make_spec(dataset="fake", mode="traces", budget_retry=None, scorer=None, budget_first=16)
    gen = Scripted(script)
    path = run(spec, gen, n=3, items="task_train")
    rows = rows_of(path)
    assert sorted(rows) == ["it10|first", "it11|first", "it12|first"]
    assert all(r.gen_ids == (THINK, 11, 12, CLOSE, 13, 2) for r in rows.values())
    assert all(not c.row_id.endswith("retry") for c in gen.calls)
    with pytest.raises(ValueError, match="task_train"):
        run(spec, Scripted(script), n=1, items="eval")
    ep = endpoint()
    remote = ArmId(kind="native", label="native:receiver", model=MODEL.name,
                   backend=BackendId(kind="openrouter", endpoint=ep))
    with pytest.raises(ValueError, match="locally"):
        run(spec, Scripted(script), n=1, items="task_train", arm=remote)


def test_explicit_retry_override_keeps_key_and_only_retries_selected(roots, bench):
    from kvt.evals.run import EvalWork, run_works

    spec = make_spec(budget_first=16, budget_retry=None)
    path = run(spec, Scripted(script), n=3)
    before_header, before_rows = read_with_shards(path)
    assert sorted(before_rows) == ["it0|first", "it1|first", "it2|first"]

    gen = Scripted(script)
    [again] = run_works(
        [EvalWork(spec, "eval", 3, ids=("it1", "it2"), retry_max_new=32, retry_ids=("it1",))],
        ARM, Loaded(model=MODEL, tok=TOK, generator=gen), models={MODEL.name: MODEL},
        speed=SpeedConfig(), rules=RULES, code_commit="abc",
    )
    after_header, after_rows = read_with_shards(again)
    assert again == path and before_header["result_key"] == after_header["result_key"] == path.stem
    assert after_header["protocol"]["budget_retry"] is None
    assert [c.row_id for c in gen.calls] == ["it1|retry"]
    assert gen.calls[0].max_new == 32
    assert gen.calls[0].seed == item_seed(0, "it1", "retry_of_max_new=16")
    assert after_rows["it1|retry"]["max_new"] == 32


def test_generate_on_task_items_keeps_ids(roots, bench):
    rows = rows_of(run(make_spec(), Scripted(script), n=1, items="task_val"))
    assert rows["it20|first"].gen_ids == (THINK, 11, 12, CLOSE, 13, 2)


def test_openrouter_header_pin_and_no_prefix(roots, bench):
    ep = endpoint()
    arm = ArmId(kind="native", label="native:receiver", model=MODEL.name, backend=BackendId(kind="openrouter",
                                                                                            endpoint=ep))
    served = {"slug": "x/y-2026", "provider": "p", "quantization": "fp8"}
    gen = Scripted(script, served=served)
    path = run(make_spec(), gen, n=2, arm=arm)
    header, rows = read_rowlog(path)
    assert header["served_pin"] == served
    assert all(c.prefix is None and c.messages[0]["role"] == "user" for c in gen.calls)
    assert {r["sampler"] for r in rows.values()} == {"openrouter-v1"}


def test_retries_run_in_the_first_pass_call(roots, bench):
    """An out-of-budget first pass returns its retry to the generator at once: one generator call per eval."""
    gen = Scripted(script)
    calls = []
    orig = gen.run
    gen.run = lambda reqs, sink, *, done: (calls.append(1), orig(reqs, sink, done=done))[1]
    rows = rows_of(run(make_spec(), gen))
    assert len(calls) == 1 and gen.calls[-1].row_id == "it1|retry" and "it1|retry" in rows


def test_evals_of_one_arm_share_one_call(roots, bench):
    """``run_works``: two generate evals (one with a larger budget) run in ONE generator call, the larger budget first,
    with the rows each writes alone; each eval is closed and reported done when its last row lands."""
    from dataclasses import replace as dc_replace

    from kvt.evals.run import EvalWork, run_works

    specs = [make_spec(dataset="gen_a"), make_spec(dataset="gen_b", budget_first=20, budget_retry=40)]
    alone = {}
    for s in specs:
        path = run(s, Scripted(script))
        alone[s.id] = rows_of(path)
        path.unlink()                                                    # the merged run writes them again
    gen = Scripted(lambda r: script(dc_replace(r, row_id=r.row_id.split(":", 1)[-1])))   # "<plan>:" row-id tags
    calls, done = [], []
    orig = gen.run
    gen.run = lambda reqs, sink, *, done: (calls.append(1), orig(reqs, sink, done=done))[1]
    works = [EvalWork(s, "eval", 6, on_done=lambda s=s: done.append((s.id, len(gen.calls)))) for s in specs]
    paths = run_works(works, ARM, Loaded(model=MODEL, tok=TOK, generator=gen), models={MODEL.name: MODEL},
                      speed=SpeedConfig(), rules=RULES)
    assert len(calls) == 1 and gen.calls[0].max_new == 20                  # gen_b (budget 20) leads
    assert sorted(d[0] for d in done) == ["gen_a@on", "gen_b@on"] and done[0][1] < len(gen.calls)   # gen_b done first
    strip = lambda rows: {k: {f: getattr(r, f) for f in ("pred", "finish", "gen_tokens", "max_new")}  # noqa: E731
                          for k, r in rows.items()}
    assert [strip(rows_of(p)) for p in paths] == [strip(alone[s.id]) for s in specs]


def test_budget_raise_reuses_stopped_first_passes(roots, bench):
    """A re-keyed budget copies the old file's first passes that stopped within the new first budget, byte for byte;
    out-of-budget firsts (and their retries, another seed) and loops run again; shards count; scores cover the copies."""
    from kvt.scoring.score import score_result

    old = make_spec(budget_first=16, budget_retry=48)
    for s in range(2):
        old_path = run(old, Scripted(script), shard=s, n_shards=2)
    _, old_rows = read_with_shards(old_path)
    new = make_spec(budget_first=64, budget_retry=256)
    gen = Scripted(script)
    path = run(new, gen)
    assert path.stem != old_path.stem
    assert sorted(c.row_id for c in gen.calls) == ["it1|first", "it1|retry", "it2|first"]
    _, rows = read_rowlog(path)
    for i in (0, 3, 4, 5):
        assert rows[f"it{i}|first"] == old_rows[f"it{i}|first"] and rows[f"it{i}|first"]["max_new"] == 16
    assert rows["it1|first"]["max_new"] == 64 and rows["it2|first"]["max_new"] == 64
    s = score_result(new, path, items={it.id: it for it in bench.eval_items}, rules=RULES)
    assert s.pending == 0 and s.rows == len(rows)
    small = Scripted(script)                                   # 6-token stops exceed a 4-token first budget
    run(make_spec(budget_first=4, budget_retry=256), small)
    assert len([c for c in small.calls if c.row_id.endswith("|first")]) == 6
    other = Scripted(script)                                   # another seed: not a budget-only sibling
    run(make_spec(budget_first=64, budget_retry=256, seed=1), other)
    assert len([c for c in other.calls if c.row_id.endswith("|first")]) == 6


def test_budget_raise_regenerates_openrouter_rows(roots, bench):
    """OpenRouter rows are not reused across a budget re-key (provider sampling is not seeded)."""
    arm = ArmId(kind="native", label="native:receiver", model=MODEL.name,
                backend=BackendId(kind="openrouter", endpoint=endpoint()))
    served = {"slug": "x/y-2026", "provider": "p", "quantization": "fp8"}
    run(make_spec(budget_first=16, budget_retry=48), Scripted(script, served=served), n=4, arm=arm)
    gen = Scripted(script, served=served)
    run(make_spec(budget_first=64, budget_retry=256), gen, n=4, arm=arm)
    assert len([c for c in gen.calls if c.row_id.endswith("|first")]) == 4


def test_openrouter_eval_arm_keeps_an_empty_answer(monkeypatch):
    """An OpenRouter eval arm accepts an empty finished answer on the first ask, like a local arm; answer sets keep
    re-asking per globals ``[reask]``."""
    import kvt.gen.openrouter as orr
    from kvt.evals.run import load_arm
    from kvt.models import registry

    got = {}

    class Gen:
        def __init__(self, spec, ep, *, speed, reask, tok):  # noqa: ANN001
            got["reask"] = reask

    monkeypatch.setattr(orr, "OpenRouterGenerator", Gen)
    monkeypatch.setattr(registry, "load_tokenizer", lambda m: TOK)
    arm = ArmId(kind="native", label="native:receiver", model=MODEL.name,
                backend=BackendId(kind="openrouter", endpoint=endpoint()))
    load_arm(make_spec(), arm, None, models={MODEL.name: MODEL}, speed=SpeedConfig(), rules=RULES)
    assert got["reask"].empty_accept_from == 1 and RULES.reask.empty_accept_from == 3
