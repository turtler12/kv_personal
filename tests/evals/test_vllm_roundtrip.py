"""vLLM decode rounds through the eval row path (CPU, scripted phase B): export -> decode -> ingest gives the rows the
local engine gives (budgets, retries, think stats), tagged with vLLM's sampler and provenance; the stop id is kept,
loops are cut at the local engine's check boundary, stale results are refused, retries wait for the next round."""

from __future__ import annotations

import json
import types

import pytest
from h_evals_util import ChatTok, FakeBench, Scripted, item, make_spec, rules_with

from kvt.config.schema import BackendId, SpeedConfig
from kvt.evals import benches
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.run import Loaded, run_loaded
from kvt.gen.base import GenRequest
from kvt.gen.vllm_slots import REQUESTS, RESULTS, ExportGenerator, ReplayGenerator, finish_tokens
from kvt.store.rowlog import read_with_shards
from tests.fakes.fake_adapter import FakeConfig, fake_spec

MODEL = fake_spec(FakeConfig())
TOK = ChatTok(61)
RULES = rules_with(context_cap=200)
ARM = ArmId(kind="native", label="native:receiver", model=MODEL.name, backend=BackendId(kind="hf"))
LOOP = [7, 8, 9, 10] * 6
THINK, CLOSE = 59, 60
SERVED = {"engine": "vllm-0.32.0", "kv": "bf16", "indexer": "fp8-ue8m0", "sampler": "vllm-0.32.0"}


def script(req):  # noqa: ANN001, ANN201
    """it1 runs out of budget on the first pass; it2 loops; everyone else answers B (as tests/evals/test_generate)."""
    i = req.row_id.split("|")[0]
    if req.row_id == "it1|first":
        return list(range(100, 100 + req.max_new)), "thinking forever", "length"
    if i == "it2":
        return LOOP, "loop", "length"
    return [THINK, 11, 12, CLOSE, 13, 2], "<think>\nhm\n</think>\n\nAnswer: B<|im_end|>", "stop"


def decoded(req):  # noqa: ANN001, ANN201
    """``script`` with the text the receiver tokenizer decodes (as both engines record it)."""
    ids, _, finish = script(req)
    return ids, TOK.decode(list(ids), skip_special_tokens=False), finish


@pytest.fixture
def bench(monkeypatch):  # noqa: ANN001, ANN201
    b = FakeBench(name="fakebench", task="fake", eval_items=[item(i, doc=f"d{i % 2}") for i in range(6)],
                  tasks={"task_train": [], "task_val": []})
    monkeypatch.setitem(benches.BENCHES, "fakebench", b)
    return b


def run(spec, gen):  # noqa: ANN001, ANN201
    loaded = Loaded(model=MODEL, tok=TOK, generator=gen)
    return run_loaded(spec, ARM, loaded, models={MODEL.name: MODEL}, n=6, items="eval", shard=None, n_shards=1,
                      speed=SpeedConfig(), rules=RULES, code_commit="abc")


def rows_of(path):  # noqa: ANN001, ANN201
    return {rid: ResultRow.from_json(r) for rid, r in read_with_shards(path)[1].items()}


def fake_vllm(d, *, drop_stop: set[str] = frozenset()) -> int:  # noqa: ANN001
    """Phase B stand-in: decode every new request line as ``script`` does, the way vLLM reports it (budget-long when
    no stop; the stop id in token_ids unless ``drop_stop``)."""
    res = d / RESULTS
    done = {json.loads(x)["row_id"] for x in res.read_text().splitlines()} if res.exists() else set()
    n = 0
    with open(d / RESULTS, "a") as f:
        for line in (d / REQUESTS).read_text().splitlines():
            q = json.loads(line)
            if q["row_id"] in done:
                continue
            ids, _, finish = script(types.SimpleNamespace(row_id=q["row_id"], max_new=q["max_new"]))
            ids = list(ids)
            if finish == "length":
                ids = (ids * 8)[:q["max_new"]]
            stop = ids[-1] if finish == "stop" else None
            if q["row_id"] in drop_stop:
                ids = ids[:-1]
            f.write(json.dumps({"row_id": q["row_id"], "digest": q["digest"], "ids": ids, "finish_reason": finish,
                                "stop_reason": stop, "served": SERVED}) + "\n")
            n += 1
    return n


def test_rounds_match_the_local_rows(roots, bench, tmp_path) -> None:  # noqa: ANN001
    spec = make_spec()
    ref_path = run(spec, Scripted(decoded))
    ref = rows_of(ref_path)
    ref_path.unlink()
    d = tmp_path / "x"
    ex = ExportGenerator(d, None)
    run(spec, ex)
    assert ex.exported == 6
    lines = [json.loads(x) for x in (d / REQUESTS).read_text().splitlines()]
    assert all(q["kv"] is None and q["n_ctx"] == 0 for q in lines)          # receiver None: vLLM prefills all
    q0 = next(q for q in lines if q["row_id"] == "it0|first")
    assert q0["sampling"]["top_k"] == MODEL.sampling.think.top_k and q0["max_new"] == 16
    assert fake_vllm(d, drop_stop={"it3|first"}) == 6
    rp = ReplayGenerator(d, TOK, RULES.loop)
    path = run(spec, rp)
    assert rp.ingested == 6 and rp.pending == ["it1|retry"]                 # the retry waits for the next round
    ex2 = ExportGenerator(d, None)
    run(spec, ex2)
    assert ex2.exported == 1
    assert fake_vllm(d) == 1
    run(spec, ReplayGenerator(d, TOK, RULES.loop))
    ex3 = ExportGenerator(d, None)
    run(spec, ex3)
    assert ex3.exported == 0
    got = rows_of(path)
    assert sorted(got) == sorted(ref)
    for rid, r in got.items():
        assert r.sampler == "vllm-0.32.0" and r.served["engine"] == "vllm-0.32.0"
        if rid.startswith("it2"):
            assert r.looped and r.finish == "length" and r.gen_tokens <= 16
            continue
        a, b = r.to_json(), ref[rid].to_json()
        for k in ("sampler", "served"):
            a.pop(k), b.pop(k)
        assert a == b, rid


def test_stale_results_are_refused(roots, bench, tmp_path) -> None:  # noqa: ANN001
    spec = make_spec()
    d = tmp_path / "y"
    run(spec, ExportGenerator(d, None))
    fake_vllm(d)
    lines = (d / RESULTS).read_text().splitlines()
    bad = json.loads(lines[0])
    bad["digest"] = "0" * 16
    (d / RESULTS).write_text("\n".join([json.dumps(bad), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="another request"):
        run(spec, ReplayGenerator(d, TOK, RULES.loop))


def _req(max_new: int = 10, stop_loops: bool = True) -> GenRequest:
    return GenRequest(row_id="r", prompt_ids=(1, 2), messages=None, thinking=False, max_new=max_new, sampling=None,
                      seed=0, stop_ids=frozenset({2, 5}), stop_loops=stop_loops)


def test_finish_tokens_follows_the_local_row_rule() -> None:
    loop = RULES.loop
    assert finish_tokens([7, 8, 2, 9], _req(), loop, engine_finish="stop", stop_reason=2) == ([7, 8, 2], "stop")
    assert finish_tokens([7, 8], _req(), loop, engine_finish="stop", stop_reason=5) == ([7, 8, 5], "stop")
    assert finish_tokens(list(range(10, 30)), _req(), loop, engine_finish="length") == (list(range(10, 20)), "length")
    assert finish_tokens([7, 8], _req(), loop, engine_finish="length")[1] == "error"
    long = (LOOP * 50)[:1000]
    ids, fin = finish_tokens(long, _req(1000), loop, engine_finish="length")
    assert (fin, len(ids)) == ("length", loop.check_every)
    ids2, fin2 = finish_tokens(long, _req(1000, stop_loops=False), loop, engine_finish="length")
    assert (fin2, len(ids2)) == ("length", 1000)


def test_exchange_dir_is_bound_to_one_arm(tmp_path) -> None:  # noqa: ANN001
    from kvt.gen.vllm_slots import bind_dir

    bind_dir(tmp_path, {"step": "s", "arm": {"map_digest": "a"}})
    bind_dir(tmp_path, {"step": "s", "arm": {"map_digest": "a"}})        # same arm: reused
    with pytest.raises(SystemExit, match="fresh --dir"):
        bind_dir(tmp_path, {"step": "s", "arm": {"map_digest": "b"}})    # a refit map never reads the old caches


def test_export_decisions_do_not_depend_on_which_rank_writes(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """Every TP rank builds the same prefixes: rank 0's files appearing mid-run (a document's later rows, the cache
    budget) never change what another rank builds or defers."""
    def req(row: str, key: str) -> GenRequest:
        return GenRequest(row_id=row, prompt_ids=(1, 2, 3, 4, 5, 6, 7), messages=None, thinking=False, max_new=4,
                          sampling=None, seed=0, stop_ids=frozenset({2}), prefix=types.SimpleNamespace(key=key, length=5))

    reqs = [req("a1", "A"), req("a2", "A"), req("b1", "B"), req("c1", "C"), req("c2", "C")]
    receiver = types.SimpleNamespace(kind="mla_dsa", cache=types.SimpleNamespace(bytes_per_token=lambda: 10))
    built: dict[bool, list[str]] = {True: [], False: []}

    def fake_build(self, r, path) -> int:  # noqa: ANN001
        built[self.write].append(r.prefix.key)
        path.write_bytes(b"x" * 50)   # rank 0's file shows up in the directory every rank reads
        return 50 if self.write else 0   # as the real build: only the writing rank has bytes to report

    monkeypatch.setattr(ExportGenerator, "_build", fake_build)
    got = {}
    for write in (True, False):
        ex = ExportGenerator(tmp_path / str(write), receiver, max_bytes=120, write=write)
        ex.run(reqs, lambda res: None, done=frozenset())
        got[write] = (ex.deferred, ex.spent)
    assert built[True] == built[False] == ["A", "B"]
    assert got[True] == got[False] == (2, 100)
