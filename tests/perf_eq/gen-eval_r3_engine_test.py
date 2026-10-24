"""Round 3 gen-eval: the paged decode state and the one-stream engine draw the same tokens as before.

fp32 tiny Qwen3 on CPU (``GqaDecodeState`` pages, the engine's admission, growth, preemption, width changes, shared
prefixes and follow-up requests):

* the round-2 golden rows (``tests/golden/gen-eval_r2/engine.json``: the round-1 engine's ids and finish reasons) with
  ``"auto"`` slots, so the step width follows the live rows;
* a pool too small for every row at once (rows are preempted and redrawn from their own streams) == an ample pool;
* follow-up requests returned by the sink (the eval retry path) == the same requests run on their own;
* the questions of one document share the prefix's pages (one build, the prefix's full pages held once);
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import torch

from kvt.config.load import load_globals
from kvt.config.schema import Sampling, SpeedConfig
from kvt.engine import padded
from kvt.engine.base import item_seed
from kvt.evals.arms import NativePrefix
from kvt.gen.base import GenRequest, GenResult
from kvt.gen.local import LocalGenerator
from kvt.models.base import ModelAdapter, NativeCache, Placement
from kvt.models.paged import PAGE
from tests.fixtures.tiny_models import build

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gen-eval_r2" / "engine.json"
CPU = Placement(devices=("cpu",))
THINK = Sampling(temperature=0.6, top_p=0.95, top_k=20)


@dataclass
class _Prefix(NativePrefix):
    """A native document prefix that counts its builds (whole or in pieces)."""

    builds: list[str] = field(default_factory=list)

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        self.builds.append(self.key)
        return super().build(receiver, chunk)

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[torch.Tensor]:
        self.builds.append(self.key)
        return super().pieces(receiver, chunk)


@pytest.fixture(scope="module")
def qwen3(tmp_path_factory: pytest.TempPathFactory) -> ModelAdapter:
    from kvt.models.gqa import GqaAdapter, load_text_model

    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=1024), model, dmap, CPU)


def _ids(g: torch.Generator, n: int, vocab: int) -> list[int]:
    return torch.randint(22, vocab, (n,), generator=g).tolist()


def _req(rid: str, prompt: list[int], max_new: int, prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                      sampling=THINK, seed=item_seed(0, rid), stop_ids=frozenset(), prefix=prefix)  # type: ignore[arg-type]


def _run(a: ModelAdapter, reqs: list[GenRequest], slots: int | str, sink=None) -> tuple[dict, dict]:  # noqa: ANN001
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(ring_slots=slots, cuda_graphs=False),
                                      loop=load_globals().loop)
    out: dict[str, list] = {}

    def keep(r: GenResult):  # noqa: ANN202
        out[r.row_id] = [list(r.ids), r.finish]
        return sink(r) if sink else None

    gen.run(reqs, keep, done=frozenset())
    stats = dict(gen.engine.stats)   # type: ignore[union-attr]
    gen.close()
    return out, stats


def _vocab(a: ModelAdapter) -> int:
    return int(a.model.get_output_embeddings().weight.shape[0])


def _r2_requests(vocab: int) -> list[GenRequest]:
    """The round-2 golden scenario (``gen-eval_r2_engine_test._requests``)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("r2_engine", Path(__file__).with_name("gen-eval_r2_engine_test.py"))
    mod = importlib.util.module_from_spec(spec)   # type: ignore[arg-type]
    sys.modules[spec.name] = mod                   # type: ignore[union-attr]  # its dataclasses look it up
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    return mod._requests(vocab)


def test_auto_width_matches_round1_golden(qwen3: ModelAdapter) -> None:
    want = json.loads(GOLDEN.read_text())["qwen3"]
    got, stats = _run(qwen3, _r2_requests(_vocab(qwen3)), "auto")
    assert got == want and stats["prefix_builds"] == 1


def test_preemption_redraws_the_same_tokens(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows of 3 pages each on a 7-page pool: growth preempts the youngest rows, which restart from u[0]."""
    g = torch.Generator().manual_seed(3)
    reqs = [_req(f"p{i}", _ids(g, 100 + 9 * i, _vocab(qwen3)), 200 + 13 * i) for i in range(6)]
    ample, _ = _run(qwen3, reqs, 1)
    page_bytes = qwen3.cache.bytes_per_token() * PAGE
    monkeypatch.setattr(padded, "kv_budget_bytes", lambda a, reqs, slots: 7 * page_bytes)
    tight, stats = _run(qwen3, reqs, 4)
    assert stats["preempted"] > 0, stats
    assert tight == ample


def test_follow_ups_join_the_stream(qwen3: ModelAdapter) -> None:
    g = torch.Generator().manual_seed(4)
    firsts = [_req(f"f{i}", _ids(g, 20 + 5 * i, _vocab(qwen3)), 12) for i in range(5)]
    retries = {f"f{i}": _req(f"f{i}|retry", list(firsts[i].prompt_ids), 40) for i in (0, 2, 3)}
    alone, _ = _run(qwen3, firsts + list(retries.values()), 2)
    for slots in ("auto", 2):
        got, _ = _run(qwen3, firsts, slots, sink=lambda r: [retries[r.row_id]] if r.row_id in retries else None)
        assert got == alone, slots


def test_questions_share_the_document_pages(qwen3: ModelAdapter) -> None:
    g = torch.Generator().manual_seed(5)
    v = _vocab(qwen3)
    builds: list[str] = []
    doc = _ids(g, 3 * PAGE + 20, v)
    pre = _Prefix("doc", tuple(doc), builds)
    qs = [_ids(g, 4 + i, v) for i in range(6)]
    shared, _ = _run(qwen3, [_req(f"q{i}", doc + q, 8, pre) for i, q in enumerate(qs)], 3)
    plain, _ = _run(qwen3, [_req(f"q{i}", doc + q, 8) for i, q in enumerate(qs)], 3)
    assert shared == plain and builds == ["doc"]
    ds = qwen3.new_decode_state(3, 12 * PAGE + 10, pool_pages=12)
    with torch.no_grad():
        ds.build_prefix(0, pre, PAGE)   # in pieces of one page, straight into the pool
        assert ds.share(0, "doc") == pre.length
        free = ds.available()
        for s in (1, 2):
            assert ds.share(s, "doc") == pre.length
        assert free - ds.available() == 2                    # each slot copies only the partial last page
        ds.fill([0, 1, 2], [torch.tensor(q) for q in qs[:3]], pre.length)
        for s in range(3):
            ds.evict(s)
    assert ds.available() == 12 and ds.has_prefix("doc")    # unshared, cached, reclaimable
    assert ds.reserve(0, 12 * PAGE) and not ds.has_prefix("doc")


def test_batch_process_streams_its_generate_evals(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Two generate evals of one native arm given to one ``kvt step`` process run in ONE generator call (one decode
    stream), both nodes end done, and their rows equal those of one process per node."""
    import os

    from kvt.gen import local
    from kvt.pipeline import steps
    from kvt.pipeline.dag import plan
    from kvt.pipeline.ledger import Ledger
    from tests.e2e import e2e_util as E
    from tests.perf_eq import iteration_r2_test as I

    monkeypatch.setitem(E.EVALS, "tiny_gen2", {**E.EVALS["tiny_gen"], "label": "TinyGen2", "budget_first": 8})
    toml = E._evals_toml
    monkeypatch.setattr(E, "_evals_toml", lambda: toml().replace('tiny = ["tiny_choice@off", "tiny_gen@on"]',
                                                                 'tiny = ["tiny_choice@off", "tiny_gen@on", "tiny_gen2@on"]'))
    tiny = tmp_path_factory.mktemp("tiny")

    def gens(ctx):  # noqa: ANN001, ANN202
        dag = plan(ctx)
        recv = ctx.pairs[I.GQA].receiver
        got = sorted((k for k, n in dag.steps.items() if k.kind == "native" and n.phase == "screen"
                      and n.spec.args["model"] == recv and n.spec.args["arm"] == "native"
                      and str(n.spec.args["eval"]).startswith("tiny_gen")), key=str)
        assert len(got) == 2, got
        return dag, got

    runs = I._count(monkeypatch, local.LocalGenerator, "run")
    pipe, ctx = I._tree(tmp_path / "a", tiny, monkeypatch)
    dag, keys = gens(ctx)
    led = Ledger()
    led.mark(keys[1], "running", pid=os.getpid(), attempt=1)          # what the runner does for a batch member
    assert steps.run_step(pipe, str(keys[0]), from_runner=True) == 0
    assert len(runs) == 1 and all(led.row(k)["status"] == "done" for k in keys)
    batched = I._native_rows(ctx, dag, keys)
    runs.clear()
    pipe_b, ctx_b = I._tree(tmp_path / "b", tiny, monkeypatch)
    dag_b, keys_b = gens(ctx_b)
    for k in keys_b:
        assert steps.run_step(pipe_b, str(k), from_runner=True) == 0
    assert len(runs) == 2 and batched == I._native_rows(ctx_b, dag_b, keys_b) and all(batched)


@pytest.mark.parametrize("family", ["qwen3", "fake_mla"])
def test_letters_scored_together_equal_one_by_one(family: str, qwen3: ModelAdapter) -> None:
    """``run_choice`` letters: the questions of two documents through ``PaddedEngine.next_logprobs`` (one forward per
    batch, each document's prefix built once and shared) give the per-item ``option_scores`` NLLs and mass."""
    from kvt.config.schema import BackendId
    from kvt.evals.base import ArmId, BenchItem
    from kvt.evals.choice import ChoiceJob, option_scores, run_choice
    from kvt.evals.protocol import Prompt
    from tests.evals.h_evals_util import make_spec
    from tests.fakes.fake_adapter import FakeConfig, FakeMlaAdapter

    a = qwen3 if family == "qwen3" else FakeMlaAdapter.build(FakeConfig(family="mla_dsa", seed=3, vocab=61))
    v = _vocab(a) if family == "qwen3" else a.cfg.vocab
    g = torch.Generator().manual_seed(6)
    builds: list[str] = []
    docs = [_ids(g, 30 + 140 * d, v) for d in range(2)]
    prefixes = [_Prefix(f"d{d}", tuple(doc), builds) for d, doc in enumerate(docs)]
    letters = tuple((t,) for t in _ids(g, 4, v))
    jobs = [ChoiceJob(BenchItem(id=f"i{i}", doc=f"d{i // 3}", context="", question="", options=(), gold="A"),
                      Prompt(ids=tuple(docs[i // 3] + _ids(g, 3 + i, v)), context_len=len(docs[i // 3]),
                             options=letters), prefixes[i // 3]) for i in range(6)]
    spec = make_spec(mode="choice", format="letters", thinking=False, budget_first=None, budget_retry=None,
                     sampling=None, scorer=None)
    arm = ArmId(kind="native", label="native:x", model=a.spec.name, backend=BackendId(kind="hf"))
    rows: list = []
    run_choice(spec, arm, jobs, a, speed=SpeedConfig(), served={}, sink=rows.append)
    assert builds == ["d0", "d1"] and [r.id for r in rows] == [j.item.id for j in jobs]
    for r, j in zip(rows, jobs, strict=True):
        with torch.no_grad():
            nll, mass = option_scores(a, j.prefix.build(a), j.prompt, option_batch=None)
        assert r.option_mass == pytest.approx(mass, rel=1e-5)
        pred = "ABCD"[min(range(4), key=nll.__getitem__)]
        assert r.pred == pred
