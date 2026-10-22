"""Batched generation under tensor parallelism on the CPU (gloo, 2 spawned ranks, tiny fp32 Qwen3, graphs off): the
continuous-batching engine (``kvt/engine/padded.py``) on a head-sharded receiver draws the same greedy AND sampled
tokens (32 steps) as the unsharded TP1 engine, on every rank, through refills, a shared document prefix (full pages
shared by its questions, built in pieces), preemptions of a tight pool and an out-of-budget follow-up. Each rank is
handed a DIFFERENT memory budget and refill limit: the engine must agree them (``tp.agree_min``, checked by the
lockstep debug check) and so run the same schedule on every rank."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.dist.launch import spawn

THREADS = 4
N_NEW = 32
POOL_PAGES = 5          # rank 0's pool (rank r gets 3r more: the engine must run on the minimum)
FILL_TOKENS = 48        # rank 0's refill token limit (rank r: + 16r): the 150-token prefix is built in pieces


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (inherited by the spawned ranks)."""
    base = tmp_path_factory.mktemp("kvt_roots_tp_decode")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_decode")
    build("qwen3", root)
    return root


def _generate(rank: int, root: str, slots: int | str) -> dict:
    """One rank (or the unsharded TP1 reference at world 1): the engine on this rank's shard of the tiny Qwen3 over
    requests mixing greedy / sampled rows, plain prompts and one shared document prefix; returns every row's tokens,
    the pool sizes the engine opened and its stats."""
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.engine import padded
    from kvt.models.gqa import GqaAdapter, load_text_model
    from kvt.models.paged import PAGE
    from tests.fixtures.tiny_models import build

    fx = build("qwen3", Path(root))
    place = tp_placement()
    model, dmap = load_text_model(fx.spec, place, dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, place)
    assert (a.tp is not None) == (tp.world > 1)
    tp.lockstep_enabled = tp.world > 1   # the engine's lockstep checks: pool sizes, step tokens, follow-ups
    # rank-dependent local memory: the engine has to take the minimum over the ranks
    page_bytes = a.cache.bytes_per_token() * PAGE
    with pytest.MonkeyPatch.context() as mp:   # (the TP1 reference runs in the test process)
        mp.setattr(padded, "kv_budget_bytes", lambda adapter, reqs, n: (POOL_PAGES + 3 * tp.rank) * page_bytes)
        mp.setattr(padded, "fill_limits", lambda adapter: (FILL_TOKENS + 16 * tp.rank, 10 ** 9 + tp.rank))
        return _run(a, fx, slots)


def _run(a, fx, slots: int | str) -> dict:  # noqa: ANN001
    from kvt.config.load import load_globals
    from kvt.config.schema import Sampling
    from kvt.engine import padded
    from kvt.engine.base import item_seed
    from kvt.evals.arms import NativePrefix
    from kvt.gen.base import GenRequest, GenResult

    pools: list[int] = []
    new_state = a.new_decode_state

    def spy(n_slots: int, capacity: int, **kw: int):  # noqa: ANN202
        state = new_state(n_slots, capacity, **kw)
        pools.append(state.pool_pages)
        return state

    a.new_decode_state = spy   # type: ignore[method-assign]

    think = Sampling(temperature=0.6, top_p=0.95, top_k=20)
    doc = fx.ids(150, seed=11).tolist()
    prefix = NativePrefix("doc", tuple(doc))

    def req(rid: str, prompt: list[int], *, sampled: bool, pre: NativePrefix | None = None,
            max_new: int = N_NEW) -> GenRequest:
        return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                          sampling=think if sampled else None, seed=item_seed(0, rid), stop_ids=frozenset(),
                          prefix=pre)

    reqs = [req(f"p{i}", fx.ids(n, seed=i).tolist(), sampled=bool(i % 2))
            for i, n in enumerate((9, 100, 110, 120, 105, 60))]
    reqs += [req(f"q{i}", doc + fx.ids(n, seed=20 + i).tolist(), sampled=bool(i % 2), pre=prefix)
             for i, n in enumerate((4, 7, 3))]
    out: dict[str, list[int]] = {}

    def sink(r: GenResult) -> list[GenRequest]:
        out[r.row_id] = list(r.ids)
        if r.row_id == "p0":   # an out-of-budget retry joins the same stream
            return [req("p0-retry", fx.ids(9, seed=0).tolist(), sampled=True, max_new=N_NEW + 8)]
        return []

    eng = padded.PaddedEngine(a, loop=load_globals().loop, slots=slots, cuda_graphs=False)
    eng.generate(reqs, sink, done=frozenset())
    return {"ids": out, "pools": pools, "stats": dict(eng.stats)}


@pytest.mark.parametrize("slots", [2, 4, "auto"])
def test_tp2_tokens_equal_tp1(tiny_root: Path, slots: int | str) -> None:
    """Greedy and sampled rows: TP2 (both ranks) == TP1, token for token; the ranks ran one schedule."""
    ref = _generate(0, str(tiny_root), slots)
    got = spawn(_generate, 2, "gloo", str(tiny_root), slots, threads=THREADS)
    assert len(ref["ids"]) == 10 and all(len(v) >= N_NEW for v in ref["ids"].values())
    for rank, g in enumerate(got):
        assert g["ids"] == ref["ids"], f"rank {rank}"
        assert g["pools"] == ref["pools"] and g["stats"] == ref["stats"], f"rank {rank}"
    if slots == 4:   # four rows of one page each grow past it in a 5-page pool: the youngest are preempted
        assert ref["stats"]["preempted"] > 0, ref["stats"]
    assert ref["stats"]["prefix_builds"] >= 1


def _generate_oom(rank: int, root: str) -> dict:
    """One rank: the first pool allocation fails on rank 1 only (a local OOM); every rank must retry ONCE at half the
    agreed pages (never below the longest request's need) and then run the same schedule."""
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.engine import padded
    from kvt.models.gqa import GqaAdapter, load_text_model
    from kvt.models.paged import PAGE
    from tests.fixtures.tiny_models import build

    fx = build("qwen3", Path(root))
    place = tp_placement()
    model, dmap = load_text_model(fx.spec, place, dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, place)
    tp.lockstep_enabled = True
    page_bytes = a.cache.bytes_per_token() * PAGE
    asked: list[int] = []
    new_state = a.new_decode_state

    def flaky(n_slots: int, capacity: int, **kw: int):  # noqa: ANN202
        asked.append(int(kw["pool_pages"]))
        if len(asked) == 1 and tp.rank == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return new_state(n_slots, capacity, **kw)

    a.new_decode_state = flaky   # type: ignore[method-assign]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(padded, "kv_budget_bytes", lambda adapter, reqs, n: 4 * POOL_PAGES * page_bytes)
        mp.setattr(padded, "fill_limits", lambda adapter: (FILL_TOKENS, 10 ** 9))
        got = _run(a, fx, 2)
    got["asked"] = asked
    return got


def test_tp2_pool_oom_retries_at_half_the_pages(tiny_root: Path) -> None:
    from kvt.engine.padded import LOOKAHEAD
    from kvt.models.paged import PAGE

    got = spawn(_generate_oom, 2, "gloo", str(tiny_root), threads=THREADS)
    first = got[0]["asked"][0]                  # the agreed pool (at most what 2 slots fill), then half of it
    assert first > max(-(-(150 + 7 + N_NEW + LOOKAHEAD) // PAGE), first // 2), got[0]["asked"]
    for rank, g in enumerate(got):
        assert g["asked"][:2] == [first, max(-(-(150 + 7 + N_NEW + LOOKAHEAD) // PAGE), first // 2)], (rank, g)
        assert g["ids"] == got[0]["ids"] and g["pools"][-1] == got[0]["pools"][-1], rank   # rank 0's first pool
        # was allocated, then dropped with rank 1's failure: the state every rank decodes on is the retried one
