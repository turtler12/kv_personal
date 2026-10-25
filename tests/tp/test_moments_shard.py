"""Moment sums sharded over tensor-parallel ranks on the CPU (gloo, spawned ranks; ``kvt.stats.moments.plan_for``):
each rank allocates and accumulates only its pieces (its "own device" bin and its host bin), yet the gathered whole
tensors (every rank, or rank 0 only) equal one process's original whole layout to float tolerance (vector sums
bitwise); the staged batched path agrees its batch over the ranks; a checkpoint of the whole tensors resumes into
the shards; ``capture_moments`` under TP (fake replicated pair) equals TP 1 and resumes after a crash bitwise; with
``moments_shard = false`` (replicated sums), K > 1 docs per add and checkpoints, every rank's sums are bitwise equal
(K agreed, flushed on every rank at checkpoints); the default TP placement is the original one when the sums fit
every rank's GPU, else 1/world of them on each rank's host (own GPU only with ``moments_gpu_shard``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn

TOL = 1e-6


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _toy():  # noqa: ANN202
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1"))
    import test_stage1_moments as t

    return t


def _accumulate(rank: int, world: int) -> dict[str, float]:
    from kvt.dist import tp
    from kvt.stats import moments as mom
    from kvt.stats.moments import MomentAccumulator, plan_moments, tp_bins

    t = _toy()
    mom.ALIGN = 1
    errs: dict[str, float] = {}
    data = t.docs(5)
    ref = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, device="cpu")
    for s, y in data:
        ref.add(s, y)
    want = {k: v.clone() for k, v in ref.state()[0].items()}
    need = mom.accumulator_bytes(t.GROUPS, t.ROUTE, t.TGT, target_cov=True)
    plan = plan_moments(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, bins=tp_bins(need, need // (3 * world), world),
                        world=world)
    for batch, staged in ((1, False), (2, True)):
        acc = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, plan=plan, batch_docs=batch)
        acc._stage_all = staged
        for s, y in data:
            acc.add(s, y)
        tag = f"b{batch}"
        errs[f"{tag} batch"] = float(acc.batched != batch)
        mine = sum(8 * p.shape[0] * (p.shape[1] if len(p.shape) == 2 else p.shape[1] * p.shape[2])
                   for p in acc.parts)
        errs[f"{tag} holds only its share"] = float(not 0 < mine < plan.nbytes() and set(acc.parts) ==
                                                    {p for p in plan.pieces if p.rank == rank})
        errs[f"{tag} own+host pieces"] = float({p.device for p in acc.parts} != {mom.OWN, "cpu"})
        got = acc.gather("cpu")
        main = acc.gather("cpu", main_only=True)
        errs[f"{tag} main only"] = float((main is None) != (rank != 0))
        for k, w in want.items():
            exact = any(f".{f}" in k for f in ("xs", "ys.", "yy_diag."))
            errs[f"{tag} {k}"] = float(not torch.equal(got[k], w)) if exact else _rel(got[k], w)
            if main is not None:
                errs[f"{tag} main {k}"] = float(not torch.equal(main[k], got[k]))
    # a releasing gather: the same tensors, every piece freed
    acc = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, plan=plan)
    for s, y in data:
        acc.add(s, y)
    for main_only in (False, True):
        tmp = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, plan=plan)
        for s, y in data:
            tmp.add(s, y)
        want_g = acc.gather("cpu", main_only=main_only)
        got = tmp.gather("cpu", main_only=main_only, release=True)
        errs[f"release {main_only} freed"] = float(bool(tmp.parts) or tmp._buf is not None)
        errs[f"release {main_only} none"] = float((got is None) != (main_only and rank != 0))
        if got is not None:
            for k, w in want_g.items():
                errs[f"release {main_only} {k}"] = float(not torch.equal(got[k], w))
    # whole-layout checkpoint (one process) resumed by the shards
    first = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, device="cpu")
    for s, y in data[:2]:
        first.add(s, y)
    tensors, state = first.state()
    acc = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, plan=plan)
    acc.load_state({k: v.clone() for k, v in tensors.items()}, state)
    for s, y in data[2:]:
        acc.add(s, y)
    got = acc.state()[0]
    for k, w in want.items():
        errs[f"resume {k}"] = _rel(got[k], w)
    errs["resume n"] = float(acc.n != ref.n)
    tp.agree_min(0)
    return errs


def _capture(rank: int, world: int, tmp: str) -> dict[str, float]:
    import sys

    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.stats import moments as mom
    from kvt.stats.capture import capture_moments, join_writes
    from kvt.stats.moments import MomentAccumulator, moment_tensors
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import for_rank

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1"))
    from stage1_helpers import docset, gqa_pair, groups_of

    mom.ALIGN = 1
    src, tgt = gqa_pair()
    ds = docset(7, 0)
    route, groups = groups_of(src, tgt)
    speed = SpeedConfig(moments_device="cpu", moments_checkpoint_docs=2)
    errs: dict[str, float] = {}
    logs: list[str] = []

    def run(job: str, *, keep: bool = True):  # noqa: ANN202
        os.environ["KVT_HOT"] = str(Path(tmp) / f"hot{rank}")
        m = capture_moments(src, tgt, ds, route, groups, stride=2, target_cov=True,
                            ckpt=for_rank(Checkpoint(job, {"f": 1}, root=Path(tmp) / job)), speed=speed,
                            log=logs.append, save=None, keep=keep)
        join_writes()
        tp.agree_min(0)
        return m

    acc = MomentAccumulator(groups, route, tgt.cache, target_cov=True, device="cpu")   # TP 1, this process
    from stage1_helpers import strided

    for s, y in zip(strided(src, ds, 2), strided(tgt, ds, 2), strict=True):
        acc.add(s, y)
    want = moment_tensors(acc.result(docs_sha=ds.sha, stride=2, n_docs=7).groups)
    got = moment_tensors(run("a").groups)
    errs["sharded log"] = float(not any(f"sharded over {world} ranks" in s for s in logs))
    for k, w in want.items():
        errs[f"capture {k}"] = _rel(got[k], w)
    real = MomentAccumulator.add
    calls = {"n": 0}

    def dying(self, s, y):  # noqa: ANN001, ANN202
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("killed")
        return real(self, s, y)

    MomentAccumulator.add = dying   # type: ignore[method-assign]
    try:
        run("b")
        errs["crash"] = 1.0
    except RuntimeError:
        pass
    MomentAccumulator.add = real   # type: ignore[method-assign]
    tp.agree_min(0)
    logs.clear()
    again = moment_tensors(run("b").groups)
    errs["resumed"] = float(not any("resumed after 4/7" in s for s in logs))
    for k, w in got.items():
        errs[f"resume {k}"] = float(not torch.equal(again[k], w))
    only = run("c", keep=False)
    errs["keep=False main only"] = float((only is None) != (rank != 0))
    if only is not None:
        for k, w in got.items():
            errs[f"keep=False {k}"] = float(not torch.equal(moment_tensors(only.groups)[k], w))
    return errs


def _replicated(rank: int, world: int, tmp: str) -> dict[str, float]:
    """``moments_shard = false`` under TP: replicated whole host sums, staged K-doc adds, checkpoints every 2 docs."""
    import sys

    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.stats import moments as mom
    from kvt.stats.capture import capture_moments, join_writes
    from kvt.stats.moments import MomentAccumulator, moment_tensors
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import for_rank

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1"))
    from stage1_helpers import docset, gqa_pair, groups_of, strided

    errs: dict[str, float] = {}
    t = _toy()
    # K "auto" from rank-local free memory: agreed (the minimum), not per rank
    per_doc = 50 * mom.feature_bytes(t.GROUPS, t.ROUTE, t.TGT)
    real_free = mom.free_bytes
    mom.free_bytes = lambda d: int(2 * (rank + 1) * per_doc / mom.BATCH_SHARE)   # rank r alone: K = 2 (r + 1)
    acc = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, device="cpu", batch_docs="auto")
    k = acc._resolve_batch(torch.device("cuda"), 50)
    mom.free_bytes = real_free
    errs["auto K agreed"] = float(k != 2)
    # one rank without staged pieces does not force K = 1 everywhere (an agreed max of "staged")
    acc = MomentAccumulator(t.GROUPS, t.ROUTE, t.TGT, target_cov=True, device="cpu", batch_docs=3)
    real_staged = MomentAccumulator._staged
    MomentAccumulator._staged = (lambda self, p, w: rank == 0)   # type: ignore[method-assign]
    errs["staged on one rank"] = float(acc._resolve_batch(torch.device("cpu"), 50) != 3)
    MomentAccumulator._staged = (lambda self, p, w: True)        # type: ignore[method-assign]
    # docs of wildly different scales (2^0, 2^12, 2^24 by doc), so float64 sums round and a K-doc add cut at other
    # docs gives other bits (fp32 products of similar scale add exactly in float64, hiding a divergence)
    real_add, real_round = MomentAccumulator.add, mom.round_features
    scale = {"s": 1.0}

    def add(self, s, y):  # noqa: ANN001, ANN202
        self._doc_i = getattr(self, "_doc_i", -1) + 1
        scale["s"] = 2.0 ** (12 * (self._doc_i % 3))
        return real_add(self, s, y)

    MomentAccumulator.add = add                                  # type: ignore[method-assign]
    mom.round_features = lambda x: (x * scale["s"]).to(torch.bfloat16)   # type: ignore[assignment]
    src, tgt = gqa_pair()
    ds = docset(7, 0)
    route, groups = groups_of(src, tgt)
    speed = SpeedConfig(moments_device="cpu", moments_shard=False, moments_batch_docs=3, moments_checkpoint_docs=2)
    os.environ["KVT_HOT"] = str(Path(tmp) / f"hot{rank}")
    logs: list[str] = []
    m = capture_moments(src, tgt, ds, route, groups, stride=2, target_cov=True,
                        ckpt=for_rank(Checkpoint("r", {"f": 1}, root=Path(tmp) / "r")), speed=speed,
                        log=logs.append, save=None)
    join_writes()
    MomentAccumulator._staged = real_staged                      # type: ignore[method-assign]
    errs["replicated layout"] = float(not any("float64 on cpu" in s for s in logs))
    got = moment_tensors(m.groups)
    for name, v in got.items():                                  # rank 0's bits on every rank
        ref = tp.broadcast(v.clone(), src=0)
        errs[f"rank-identical {name}"] = float(not torch.equal(ref, v))
    one = MomentAccumulator(groups, route, tgt.cache, target_cov=True, device="cpu")
    for s, y in zip(strided(src, ds, 2), strided(tgt, ds, 2), strict=True):
        one.add(s, y)
    want = moment_tensors(one.result(docs_sha=ds.sha, stride=2, n_docs=7).groups)
    MomentAccumulator.add, mom.round_features = real_add, real_round   # type: ignore[method-assign]
    for name, w in want.items():
        errs[f"vs TP 1 {name}"] = _rel(got[name], w)
    tp.agree_min(0)
    return errs


def _placement(rank: int, world: int) -> dict[str, float]:
    """The default TP placement against the original (lily: every matrix whole on ``moments_device``, every rank)."""
    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.stats import moments as mom

    t = _toy()
    need = mom.accumulator_bytes(t.GROUPS, t.ROUTE, t.TGT, target_cov=True)
    own = torch.device(f"cuda:{rank}")
    tp.device = lambda: own                                      # type: ignore[method-assign]
    torch.cuda.is_available = lambda: True                       # plans only: nothing is allocated
    errs: dict[str, float] = {}

    def plan(speed: SpeedConfig, free: int, reserve: int = 0) -> mom.MomentPlan:
        mom.free_bytes = lambda d: free if torch.device(d).type == "cuda" else 10**12   # type: ignore[assignment]
        return mom.plan_for(speed, t.GROUPS, t.ROUTE, t.TGT, target_cov=True, reserve=reserve)

    small = plan(SpeedConfig(), 2 * need)
    errs["small whole on own GPU"] = float(not small.whole or small.pieces[0].device != str(own))
    large = plan(SpeedConfig(), need)
    errs["large sharded host"] = float(large.world != world or large.nbytes(host=False) != 0
                                       or not 0 < large.nbytes(rank=rank) < need)
    errs["large unsharded = original"] = float(not plan(SpeedConfig(moments_shard=False), need).whole)
    errs["explicit cpu sharded host"] = float(plan(SpeedConfig(moments_device="cpu"), 10 * need).nbytes(host=False))
    gpu = plan(SpeedConfig(moments_gpu_shard=True), need)
    errs["gpu shard opt-in"] = float(gpu.nbytes(rank=rank, host=False) == 0)
    errs["gpu shard reserve"] = float(plan(SpeedConfig(moments_gpu_shard=True), need, reserve=need).nbytes(
        host=False))
    tp.agree_min(0)
    return errs


def _check(results: list[dict[str, float]]) -> None:
    for rank, errs in enumerate(results):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"


@pytest.mark.parametrize("world", [2, 3])
def test_sharded_moments_over_ranks_equal_one_process(world: int) -> None:
    _check(spawn(_accumulate, world, "gloo", world, threads=1))


def test_sharded_capture_under_tp_equals_tp1_and_resumes(tmp_path: Path) -> None:
    _check(spawn(_capture, 2, "gloo", 2, str(tmp_path), threads=2))


def test_replicated_sums_rank_identical_with_batched_adds_and_checkpoints(tmp_path: Path) -> None:
    _check(spawn(_replicated, 2, "gloo", 2, str(tmp_path), threads=1))


def test_default_tp_placement_is_the_original_one() -> None:
    _check(spawn(_placement, 2, "gloo", 2, threads=1))
