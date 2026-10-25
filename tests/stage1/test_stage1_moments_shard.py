"""Fast moment layouts (``kvt.stats.moments``: :class:`MomentPlan`, staged host adds, doc batching) against the
original whole layout on the CPU:

* sharded plans (matrices split into column / target-layer pieces over several bins) give the original sums to float
  tolerance (the fp32 product of a column block is another GEMM; the vector sums are bitwise the same code);
* the staged host path (float64 block sums of the products, staged copy, add on the adder thread) is bitwise the
  original path at one doc per add and float64-reassociation close when several docs share one add;
* the stats file of a sharded / staged pass has the original names, shapes, dtypes and metadata (staged: the same
  bytes); state round trips across layouts; a crash + resume of a sharded capture equals the uninterrupted pass;
* plans: every matrix covered exactly once, bins respected, the tensor-parallel bins;
* the default placement is the original one (whole on the GPU when it fits the 0.8 rule, else whole on the host);
  GPU-sharded sums only with ``moments_gpu_shard``;
* a fresh sharded pass picks its solve device with no sums held (the choice a reload of the stats file makes);
* K sizing from the longest doc; ``_join`` waits for every add before raising.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from stage1_helpers import SPEED, docset, gqa_pair, groups_of
from test_stage1_moments import GROUPS, ROUTE, TGT, docs, rel

from kvt.stats import capture as cap
from kvt.stats import moments as mom
from kvt.stats.moments import MomentAccumulator, moment_tensors, plan_moments, single_plan, tp_bins
from kvt.store.atomic import parse_safetensors, read_bytes
from kvt.store.checkpoint import Checkpoint

CPU = torch.device("cpu")


def two_bins(groups, route, tgt, *, target_cov: bool, first: int = 8 * 6 * 7):  # noqa: ANN001, ANN201
    """A plan over two host bins, the first one ``first`` bytes (splits a matrix mid-columns), ALIGN 1."""
    return plan_moments(groups, route, tgt, target_cov=target_cov, bins=[(0, "cpu", first), (0, "cpu", None)])


@pytest.fixture(autouse=True)
def align_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mom, "ALIGN", 1)        # the toy matrices are 12-18 columns wide


def run_acc(acc: MomentAccumulator, data) -> MomentAccumulator:  # noqa: ANN001
    for s, t in data:
        acc.add(s, t)
    return acc


def whole_tensors(acc: MomentAccumulator) -> dict[str, torch.Tensor]:
    return acc.gather(CPU)   # type: ignore[return-value]


def ref_tensors(data, target_cov: bool = True) -> dict[str, torch.Tensor]:  # noqa: ANN001
    acc = run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=target_cov, device=CPU), data)
    return {k: v.clone() for k, v in acc.state()[0].items()}


# ------------------------------------------------------------------------------------------------- plans
def test_plans_cover_every_matrix_once() -> None:
    for bins in ([(0, "cpu", None)], [(0, "cpu", 8 * 18 * 5), (0, "cuda:1", 8 * 18 * 20), (0, "cpu", None)],
                 tp_bins(mom.accumulator_bytes(GROUPS, ROUTE, TGT, target_cov=True), 8 * 18 * 4, 3)):
        world = 3 if len(bins) == 6 else 1
        plan = plan_moments(GROUPS, ROUTE, TGT, target_cov=True, bins=bins, world=world)
        names = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU).names()
        for name, shape in names.items():
            if any(f".{f}" in name for f in ("xs", "ys.", "yy_diag.")):
                continue
            cover = torch.zeros(shape, dtype=torch.int64)
            for p in plan.pieces:
                if p.name == name:
                    cover[p.index()] += 1
                    assert tuple(cover[p.index()].shape) == p.shape
            assert bool((cover == 1).all()), name
        assert plan.nbytes() == sum(8 * math.prod(s) for n, s in names.items() if ".G" in n or ".C." in n
                                    or ".yy_block." in n)
    plan = plan_moments(GROUPS, ROUTE, TGT, target_cov=True, bins=[(0, "cpu", 8 * 18 * 5), (0, "cpu", None)])
    assert plan.pieces[0].shape == (18, 5) and plan.pieces[1].lo == 5 and not plan.whole
    assert single_plan(GROUPS, ROUTE, TGT, target_cov=True, device="cpu").whole


def test_tp_bins_equal_shares() -> None:
    bins = tp_bins(1000, 300, 2)
    assert bins == [(0, mom.OWN, 300), (0, "cpu", 200), (1, mom.OWN, 300), (1, "cpu", None)]
    assert tp_bins(1000, 10**9, 2)[:3] == [(0, mom.OWN, 500), (0, "cpu", 0), (1, mom.OWN, 500)]


# ------------------------------------------------------------------------------------------------- accumulation
@pytest.mark.parametrize("target_cov", [True, False])
def test_sharded_sums_equal_whole_layout(target_cov: bool) -> None:
    data = docs(4)
    ref = ref_tensors(data, target_cov)
    plan = two_bins(GROUPS, ROUTE, TGT, target_cov=target_cov)
    acc = run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=target_cov, plan=plan), data)
    assert not acc.whole and len(plan.pieces) > len({p.name for p in plan.pieces})
    got = whole_tensors(acc)
    assert set(got) == set(ref)
    for k, t in ref.items():
        assert got[k].shape == t.shape and got[k].dtype == torch.float64, k
        if any(f".{f}" in k for f in ("xs", "ys.", "yy_diag.")):
            assert torch.equal(got[k], t), k                    # the same float64 reductions
        else:
            assert rel(got[k], t) < 1e-6, k                     # another fp32 GEMM blocking, same float64 sums


@pytest.mark.parametrize("batch", [1, 3])
def test_staged_host_adds_equal_whole_layout(batch: int) -> None:
    data = docs(5)
    ref = ref_tensors(data)
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU, batch_docs=batch)
    acc._stage_all = True
    run_acc(acc, data)
    assert acc.batched == batch
    got = acc.state()[0]
    for k, t in ref.items():
        if batch == 1:
            assert torch.equal(got[k], t), k                    # 0 + fp64(p) then += : the original add
        else:
            torch.testing.assert_close(got[k], t, rtol=1e-12, atol=1e-9)   # float64 reassociation only


def test_staged_blocks_and_sharding_together(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mom, "STAGE_BYTES", 8 * 18 * 4)       # 4-column (1-layer) stage blocks
    data = docs(5)
    ref = ref_tensors(data)
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, plan=two_bins(GROUPS, ROUTE, TGT, target_cov=True),
                            batch_docs=2)
    acc._stage_all = True
    got = whole_tensors(run_acc(acc, data))
    for k, t in ref.items():
        assert rel(got[k], t) < 1e-6, k


def test_sharded_state_round_trip_and_cross_layout_resume() -> None:
    data = docs(4)
    plan = two_bins(GROUPS, ROUTE, TGT, target_cov=True)
    full = whole_tensors(run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, plan=plan), data))
    first = run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, plan=plan), data[:2])
    tensors, state = first.state()
    resumed = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, plan=plan)
    resumed.load_state({k: v.clone() for k, v in tensors.items()}, state)
    run_acc(resumed, data[2:])
    got = whole_tensors(resumed)
    for k, t in full.items():
        assert torch.equal(got[k], t), k                        # same layout: bitwise
    assert resumed.n == run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU), data).n
    # a checkpoint of the whole layout resumed by a sharded one (and back): the original sums to float tolerance
    old = run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU), data[:2])
    t_old, s_old = old.state()
    cross = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, plan=plan)
    cross.load_state({k: v.clone() for k, v in t_old.items()}, s_old)
    got = whole_tensors(run_acc(cross, data[2:]))
    for k, t in ref_tensors(data).items():
        assert rel(got[k], t) < 1e-6, k


def test_non_finite_features_raise_sharded_and_batched() -> None:
    (s, t), = docs(1)
    s["k"][1][0, 3, 2] = float("nan")
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=False, plan=two_bins(GROUPS, ROUTE, TGT, target_cov=False))
    with pytest.raises(ValueError, match="non-finite source features"):
        acc.add(s, t)
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=False, device=CPU, batch_docs=4)
    acc._stage_all = True
    acc.add(s, t)                                               # buffered: the products are not added yet
    with pytest.raises(ValueError, match="non-finite"):
        acc.flush()


# ------------------------------------------------------------------------------------------------- stats file
def save(path: Path, m) -> None:  # noqa: ANN001
    from kvt.config.load import load_globals
    from tests.fakes.fake_adapter import FakeConfig, fake_spec

    a, b = fake_spec(FakeConfig(family="gqa", seed=1)), fake_spec(FakeConfig(family="gqa", seed=2))
    mom.save_moments(path, m, source=a, receiver=b, context_len=50, slot_schemes={"source": "s1", "receiver": "s1"},
                     rules=load_globals(), tgt=TGT)


def test_stats_file_layout_unchanged(tmp_path: Path) -> None:
    data = docs(3)
    ref = run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU), data)
    save(tmp_path / "ref.safetensors", ref.result(docs_sha="abc", stride=4, n_docs=3))
    staged = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU)
    staged._stage_all = True
    save(tmp_path / "staged.safetensors", run_acc(staged, data).result(docs_sha="abc", stride=4, n_docs=3))
    assert (tmp_path / "staged.safetensors").read_bytes() == (tmp_path / "ref.safetensors").read_bytes()
    sharded = run_acc(MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True,
                                        plan=two_bins(GROUPS, ROUTE, TGT, target_cov=True)), data)
    save(tmp_path / "sharded.safetensors", sharded.result(docs_sha="abc", stride=4, n_docs=3))
    a, meta_a = parse_safetensors(read_bytes(tmp_path / "ref.safetensors"), device="cpu", name="ref")
    b, meta_b = parse_safetensors(read_bytes(tmp_path / "sharded.safetensors"), device="cpu", name="sharded")
    assert meta_a == meta_b and json.loads(meta_a["kvt"])["format"] == mom.STATS_FORMAT
    assert list(a) == list(b)
    for k in a:
        assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype == torch.float64, k
    back = mom.load_moments(tmp_path / "sharded.safetensors")
    assert set(moment_tensors(back.groups)) == set(a)


# ------------------------------------------------------------------------------------------------- capture
def sharded_plan_for(speed, groups, route, tgt, *, target_cov, reserve=0):  # noqa: ANN001, ANN201
    return two_bins(groups, route, tgt, target_cov=target_cov,
                    first=mom.accumulator_bytes(groups, route, tgt, target_cov=target_cov) // 2)


def capture(src, tgt, ds, root: Path, **kw):  # noqa: ANN001, ANN201
    route, groups = groups_of(src, tgt)
    m = cap.capture_moments(src, tgt, ds, route, groups, stride=2, target_cov=True,
                            ckpt=Checkpoint("mom", {"f": 1}, root=root), speed=SPEED, log=kw.pop("log", lambda s: None),
                            **kw)
    cap.join_writes()
    return m


def test_sharded_capture_equals_whole_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    ds = docset(7, 0)
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    ref = moment_tensors(capture(src, tgt, ds, tmp_path / "ref").groups)
    monkeypatch.setattr(cap, "plan_for", sharded_plan_for)
    logs: list[str] = []
    m = capture(src, tgt, ds, tmp_path / "a", log=logs.append)
    assert any("sharded over cpu" in s for s in logs), logs
    got = moment_tensors(m.groups)
    assert set(got) == set(ref)
    for k, t in ref.items():
        assert rel(got[k], t) < 1e-6, k
    # crash in doc 6 (checkpoint after doc 4), resume: bitwise the uninterrupted sharded pass
    real = MomentAccumulator.add
    calls = {"n": 0}

    def dying(self, s, t):  # noqa: ANN001, ANN202
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("killed")
        return real(self, s, t)

    monkeypatch.setattr(MomentAccumulator, "add", dying)
    with pytest.raises(RuntimeError, match="killed"):
        capture(src, tgt, ds, tmp_path / "b")
    monkeypatch.setattr(MomentAccumulator, "add", real)
    saved = Checkpoint("mom", {"f": 1}, root=tmp_path / "b").load("moments")
    assert saved is not None and saved[1]["docs_done"] == 4 and set(saved[0]) == set(ref)
    logs.clear()
    again = moment_tensors(capture(src, tgt, ds, tmp_path / "b", log=logs.append).groups)
    assert any("resumed after 4/7" in s for s in logs)
    for k, t in got.items():
        assert torch.equal(again[k], t), k
    # keep=False (the stats step): the whole tensors once, on this (main) process
    kept = capture(src, tgt, ds, tmp_path / "c", keep=False)
    assert kept is not None and all(torch.equal(moment_tensors(kept.groups)[k], t) for k, t in got.items())


# ------------------------------------------------------------------------------------------------- default placement
GB = 1 << 30


def fake_gpus(monkeypatch: pytest.MonkeyPatch, free: dict[str, int]) -> None:
    """Pretend CUDA devices with ``free`` bytes each (plans only: nothing is allocated on them)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: sum(k.startswith("cuda") for k in free))
    monkeypatch.setattr(mom, "free_bytes", lambda d: free[str(torch.device(d))])


def lily_device(speed, need: int) -> str:  # noqa: ANN001
    """The original (lily 8b7c61db) capture placement at TP 1: every matrix whole on ``moments_device``."""
    return str(mom.moments_device(speed, need))


@pytest.mark.parametrize("size", ["small", "large"])
def test_default_placement_is_the_original_one(monkeypatch: pytest.MonkeyPatch, size: str) -> None:
    from kvt.config.schema import SpeedConfig

    need = mom.accumulator_bytes(GROUPS, ROUTE, TGT, target_cov=True)
    gpu = need * 2 if size == "small" else need     # small: fits 0.8 of the best GPU; large: does not
    fake_gpus(monkeypatch, {"cuda:0": gpu // 2, "cuda:1": gpu, "cpu": 100 * GB})
    speed = SpeedConfig()
    plan = mom.plan_for(speed, GROUPS, ROUTE, TGT, target_cov=True, reserve=0)
    assert plan.whole and plan.pieces[0].device == lily_device(speed, need)
    assert plan.pieces[0].device == ("cuda:1" if size == "small" else "cpu")
    # GPU sharding of sums that do not fit one GPU: opt-in only, sized by the capture's reserve
    fake_gpus(monkeypatch, {"cuda:0": 10 * GB + need, "cuda:1": 10 * GB + need, "cpu": 100 * GB})
    big = mom.plan_for(SpeedConfig(), GROUPS, ROUTE, TGT, target_cov=True, reserve=0)
    assert big.whole                                   # 0.8 rule: fits, as before
    fake_gpus(monkeypatch, {"cuda:0": need // 4, "cuda:1": need // 2, "cpu": 100 * GB})
    off = mom.plan_for(SpeedConfig(), GROUPS, ROUTE, TGT, target_cov=True)
    assert off.whole and off.pieces[0].device == "cpu"
    on = mom.plan_for(SpeedConfig(moments_gpu_shard=True), GROUPS, ROUTE, TGT, target_cov=True, reserve=0)
    assert {p.device for p in on.pieces} >= {"cuda:1", "cpu"} and not on.whole
    assert 0 < on.nbytes(host=False) <= (1 - mom.BATCH_SHARE) * (need // 4 + need // 2) + 2 * 8 * 18 * mom.ALIGN
    reserved = mom.plan_for(SpeedConfig(moments_gpu_shard=True), GROUPS, ROUTE, TGT, target_cov=True, reserve=need)
    assert reserved.whole and reserved.pieces[0].device == "cpu"      # the capture's peak leaves no room
    explicit = mom.plan_for(SpeedConfig(moments_device="cpu", moments_gpu_shard=True), GROUPS, ROUTE, TGT,
                            target_cov=True)
    assert explicit.whole and explicit.pieces[0].device == "cpu"


def test_capture_reserve_counts_the_capture_peak() -> None:
    src, tgt = gqa_pair()
    route, groups = groups_of(src, tgt)
    r = mom.capture_reserve((src, tgt), 100, 4, groups, route, tgt.cache)
    kv = src.capture_bytes()[0] + tgt.capture_bytes()[0]
    assert r == kv * (100 + 25) + mom.feature_bytes(groups, route, tgt.cache) * 25 + 2 * mom.PRODUCT_BLOCK_BYTES \
        + mom.STAGE_BYTES


# ------------------------------------------------------------------------------------------------- solve device
def test_fresh_sharded_pass_solves_where_a_reload_would(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review #1: the solve device of a fresh sharded pass is chosen with no sums held, as a reload chooses it. A fake
    "GPU" of free memory TOTAL - (bytes the live accumulators hold): the sums fit 0.8 of it only when none are held
    (the Mistral-128B TP4 case: 50 <= 0.8 x 72 but not <= 0.8 x 59.5)."""
    src, tgt = gqa_pair()
    ds = docset(5, 0)
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    route, groups = groups_of(src, tgt)
    need = mom.accumulator_bytes(groups, route, tgt.cache, target_cov=True)
    total = int(need / 0.8 * 1.01)
    live: list[MomentAccumulator] = []
    real_init = MomentAccumulator.__init__

    def init(self, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        real_init(self, *a, **kw)
        live.append(self)

    def held() -> int:
        return sum(8 * t.numel() for acc in live for t in acc.parts.values())

    calls: list[tuple[int, int]] = []

    def device(speed, need_bytes: int) -> torch.device:  # noqa: ANN001
        calls.append((need_bytes, held()))
        return torch.device("meta") if need_bytes <= 0.8 * (total - held()) else CPU

    monkeypatch.setattr(MomentAccumulator, "__init__", init)
    monkeypatch.setattr(cap, "plan_for", sharded_plan_for)
    monkeypatch.setattr(cap, "moments_device", device)
    m = capture(src, tgt, ds, tmp_path / "a")
    reload = device(None, need)                                         # nothing held: what kvt.fit.moments picks
    assert calls[0] == (need, 0) and reload.type == "meta"
    assert all(t.device.type == "meta" for t in moment_tensors(m.groups).values())
    assert all(not acc.parts for acc in live)                           # the pieces were freed by the gather


# ------------------------------------------------------------------------------------------------- K sizing, join
def test_batch_sized_from_the_longest_doc(monkeypatch: pytest.MonkeyPatch) -> None:
    per_row = mom.feature_bytes(GROUPS, ROUTE, TGT)
    monkeypatch.setattr(mom, "free_bytes", lambda d: int(100 * per_row / mom.BATCH_SHARE))
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU, batch_docs="auto")
    assert acc._resolve_batch(torch.device("cuda"), 10) == 10           # 100 rows of features / 10-row docs
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU, batch_docs="auto", max_rows=50)
    assert acc._resolve_batch(torch.device("cuda"), 10) == 2            # the longest doc has 50 rows


def test_join_waits_for_every_add_before_raising() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    gate, done = threading.Event(), threading.Event()

    def bad() -> None:
        raise RuntimeError("add failed")

    def slow() -> None:
        gate.wait(5)
        done.set()

    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=CPU)
    with ThreadPoolExecutor(2) as pool:
        acc._busy = [pool.submit(bad), pool.submit(slow)]
        threading.Timer(0.2, gate.set).start()
        with pytest.raises(RuntimeError, match="add failed"):
            acc._join()
        assert done.is_set() and acc._busy == [None, None]
