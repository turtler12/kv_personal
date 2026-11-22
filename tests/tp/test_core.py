"""Tensor-parallel core on the CPU (gloo, spawned ranks): the collectives and Megatron autograd functions, the head
slices, and head-sharded tiny Qwen3 / Ministral3 fp32 models against the unsharded model in the same process: logits,
prefill K/V slots and gradients through a frozen mapped-style prefix equal TP1 to 1e-5 relative (TP 2; TP 4 on 2 KV
heads replicates them). Plus ``tp_layout`` and the ``tensor_parallel`` speed knob."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from kvt.dist.shard import kv_slice, q_slice
from tests.tp.launch import spawn

TOL = 1e-5
THREADS = 4


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (inherited by the spawned ranks)."""
    base = tmp_path_factory.mktemp("kvt_roots_tp")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny checkpoints, written once here so the ranks only read them."""
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp")
    for name in ("qwen3", "mistral3"):
        build(name, root)
    return root


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------- rank workers
def _collectives(rank: int) -> bool:
    from kvt.dist import LockstepError, tp
    from kvt.dist.shard import ColumnParallelLinear, RowParallelLinear

    w = tp.world
    assert tp.is_main == (rank == 0) and tp.device() == torch.device("cpu")
    total = w * (w + 1) / 2
    t = torch.full((3,), float(rank + 1))
    assert tp.all_reduce(t) is t and torch.equal(t, torch.full((3,), total))
    g = tp.all_gather(torch.full((2, 1), float(rank)), dim=1)
    assert torch.equal(g, torch.arange(w, dtype=torch.float32).expand(2, w))
    assert tp.broadcast(torch.tensor([10.0 * rank]), src=1).item() == 10.0
    assert tp.agree_min(5 + rank) == 5 and tp.agree_obj({"r": rank}) == {"r": 0}
    tp.lockstep_enabled = True
    tp.lockstep("same", torch.ones(3))
    with pytest.raises(LockstepError):
        tp.lockstep("differs", rank)
    tp.lockstep_enabled = False
    # f: forward identity, backward all-reduce
    x = torch.arange(4.0, requires_grad=True)
    y = tp.copy_to(x)
    (y * (rank + 1)).sum().backward()
    assert torch.equal(y.detach(), torch.arange(4.0)) and torch.equal(x.grad, torch.full((4,), total))
    # g: forward all-reduce, backward identity
    x = torch.full((2,), float(rank + 1), requires_grad=True)
    y = tp.reduce_from(x * 1.0)
    (2 * y).sum().backward()
    assert torch.equal(y.detach(), torch.full((2,), total)) and torch.equal(x.grad, torch.full((2,), 2.0))
    # gather_last: forward concat, backward this rank's slice
    x = torch.full((2, 3), float(rank), requires_grad=True)
    y = tp.gather_last(x)
    wt = torch.arange(3.0 * w)
    (y * wt).sum().backward()
    assert y.shape == (2, 3 * w) and torch.equal(x.grad, wt[3 * rank:3 * rank + 3].expand(2, 3))
    # column -> row parallel pair == the full two linears, forward and input gradient
    torch.manual_seed(0)
    lin1, lin2 = nn.Linear(8, 4 * w), nn.Linear(4 * w, 8)
    x = torch.randn(3, 8, requires_grad=True)
    lin2(torch.relu(lin1(x))).square().sum().backward()
    ref_out, ref_grad = lin2(torch.relu(lin1(x))).detach(), x.grad.clone()
    cut = slice(4 * rank, 4 * rank + 4)
    col, row = ColumnParallelLinear.from_linear(lin1, cut), RowParallelLinear.from_linear(lin2, cut)
    x2 = x.detach().clone().requires_grad_()
    out = row(torch.relu(col(x2)))
    out.square().sum().backward()
    assert _rel(out, ref_out) <= TOL and _rel(x2.grad, ref_grad) <= TOL
    gathered = ColumnParallelLinear.from_linear(lin1, cut, gather_output=True)(x.detach())
    assert _rel(gathered, lin1(x).detach()) <= TOL
    return True


def _adapter(spec, placement):  # noqa: ANN001, ANN202
    from kvt.models.gqa import GqaAdapter, load_text_model

    model, dmap = load_text_model(spec, placement, dtype=torch.float32)
    return GqaAdapter.from_model(spec, model, dmap, placement)


def _model(rank: int, root: str, name: str) -> dict[str, float]:
    """One rank: the unsharded fp32 model (TP1) and this rank's shard; errors of the sharded logits, slots and prefix
    gradients against TP1."""
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.models.base import Placement
    from tests.fixtures.tiny_models import build

    fx = build(name, Path(root))
    ref, sh = _adapter(fx.spec, Placement(devices=("cpu",))), _adapter(fx.spec, tp_placement())
    plan = sh.tp
    assert plan is not None and ref.tp is None
    hd = ref.head_dim
    assert (sh.n_heads, sh.n_kv) == (ref.n_heads // tp.world, max(1, ref.n_kv // tp.world))
    assert sh.cache.slot("k").width == sh.n_kv * hd and sh.cache.slot("k").heads == sh.n_kv
    cols = slice(plan.kv.start * hd, plan.kv.stop * hd)
    errs: dict[str, float] = {}
    total, prefix = 40, 24
    ids = fx.ids(total, seed=3)[None]
    pos = torch.arange(total)[None]
    r = ref.forward(ids, ref.new_cache(1), position_ids=pos, logits_to_keep=0)
    s = sh.forward(ids, sh.new_cache(1), position_ids=pos, logits_to_keep=0)
    errs["logits"] = _rel(s.logits, r.logits)
    rs, ss = ref.to_slots(r.cache), sh.to_slots(s.cache)
    for k in ("k", "v"):
        for layer, (a, b) in enumerate(zip(rs[k], ss[k], strict=True)):
            errs[f"slot {k}{layer}"] = _rel(b, a[..., cols])
            if tp.world <= ref.n_kv:   # gathered heads == the whole cache
                errs[f"gathered {k}{layer}"] = _rel(tp.all_gather(b, dim=-1), a)
    # gradients through a frozen prefix (the stage-2 student pattern): local slot grads == TP1's columns (summed over
    # the ranks holding a replicated KV head)
    with torch.no_grad():
        pre = ref.to_slots(ref.forward(ids[:, :prefix], ref.new_cache(1), position_ids=pos[:, :prefix]).cache)
    grads = []
    for a, mine in ((ref, False), (sh, True)):
        a.train_mode = True
        leaf = {k: [(t[..., cols] if mine else t).detach().clone().requires_grad_() for t in pre[k]] for k in pre}
        cache = a.from_slots(leaf, positions=pos[0, :prefix], dtype=torch.float32, frozen=True)
        out = a.forward(ids[:, prefix:], cache, position_ids=pos[:, prefix:], logits_to_keep=0)
        out.logits.float().logsumexp(-1).sum().backward()
        grads.append(leaf)
    owners = torch.tensor([kv_slice(ref.n_kv, tp.world, r).start for r in range(tp.world)])
    for k in ("k", "v"):
        for layer, (a, b) in enumerate(zip(grads[0][k], grads[1][k], strict=True)):
            every = tp.all_gather(b.grad[None], dim=0)                     # [world, B, T, n_kv_local * hd]
            summed = every[owners == plan.kv.start].sum(0) if tp.world > ref.n_kv else b.grad
            errs[f"grad {k}{layer}"] = _rel(summed, a.grad[..., cols])
    return errs


# ------------------------------------------------------------------------------------------------- tests
def test_head_slices() -> None:
    assert [kv_slice(8, 4, r) for r in range(4)] == [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]
    assert [q_slice(32, 8, 4, r) for r in range(4)] == [slice(0, 8), slice(8, 16), slice(16, 24), slice(24, 32)]
    assert [kv_slice(2, 4, r) for r in range(4)] == [slice(0, 1), slice(0, 1), slice(1, 2), slice(1, 2)]
    assert [q_slice(4, 2, 4, r) for r in range(4)] == [slice(r, r + 1) for r in range(4)]
    with pytest.raises(ValueError):
        kv_slice(8, 3, 0)
    with pytest.raises(ValueError):
        q_slice(12, 4, 8, 0)


def test_collectives() -> None:
    assert spawn(_collectives, 2, "gloo", threads=THREADS) == [True, True]


def test_graph_replay_settles_before_the_next_eager_collective(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without NCCL graph mixing support an eager collective must not overlap a replayed graph: the stream a replay
    was reported on is synchronized once, by the next un-captured collective; never at world 1 / without NCCL."""
    from kvt.dist import group

    class Stream:
        syncs = 0

        def synchronize(self) -> None:
            Stream.syncs += 1

    g = group.TensorParallel()
    g.graph_launched()                                   # world 1: nothing to wait for
    assert not group._graph_stream
    monkeypatch.setattr(group, "_dist", lambda: type("D", (), {"all_reduce": staticmethod(lambda t: t)}))
    group._graph_stream[:] = [Stream()]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    group._all_reduce_(torch.zeros(1))                   # captured into a graph: no sync
    assert Stream.syncs == 0 and group._graph_stream
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    group._all_reduce_(torch.zeros(1))
    group._all_reduce_(torch.zeros(1))
    assert Stream.syncs == 1 and not group._graph_stream
    assert group.NCCL_ENV == {"NCCL_GRAPH_MIXING_SUPPORT": "0"}
    monkeypatch.setenv("NCCL_GRAPH_MIXING_SUPPORT", "1")   # the caller's setting wins
    group._nccl_env()
    assert os.environ["NCCL_GRAPH_MIXING_SUPPORT"] == "1"


@pytest.mark.parametrize("name", ["qwen3", "mistral3"])
def test_tp2_equals_tp1(tiny_root: Path, name: str) -> None:
    for rank, errs in enumerate(spawn(_model, 2, "gloo", str(tiny_root), name, threads=THREADS)):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"


def test_tp4_replicates_kv_heads(tiny_root: Path) -> None:
    """4 ranks on 4 query / 2 KV heads: each KV head on two ranks; gradients of a shared head add up."""
    for rank, errs in enumerate(spawn(_model, 4, "gloo", str(tiny_root), "qwen3", threads=2)):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"


def test_world1_is_untouched(tiny_root: Path) -> None:
    """Outside a group: ``tp_placement`` loads the whole model on the CPU, no hooks, no shard, identity collectives."""
    from kvt.dist import tp
    from kvt.dist.shard import shard_gqa_model, tp_placement
    from kvt.models.base import Placement
    from tests.fixtures.tiny_models import build

    fx = build("qwen3", tiny_root)
    a, b = _adapter(fx.spec, Placement(devices=("cpu",))), _adapter(fx.spec, tp_placement())
    assert b.tp is None and shard_gqa_model(b.model) is None and b.cache == a.cache
    ids = fx.ids(12, seed=1)[None]
    pos = torch.arange(12)[None]
    la = a.forward(ids, a.new_cache(1), position_ids=pos, logits_to_keep=0).logits
    lb = b.forward(ids, b.new_cache(1), position_ids=pos, logits_to_keep=0).logits
    assert torch.equal(la, lb)
    x = torch.ones(2, requires_grad=True)
    assert tp.copy_to(x) is x and tp.reduce_from(x) is x and tp.gather_last(x) is x and tp.agree_min(3) == 3


def test_tp_layout(tiny_root: Path) -> None:
    from kvt.models.placement import GB, Gpus, LayoutError, TpDims, pair_layout, tp_layout
    from tests.fixtures.tiny_models import build

    def gqa(n_q: int, rep: float = 0.0) -> TpDims:
        return TpDims(n_q=n_q, replicated_bytes=rep, heads=(("attention", n_q, 8),), kv_heads=8)

    spec = build("qwen3", tiny_root).spec
    big = replace(spec, name="big", weight_gb=256.0, geometry={"layers": 88, "kv_heads": 8, "head_dim": 128})
    small = replace(spec, name="small", weight_gb=3.4, geometry={"layers": 28, "kv_heads": 8, "head_dim": 128})
    b300x2, h200x4 = Gpus(2, 288 * GB), Gpus(4, 141 * GB)
    one = tp_layout(small, small, b300x2, 32768, train=True, dims=gqa(32))
    assert one == pair_layout(small, small, Gpus(1, 288 * GB), 32768, train=True) and one.tp == 1
    lay = tp_layout(small, big, b300x2, 32768, train=True, dims=gqa(96, 6.4 * GB))
    assert (lay.tp, lay.gpus, lay.source, lay.receiver) == (2, 2, (0, 1), (0, 1)) and "tensor parallel 2" in str(lay)
    assert tp_layout(None, big, h200x4, 32768, train=False, dims=gqa(96, 6.4 * GB)).tp == 4
    assert tp_layout(small, big, b300x2, 32768, train=True, dims=gqa(96), degree="off").tp == 1
    assert tp_layout(small, big, b300x2, 32768, train=True, dims=gqa(96), degree=3).tp == 2   # clamped to the pod
    assert tp_layout(None, big, h200x4, 32768, train=False, dims=gqa(96, 6.4 * GB), degree=8).tp == 4
    with pytest.raises(LayoutError):
        tp_layout(small, big, Gpus(1, 141 * GB), 32768, train=True, dims=gqa(96))
    mapped = tp_layout(small, small, b300x2, 32768, train=False, dims=gqa(32), fixed=300 * GB)   # the map counts
    assert mapped.gpus == 2 and "map" in mapped.note


def test_speed_knob_never_keyed() -> None:
    from kvt.config.keys import FORBIDDEN_FIELDS
    from kvt.config.schema import ConfigError, SpeedConfig

    assert SpeedConfig().tensor_parallel == "auto"    # since the 4x H200 validation (docs/TP_VALIDATION.md)
    assert SpeedConfig(tensor_parallel=4).tensor_parallel == 4 and SpeedConfig(tensor_parallel="off")
    assert SpeedConfig(fit_tensor_parallel=2).fit_tensor_parallel == 2
    with pytest.raises(ConfigError):
        SpeedConfig(tensor_parallel=0)
    with pytest.raises(ConfigError):
        SpeedConfig(tensor_parallel="on")
    assert "tensor_parallel" in FORBIDDEN_FIELDS
    assert "fit_tensor_parallel" in FORBIDDEN_FIELDS
