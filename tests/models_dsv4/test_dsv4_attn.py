"""The kvt DeepSeek-V4 attention (``kvt.models.dsv4_attn``) vs HF's own dense-masked eager attention on the tiny fp32
checkpoints (``dsv4_pro_sparse``: top-2 CSA blocks of up to 10, so the indexer picks a strict subset): logits and every
HF cache tensor of chunked prefills and continuations, slot and parameter gradients through a frozen (stage-2)
prefix under activation recompute (float64), the indexer's top-k, for the masked and the gathered compressed path at one-query
and multi-query pieces; and the teacher forward recording no rows."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

import pytest
import torch

from kvt.models import dsv4, dsv4_attn
from kvt.models.base import Placement
from kvt.models.dsv4 import REC_ATTR, Dsv4Adapter
from kvt.train.batching import PairObjective, Stage2Speed, recompute_layers
from kvt.train.teacher import TeacherCache
from tests.fixtures.tiny_models import TinyModel, build
from tests.models_dsv4.test_dsv4 import _hf_state
from tests.stage2.conftest import toy_examples

CPU = Placement(devices=("cpu",))
NAMES = ("dsv4_pro_sparse", "dsv4_pro", "dsv4_flash")
TOL = 1e-5
MODES = [(None, None), (True, 1), (True, 4096), (False, 1), (False, 4096)]
"""(FORCE_SPARSE, ATTN_PIECE_BYTES): the cost model at the default piece, each path at one-query / several-query
pieces."""


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny_attn")
    return {n: build(n, root) for n in NAMES}


def _load(f: TinyModel) -> Dsv4Adapter:
    a = Dsv4Adapter.load(f.spec, CPU)
    a.model.float()
    return a


@pytest.fixture(scope="module")
def models(fx: dict[str, TinyModel], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Dsv4Adapter]:
    root = tmp_path_factory.mktemp("roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(root / "hot"))
        mp.setenv("KVT_DURABLE", str(root / "durable"))
        return {n: _load(f) for n, f in fx.items()}


def _ids(f: TinyModel, n: int, seed: int = 0) -> torch.Tensor:
    return torch.tensor([[*f.start_ids, *f.ids(n - len(f.start_ids), seed).tolist()]])


@contextmanager
def _mode(a: Dsv4Adapter, sparse: bool | None, piece: int | None, hf: bool = False) -> Iterator[None]:
    old = dsv4_attn.FORCE_SPARSE, dsv4_attn.ATTN_PIECE_BYTES, dsv4_attn.INDEXER_PIECE_BYTES
    dsv4_attn.FORCE_SPARSE = sparse
    if piece is not None:
        dsv4_attn.ATTN_PIECE_BYTES = dsv4_attn.INDEXER_PIECE_BYTES = piece
    try:
        with dsv4_attn.hf_attention(a.model) if hf else nullcontext():
            yield
    finally:
        dsv4_attn.FORCE_SPARSE, dsv4_attn.ATTN_PIECE_BYTES, dsv4_attn.INDEXER_PIECE_BYTES = old


def _rel(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.float() - y.float()).abs().max() / y.float().abs().max().clamp_min(1e-12))


def _picks(a: Dsv4Adapter) -> tuple[list[torch.Tensor], list]:
    got: list[torch.Tensor] = []
    hooks = [layer.self_attn.compressor.indexer.register_forward_hook(lambda _m, _a, out: got.append(out.clone()))
             for layer in a.decoder_layers() if getattr(layer.self_attn.compressor, "indexer", None) is not None]
    return got, hooks


def _run(a: Dsv4Adapter, ids: torch.Tensor, n: int, chunk: int | None) -> dict:
    """Chunked prefill of ``ids[:, :n]`` then a continuation forward: logits, HF cache state, indexer picks."""
    picks, hooks = _picks(a)
    try:
        with torch.no_grad():
            pre = a.prefill(ids[:, :n], logits_to_keep=n, chunk=chunk)
            cont = a.forward(ids[:, n:], pre.cache, position_ids=torch.arange(n, ids.shape[1])[None],
                             logits_to_keep=0)
    finally:
        for h in hooks:
            h.remove()
    return {"logits": torch.cat([pre.logits, cont.logits], dim=1), "state": _hf_state(cont.cache), "picks": picks}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("sparse, piece", MODES)
@pytest.mark.parametrize("chunk", [None, 7])
def test_forward_equals_hf(models: dict, fx: dict, name: str, sparse: bool | None, piece: int | None,
                           chunk: int | None) -> None:
    a, f = models[name], fx[name]
    ids = _ids(f, 46, seed=2)
    with _mode(a, None, None, hf=True):
        want = _run(a, ids, 40, chunk)
    with _mode(a, sparse, piece):
        got = _run(a, ids, 40, chunk)
    assert _rel(got["logits"], want["logits"]) <= TOL, (name, _rel(got["logits"], want["logits"]))
    assert len(got["picks"]) == len(want["picks"]) and all(
        torch.equal(x, y) for x, y in zip(got["picks"], want["picks"], strict=True)), name
    if name == "dsv4_pro_sparse":       # the indexer picks a strict subset of the blocks
        assert any(p.shape[-1] < 40 // 4 and bool((p >= 0).all(-1).any()) for p in want["picks"])
    for i, (x, y) in enumerate(zip(got["state"], want["state"], strict=True)):
        assert x.keys() == y.keys()
        for k, u in x.items():
            v = y[k]
            if torch.is_tensor(u) or torch.is_tensor(v):
                assert u.shape == v.shape and _rel(u, v) <= TOL, (name, i, k)
            else:
                assert u == v, (name, i, k)


@pytest.fixture(scope="module")
def pro64(fx: dict[str, TinyModel], models: dict) -> Dsv4Adapter:
    """The sparse tiny V4-Pro in float64 (eager experts): fp32 gradients through a softmax sum in another order differ
    by ~1.5e-5 of their max, float64 shows the paths equal."""
    a = _load(fx["dsv4_pro_sparse"])
    a.model.double()
    for m in a.model.modules():
        if hasattr(m, "config"):
            m.config._experts_implementation = "eager"
    return a


@pytest.mark.parametrize("sparse, piece", MODES)
def test_stage2_grads_equal_hf(pro64: Dsv4Adapter, fx: dict, sparse: bool | None, piece: int | None) -> None:
    """Slot (input) and attention-parameter gradients through a frozen prefix under activation recompute."""
    a, f = pro64, fx["dsv4_pro_sparse"]
    n, k = 36, 8
    ids = _ids(f, n + k, seed=5)
    with torch.no_grad():
        slots = a.to_slots(a.prefill(ids[:, :n]).cache)
    trainable = {s.name for s in a.cache.slots if s.trainable}
    params = [p for layer in a.decoder_layers() for p in (layer.self_attn.sinks, layer.self_attn.q_b_proj.weight)]
    w = torch.randn(1, k, a.model.config.vocab_size, generator=torch.Generator().manual_seed(1), dtype=a.dtype)

    def grads(hf: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        leaf = {s: [None if x is None else x.detach().clone().requires_grad_(s in trainable) for x in per]
                for s, per in slots.items()}
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        try:
            with _mode(a, sparse, piece, hf=hf):
                cache = a.from_slots(leaf, positions=torch.arange(n), dtype=a.dtype, frozen=True)
                with recompute_layers(a.decoder_layers(), enabled=True):
                    logits = a.forward(ids[:, n:], cache, position_ids=torch.arange(n, n + k)[None],
                                       logits_to_keep=0).logits
                (logits * w).sum().backward()
            g = [x.grad for s in sorted(trainable) for x in leaf[s] if x is not None and x.grad is not None]
            return logits.detach(), g + [p.grad.clone() for p in params]
        finally:
            for p in params:
                p.requires_grad_(False)
                p.grad = None

    (l_hf, g_hf), (l_kvt, g_kvt) = grads(True), grads(False)
    assert _rel(l_kvt, l_hf) <= 1e-12
    assert len(g_kvt) == len(g_hf) and any(float(g.abs().max()) > 0 for g in g_hf)
    for i, (x, y) in enumerate(zip(g_kvt, g_hf, strict=True)):
        assert (x - y).abs().max() <= 1e-12 * max(float(y.abs().max()), 1e-6), i


def test_indexer_runs_without_grad(models: dict, fx: dict) -> None:
    """Under grad the indexer builds no graph (its top-k indices have no gradient path), the scorer's pieces agree."""
    a, f = models["dsv4_pro_sparse"], fx["dsv4_pro_sparse"]
    seen: list[bool] = []
    hooks = [layer.self_attn.compressor.indexer.scorer.register_forward_hook(
        lambda _m, _a, out: seen.append(out.requires_grad)) for layer in a.decoder_layers()
        if getattr(layer.self_attn.compressor, "indexer", None) is not None]
    p = a.decoder_layers()[2].self_attn.compressor.indexer.q_b_proj.weight
    p.requires_grad_(True)
    try:
        a.forward(_ids(f, 30), a.new_cache(), position_ids=torch.arange(30)[None])
    finally:
        p.requires_grad_(False)
        for h in hooks:
            h.remove()
    assert seen and not any(seen)
    sc = a.decoder_layers()[2].self_attn.compressor.indexer.scorer
    g = torch.Generator().manual_seed(3)
    q, kv, hs = (torch.randn(*s, generator=g) for s in ((1, 9, 4, 16), (1, 5, 16), (1, 9, sc.weights_proj.in_features)))
    with torch.no_grad():
        want = type(sc).forward(sc, q, kv, hs)
        with _mode(a, None, 1):
            got = sc.forward(q, kv, hs)
    assert got.shape == want.shape and _rel(got, want) <= TOL


def test_teacher_forward_records_no_rows(models: dict, fx: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage-2 teacher's prefill keeps no recorded rows and gives the same hidden states as a recorded one;
    record_inputs (stats, stage 1, held-out to_slots) is back on afterwards."""
    tgt, src = models["dsv4_pro"], models["dsv4_flash"]
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None,
                        speed=Stage2Speed(recompute=False, src_cache_bytes=0), device="cpu", memo_train=False)
    ex = toy_examples(1, seed=4, vocab=97, prefix=(30, 30), cont=(6, 6))[0]
    made: list[int] = []
    real = dsv4._Record

    class Counting(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args: object) -> None:
            made.append(1)
            super().__init__(*args)

    monkeypatch.setattr(dsv4, "_Record", Counting)
    off = obj._teacher_forward(ex)[0]
    assert not made and tgt.record_inputs
    with monkeypatch.context() as m:
        m.setattr(tgt, "unrecorded", nullcontext)
        on = obj._teacher_forward(ex)[0]
    assert made and torch.equal(on, off)
    with tgt.unrecorded(), torch.no_grad():
        assert not tgt.record_inputs
        cache = tgt.prefill(torch.tensor([list(ex.prefix)])).cache
    assert tgt.record_inputs and getattr(cache, REC_ATTR, None) is None


def test_capture_bytes_reads_this_ranks_heads(fx: dict) -> None:
    a = Dsv4Adapter.load(fx["dsv4_pro_sparse"].spec, CPU)
    kv, act = a.capture_bytes()
    assert kv > 0 and act > 0
    assert Dsv4Adapter.layout_only(a.spec).capture_bytes() == (kv, act)       # unsharded: the config's heads
    a.decoder_layers()[0].self_attn.num_heads //= 2                            # a rank's half of them
    assert a.capture_bytes()[0] == kv and a.capture_bytes()[1] < act


def test_cost_model() -> None:
    """V4-Pro geometry (512-dim K=V head, window 128, top-1024): the gather pays once a query sees enough blocks."""
    assert not dsv4_attn.sparse_cheaper(32, 512, 128, 1024, 4096)       # TP 4, 16k context
    assert dsv4_attn.sparse_cheaper(32, 512, 128, 1024, 16384)          # TP 4, 64k context
    assert dsv4_attn.sparse_cheaper(128, 512, 128, 1024, 8192)          # TP 1, 32k context
