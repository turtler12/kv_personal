"""Adapter-agnostic checks of token-identity features (``kvt.maps.tokfeat``, ``stage1.token_features``) for any toy or
tiny source / receiver pair: the same checks tests/stage1/test_token_features.py runs on the toy GQA pair, shared by the
Qwen3.5 (``qwen3_5``) and GLM (``mla_dsa``) source tests (lily-merge 2026-10-23: token features lifted beyond GQA).

* :func:`check_fit`: the fit with the knob == an explicit float64 design ``[band features | E[id_t], E[id_t-1]]``
  (moments G / C, the solve, the held-out NRMSE), the token columns computed here from the embedding table;
* :func:`check_paths`: ``bridge.source_slots`` (and ``packed_source_slots`` when the source packs), ``mapped_prefix``,
  ``MappedPrefix.pieces`` across piece boundaries and ``Lookup.pieces`` supply the same features; ``TrainableMap`` at
  init == the base map.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from kvt.config.schema import DocSetConfig, LowRankAdapter, ReldepthRidgeConfig
from kvt.data.base import DocSet
from kvt.maps import bridge, tokfeat
from kvt.maps.artifact import SlotMap
from kvt.methods.base import stage1_plugin
from kvt.methods.ridge import stage1_rules
from kvt.stats.base import SHARED_LAYER
from kvt.stats.capture import Lookup, capture_moments
from kvt.store.checkpoint import Checkpoint
from tests.stage1.stage1_helpers import SPEED, context, strided

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
KIND = "embed_t_tm1"


def emb_of(src) -> torch.Tensor:  # noqa: ANN001
    return tokfeat.table(src).detach()


def ref_tokens(emb: torch.Tensor, ids: list[int], cols: range, positions: list[int] | None = None) -> torch.Tensor:
    """[len(cols), 2d] by a direct loop over the columns (zero previous token at position 0)."""
    rows = []
    for c in cols:
        pos = c if positions is None else positions[c]
        prev = emb[ids[c - 1]] if pos > 0 else torch.zeros_like(emb[0])
        rows.append(torch.cat([emb[ids[c]], prev]))
    return torch.stack(rows)


def tok_context(src, tgt, docs: DocSet, root: Path):  # noqa: ANN001, ANN201
    """The stage-1 context of the pair with the token block in every group and the source switched on."""
    ctx = context(src, tgt, docs, root)
    hidden = int(emb_of(src).shape[1])
    groups = tokfeat.with_tokens(ctx.groups, KIND, hidden)
    tokfeat.enable(src, KIND)
    cache: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in cache:
            cache["m"] = capture_moments(src, tgt, docs, ctx.routing, groups, stride=DOCS.stride, target_cov=False,
                                         ckpt=Checkpoint("tok-moments", {"t": 1}, root=root / "mom-tok"), speed=SPEED,
                                         log=lambda s: None)
        return cache["m"]

    ctx.groups, ctx.moments = groups, moments
    return ctx


def fit(src, tgt, docs: DocSet, root: Path, nu: int):  # noqa: ANN001, ANN201
    ctx = tok_context(src, tgt, docs, root)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=nu, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    return ctx, m, rec


def _design(src, docs: DocSet, which: str, stride: int, inputs) -> torch.Tensor:  # noqa: ANN001
    """[N, p] float64 of bf16-rounded features: band blocks from the source's slots, the token block from the embedding
    table (independent of kvt.maps.tokfeat)."""
    emb = emb_of(src).cpu()
    rows = []
    for d, s in zip(getattr(docs, which), strided(src, docs, stride, which), strict=True):
        parts = []
        for layer, slot in inputs:
            if slot == "tok":
                parts.append(ref_tokens(emb, list(d.ids), range(0, len(d.ids), stride)))
            else:
                parts.append(s[slot][layer][0].cpu())
        rows.append(torch.cat([p.to(torch.bfloat16).double() for p in parts], -1))
    return torch.cat(rows, 0)


def check_fit(src, tgt, docs: DocSet, root: Path, *, nu: int, moments_tol: float = 1e-6,  # noqa: ANN001
              pred_tol: float = 1e-3, nrmse_rel: float = 1e-4) -> SlotMap:
    """The token-feature fit == the explicit float64 ridge on ``[band | tokens]``; returns the map."""
    ctx, m, rec = fit(src, tgt, docs, root, nu)
    assert rec["token_features"] == KIND
    hidden = int(emb_of(src).shape[1])
    t_train = strided(tgt, docs, DOCS.stride, "train")
    worst_g = worst_p = 0.0
    for lm in m.layers:
        assert lm.inputs[-1] == (SHARED_LAYER, "tok"), (lm.target_slot, lm.target_layer, lm.inputs)
        assert all(slot != "tok" for _, slot in lm.inputs[:-1])
        x = _design(src, docs, "train", DOCS.stride, lm.inputs)
        assert x.shape[1] == lm.d_in and lm.d_in > 2 * hidden
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].cpu().to(torch.bfloat16).double() for t in t_train])
        gm = ctx.moments().group_of(ctx.routing[lm.target_slot][0])   # the group of its routed source slot
        idx = gm.group.index(lm.inputs)
        pos = tgt.cache.slot(lm.target_slot).layers.index(lm.target_layer)
        G = gm.G[idx[:, None], idx[None, :]].cpu()
        C = gm.C[lm.target_slot][idx][:, pos * lm.d_out:(pos + 1) * lm.d_out].cpu()
        xx, xy = x.T @ x, x.T @ y
        worst_g = max(worst_g, float((G - xx).abs().max() / xx.abs().max()),
                      float((C - xy).abs().max() / xy.abs().max().clamp_min(1e-30)))
        exact = torch.linalg.solve(xx + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), xy)   # float64 ridge
        pred, ref = x @ lm.W.cpu().double(), x @ exact
        worst_p = max(worst_p, float((pred - ref).norm() / ref.norm().clamp_min(1e-30)))
    print(f"\ntoken-feature fit vs the explicit float64 design ({type(src).__name__}): moments max rel "
          f"{worst_g:.2e}; predictions rel {worst_p:.2e} (solve dtype {stage1_rules().fit.solve_dtype})")
    assert worst_g < moments_tol and worst_p < pred_tol
    # held-out NRMSE: the pass's select-doc pieces carry the same token features
    stride = stage1_rules().docs.select_stride
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    t_sel = strided(tgt, docs, stride, "select")
    for lm in m.layers:
        x = _design(src, docs, "select", stride, lm.inputs)
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].cpu().to(torch.bfloat16).double() for t in t_sel])
        e = float(((x.float() @ lm.W.cpu()).double() - y).pow(2).sum())
        num[lm.target_slot] = num.get(lm.target_slot, 0.0) + e
        den[lm.target_slot] = den.get(lm.target_slot, 0.0) + float((y * y).sum())
    for s in num:
        assert rec["nrmse"][s] == pytest.approx(math.sqrt(num[s] / den[s]), rel=nrmse_rel), s
    return m


def check_paths(src, tgt, docs: DocSet, m: SlotMap, *, plain_src, piece_tol: float = 1e-5,  # noqa: ANN001
                trainable_slots: tuple[str, ...] = ("k", "v"), prefix_tol: float = 0.0) -> None:
    """Every application path supplies the token features (module doc). ``plain_src``: the same source model without
    the switch (a map reading ``tok`` refuses it). ``prefix_tol``: ``mapped_prefix`` vs the map applied by hand,
    relative (0 = bitwise; Gemma maps its sliding slots on their tail rows only: fp32 GEMM tiling noise). A map
    reading no token features (``plain_src`` None; e.g. a Gemma-4 type-band map): the same paths, the token checks
    skipped."""
    tokens = plain_src is not None
    assert tokfeat.map_kind(m) == (KIND if tokens else None)
    emb = emb_of(src)
    ids = list(docs.select[0].ids)
    t = torch.tensor([ids])
    want = ref_tokens(emb.cpu(), ids, range(len(ids)))
    sl = bridge.source_slots(src, t)
    if tokens:
        assert torch.equal(sl["tok"][SHARED_LAYER][0].cpu(), want)
    if tokens and hasattr(src, "pack"):
        a, b = ids[:9], ids[9:20]
        packed = bridge.packed_source_slots(src, [a, b])["tok"][SHARED_LAYER][0].cpu()
        assert torch.equal(packed, torch.cat([ref_tokens(emb.cpu(), a, range(9)), ref_tokens(emb.cpu(), b, range(11))]))
    if tokens:
        assert "tok" not in bridge.source_slots(plain_src, t)
        with pytest.raises(KeyError, match="tok"):
            bridge.mapped_prefix(plain_src, tgt, m, t, map_dtype=torch.float32)
    # the eval prefix: mapped_prefix == the map applied to [source slots | explicit token features]
    got = tgt.to_slots(bridge.mapped_prefix(src, tgt, m, t, map_dtype=torch.float32))
    by_hand = src.to_slots(src.prefill(t.to(src.input_device)).cache)
    if tokens:
        by_hand["tok"] = [want[None].to(emb.device), *[None] * (len(sl["tok"]) - 1)]
    manual = m.apply(by_hand, dtype=torch.float32)
    ref = tgt.to_slots(tgt.from_slots(manual, positions=torch.arange(len(ids)), dtype=tgt.dtype, frozen=False))
    for s in got:
        for x, y in zip(got[s], ref[s], strict=True):
            assert (x is None) == (y is None), s
            if x is not None:
                assert torch.equal(x, y) if not prefix_tol else float((x - y).abs().max()) <= prefix_tol * (
                    float(y.abs().max()) or 1.0), s
    # piecewise eval prefix (paged decode): token features across piece boundaries
    from kvt.evals.arms import MappedPrefix

    mp = MappedPrefix(key="d", ids=tuple(ids), source=src, slot_map=m, map_dtype="fp32")
    orig = src.capture_chunks
    src.capture_chunks = lambda i, stride, chunk: orig(i, stride=stride, chunk=7)   # type: ignore[method-assign]
    pieces, off = [], 0
    try:
        for p in mp.pieces(tgt, chunk=5):      # each piece's cache sits at its absolute positions
            n = int(p.get_seq_length())
            pieces.append(tgt.to_slots(p, positions=torch.arange(off, off + n)[None]))
            off += n
    finally:
        src.capture_chunks = orig  # type: ignore[method-assign]
    assert len(pieces) > 2
    whole = tgt.to_slots(mp.build(tgt))
    for s, per in whole.items():
        for layer, w in enumerate(per):
            if w is None:
                continue
            cat = torch.cat([p[s][layer] for p in pieces], dim=1)[:, -w.shape[1]:]   # a window: the whole keeps its tail
            scale = float(w.abs().max()) or 1.0      # a chunked source prefill: float noise only
            assert float((cat - w).abs().max()) <= piece_tol * scale, (s, layer)
    # chunked whole build (padded decode): token features of each source range at its own columns (read back through
    # to_slots, so a receiver's streamed build, which records no DeltaNet inputs, is switched off: the joined path)
    src.capture_chunks = lambda i, stride, chunk: orig(i, stride=stride, chunk=7)   # type: ignore[method-assign]
    stream = "from_slot_stream" in vars(type(tgt))
    if stream:
        tgt.from_slot_stream = None  # type: ignore[assignment]
    try:
        chunked = tgt.to_slots(mp.build(tgt, 5))
    finally:
        src.capture_chunks = orig  # type: ignore[method-assign]
        if stream:
            del tgt.from_slot_stream
    for s, per in whole.items():
        for layer, w in enumerate(per):
            if w is not None:
                assert float((chunked[s][layer] - w).abs().max()) <= piece_tol * (float(w.abs().max()) or 1.0), \
                    (s, layer)
    # the stage-1 lookup in chunks (the held-out pass): every piece's token rows
    if tokens:
        lk = Lookup(src, 2)
        rows = torch.cat([p["tok"][SHARED_LAYER][0].cpu() for p in lk.pieces(ids, 8)])
        assert torch.equal(rows, ref_tokens(emb.cpu(), ids, range(0, len(ids), 2)))
    # stage 2: the trainable map at init (B = 0) is the base map on the same source slots
    from kvt.maps.trainable import TrainableMap

    tm = TrainableMap(m, LowRankAdapter(rank=4, init_std=0.02, alpha=None, train_means=False), trainable_slots)
    got_t, ref_t = tm(sl), m.apply(sl, dtype=torch.float32)
    for s in trainable_slots:
        for x, y in zip(got_t[s], ref_t[s], strict=True):
            if y is None:
                continue
            x, y = x.detach(), y.detach()
            assert float((x - y).abs().max()) <= 1e-4 * (float(y.abs().max()) or 1.0), s
    assert tokfeat.map_kind(tm.fold()) == (KIND if tokens else None)
