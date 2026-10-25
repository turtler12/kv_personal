"""The causal token window ``stage1.token_features = "embed_win"`` (``kvt.maps.tokfeat``) on a toy GQA pair:

* the formula ``[E_t, E_{t-1}, mean E_{t-2..t-5}, mean E_{t-6..t-13}, mean E_{t-14..t-29}]`` vs a numpy reference
  (bitwise: same float32 lag order), at every start / capture stride, at packed resets and in left-padded rows, in
  column blocks, for float32 and bfloat16 tables; its first two blocks are bitwise ``embed_t_tm1``;
* ``embed_t_tm1`` and ``none`` unchanged: the default ``features`` call is still ``[E_t, E_{t-1}]`` (a direct loop) and
  configs / groups without the knob serialise as before; the window gets its own slot, width and groups;
* the fit with the window == the explicit float64 ridge of ``[band KV features | numpy window features]`` (moments,
  solve, held-out NRMSE through the slot-cache pieces);
* every application path supplies the same window, exactly: ``bridge.source_slots`` / ``packed_source_slots`` /
  ``mapped_prefix``, ``MappedPrefix.pieces`` (pieces of 7 tokens: the window reads the ids before each piece),
  ``Lookup.pieces`` in chunks at strides 1-3, the stage-2 ``TrainableMap`` at init, the map round trip.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from stage1_helpers import SPEED, context, docset, gqa_pair, strided

from kvt.config.keys import plain
from kvt.config.schema import DocSetConfig, LowRankAdapter, ReldepthRidgeConfig
from kvt.maps import bridge, tokfeat
from kvt.maps.artifact import SlotMap
from kvt.methods.base import stage1_plugin
from kvt.methods.ridge import stage1_rules
from kvt.stats.base import SHARED_LAYER, FeatureGroup
from kvt.stats.capture import Lookup, capture_moments
from kvt.store.checkpoint import Checkpoint

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
KIND = "embed_win"
SLOT = "tokwin"
WIN = ((0, 0), (1, 1), (2, 5), (6, 13), (14, 29))   # written out here, not read from kvt.maps.tokfeat
LONG = (96, 90, 100)


def np_window(emb: torch.Tensor, ids: list[int], cols, positions: list[int] | None = None) -> torch.Tensor:  # noqa: ANN001
    """[len(cols), 5d] by a numpy loop: lag j of column c counts iff position(c) >= j; a mean block = float32 sum in
    ascending lag order / count (zeros when none), rounded to the table dtype."""
    table = emb.detach().float().numpy()
    d = table.shape[1]
    rows = []
    for c in cols:
        p = c if positions is None else positions[c]
        blocks = []
        for lo, hi in WIN:
            if lo == hi:
                blocks.append(table[ids[c - lo]] if p >= lo else np.zeros(d, np.float32))
                continue
            acc, n = np.zeros(d, np.float32), 0
            for j in range(lo, hi + 1):
                if p >= j:
                    acc = acc + table[ids[c - j]]
                    n += 1
            blocks.append(acc / np.float32(n) if n else np.zeros(d, np.float32))
        rows.append(np.concatenate(blocks))
    out = torch.from_numpy(np.stack(rows)) if rows else torch.zeros(0, len(WIN) * d)
    return out.to(emb.dtype)


def ref_tm1(emb: torch.Tensor, ids: list[int], cols, positions: list[int] | None = None) -> torch.Tensor:  # noqa: ANN001
    """[len(cols), 2d] ``embed_t_tm1`` by a direct loop (as tests/stage1/test_token_features.py)."""
    rows = []
    for c in cols:
        pos = c if positions is None else positions[c]
        prev = emb[ids[c - 1]] if pos > 0 else torch.zeros_like(emb[0])
        rows.append(torch.cat([emb[ids[c]], prev]))
    return torch.stack(rows)


# ------------------------------------------------------------------------------------------------- the formula
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_window_formula_strides_resets_and_blocks(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(50, 6, generator=g).to(dtype)
    T = 75
    ids = [int(v) for v in torch.randint(0, 50, (T,), generator=g)]
    t = torch.tensor([ids])
    for start, stride in ((0, 1), (0, 3), (4, 2), (31, 1), (29, 5)):
        cols = range(start, T, stride)
        got = tokfeat.features(emb, t, torch.tensor(list(cols)), kind=KIND)[0]
        assert got.dtype == dtype and got.shape == (len(cols), 30)
        assert torch.equal(got, np_window(emb, ids, cols)), (start, stride)
        assert torch.equal(got[:, :12], tokfeat.features(emb, t, torch.tensor(list(cols)))[0])   # == embed_t_tm1
    # three packed sequences (the third longer than the window)
    pos = list(range(9)) + list(range(3)) + list(range(T - 12))
    got = tokfeat.features(emb, t, torch.arange(T), torch.tensor([pos]), kind=KIND)[0]
    assert torch.equal(got, np_window(emb, ids, range(T), pos))
    assert torch.equal(got[9, 6:], torch.zeros(24, dtype=dtype)) and torch.equal(got[12, 6:], torch.zeros(24, dtype=dtype))
    assert torch.equal(got[10, 12:], torch.zeros(18, dtype=dtype))         # one token back only: the means are empty
    # left-padded rows [B, T]: pads at position 0 (clamped), then the row's tokens from 0
    pads = (5, 0)
    pos2 = torch.tensor([[0] * p + list(range(T - p)) for p in pads])
    ids2 = torch.cat([t, t.flip(1)])
    got = tokfeat.features(emb, ids2, torch.arange(T), pos2, kind=KIND)
    for b in range(2):
        assert torch.equal(got[b], np_window(emb, ids2[b].tolist(), range(T), pos2[b].tolist())), b
    assert torch.equal(got[0, :6, 6:], torch.zeros(6, 24, dtype=dtype))   # pads and the first token: E_t only
    # column blocks: the same values at any block size
    monkeypatch.setattr(tokfeat, "_COLS", 7)
    assert torch.equal(tokfeat.features(emb, t, torch.arange(2, T, 2), kind=KIND)[0], np_window(emb, ids, range(2, T, 2)))
    assert tokfeat.features(emb, t, torch.arange(0), kind=KIND).shape == (1, 0, 30)


def test_embed_t_tm1_and_none_unchanged() -> None:
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(50, 6, generator=g)
    ids = [int(v) for v in torch.randint(0, 50, (13,), generator=g)]
    t = torch.tensor([ids])
    for cols in (range(13), range(0, 13, 3), range(4, 13, 2)):
        c = torch.tensor(list(cols))
        assert torch.equal(tokfeat.features(emb, t, c)[0], ref_tm1(emb, ids, cols))
        assert torch.equal(tokfeat.features(emb, t, c, kind="embed_t_tm1")[0], ref_tm1(emb, ids, cols))
    pos = [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4, 5]
    assert torch.equal(tokfeat.features(emb, t, torch.arange(13), torch.tensor([pos]))[0], ref_tm1(emb, ids, range(13), pos))
    assert tokfeat.KINDS["embed_t_tm1"] == "tok" and tokfeat.width("embed_t_tm1", 2048) == 4096
    # keys: no knob -> no field; embed_t_tm1 -> the same groups as before; embed_win -> its own slot and widths
    grp = FeatureGroup(name="k", slots=("k",), layers=(0, 1), widths=(16,))
    assert plain(grp) == {"name": "k", "slots": ["k"], "layers": [0, 1], "widths": [16]}
    assert "token_features" not in plain(ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False,
                                                             intercept={"*": "none"}))
    (gt,) = tokfeat.with_tokens((grp,), "embed_t_tm1", 5)
    assert plain(gt) == {"name": "k+tok", "slots": ["k"], "layers": [0, 1], "widths": [16], "shared": ["tok"],
                         "shared_widths": [10]}
    on = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    assert plain(on)["token_features"] == KIND
    (gw,) = tokfeat.with_tokens((grp,), KIND, 5)
    assert plain(gw) == {"name": "k+tokwin", "slots": ["k"], "layers": [0, 1], "widths": [16], "shared": ["tokwin"],
                         "shared_widths": [25]}
    assert gw.n_features == 57 and gw.index(((1, "k"), (0, SLOT))).tolist() == [*range(16, 32), *range(32, 57)]
    assert tokfeat.width(KIND, 2048) == 10240 and tokfeat.lookback(KIND) == 29 and tokfeat.lookback("embed_t_tm1") == 1
    with pytest.raises(ValueError, match="unknown token_features"):
        tokfeat.width("embed_win3", 4)


def test_enable_refuses_a_second_kind_and_sizes_the_slot() -> None:
    src, _ = tok_pair()
    tokfeat.enable(src, KIND)
    assert tokfeat.kind_of(src) == KIND and tokfeat.token_bytes(src) == 5 * 24 * 4   # fp32 toy table
    with pytest.raises(ValueError, match="already has token features"):
        tokfeat.enable(src, "embed_t_tm1")
    from kvt.train.batching import stage2_token_bytes

    plain_src, _ = gqa_pair()
    assert stage2_token_bytes(src, "source") == stage2_token_bytes(plain_src, "source") + 5 * 24 * 4


# ------------------------------------------------------------------------------------------------- the fit
def tok_pair():  # noqa: ANN201
    src, tgt = gqa_pair()
    src.model.get_input_embeddings = lambda: src.model.embed     # the toy LM's table under the HF accessor
    return src, tgt


def win_context(src, tgt, docs, root: Path):  # noqa: ANN001, ANN201
    ctx = context(src, tgt, docs, root)
    groups = tokfeat.with_tokens(ctx.groups, KIND, int(src.model.embed.weight.shape[1]))
    tokfeat.enable(src, KIND)
    cache: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in cache:
            cache["m"] = capture_moments(src, tgt, docs, ctx.routing, groups, stride=DOCS.stride, target_cov=False,
                                         ckpt=Checkpoint("win-moments", {"t": 1}, root=root / "mom-win"), speed=SPEED,
                                         log=lambda s: None)
        return cache["m"]

    ctx.groups, ctx.moments = groups, moments
    return ctx


def _design(src, docs, which: str, stride: int, inputs) -> torch.Tensor:  # noqa: ANN001
    """[N, p] float64 of bf16-rounded features: band KV blocks from the source's slots, the window from numpy."""
    rows = []
    for d, s in zip(getattr(docs, which), strided(src, docs, stride, which), strict=True):
        parts = []
        for layer, slot in inputs:
            if slot == SLOT:
                parts.append(np_window(src.model.embed.weight, list(d.ids), range(0, len(d.ids), stride)))
            else:
                parts.append(s[slot][layer][0])
        rows.append(torch.cat([p.to(torch.bfloat16).double() for p in parts], -1))
    return torch.cat(rows, 0)


def test_fit_equals_explicit_ridge_on_band_and_window(tmp_path: Path) -> None:
    src, tgt = tok_pair()
    docs = docset(8, 2, lengths=LONG)      # 8 x ~48 rows at stride 2 for 152 features: a well-posed toy design
    ctx = win_context(src, tgt, docs, tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    assert rec["token_features"] == KIND and tokfeat.map_kind(m) == KIND
    t_train = strided(tgt, docs, DOCS.stride, "train")
    worst_g = worst_p = 0.0
    for lm in m.layers:
        assert lm.inputs[-1] == (SHARED_LAYER, SLOT) and lm.d_in == 2 * 16 + 5 * 24
        x = _design(src, docs, "train", DOCS.stride, lm.inputs)
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double() for t in t_train])
        gm = ctx.moments().group_of(lm.target_slot)
        idx = gm.group.index(lm.inputs)
        pos = tgt.cache.slot(lm.target_slot).layers.index(lm.target_layer)
        G, C = gm.G[idx[:, None], idx[None, :]], gm.C[lm.target_slot][idx][:, pos * lm.d_out:(pos + 1) * lm.d_out]
        xx, xy = x.T @ x, x.T @ y
        worst_g = max(worst_g, float((G - xx).abs().max() / xx.abs().max()),
                      float((C - xy).abs().max() / xy.abs().max()))
        exact = torch.linalg.solve(xx + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), xy)   # float64 ridge
        pred, ref = x @ lm.W.double(), x @ exact
        worst_p = max(worst_p, float((pred - ref).norm() / ref.norm()))
    print(f"\ntoken-window fit vs the explicit float64 design: moments (G, C) max rel {worst_g:.2e}; predictions "
          f"x W rel {worst_p:.2e} vs the float64 ridge (the fit solves in {stage1_rules().fit.solve_dtype})")
    assert worst_g < 1e-6 and worst_p < 1e-3
    stride = stage1_rules().docs.select_stride      # held-out NRMSE: the select-doc pieces carry the same window
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    t_sel = strided(tgt, docs, stride, "select")
    for lm in m.layers:
        x = _design(src, docs, "select", stride, lm.inputs)
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double() for t in t_sel])
        e = float(((x.float() @ lm.W).double() - y).pow(2).sum())
        num[lm.target_slot] = num.get(lm.target_slot, 0.0) + e
        den[lm.target_slot] = den.get(lm.target_slot, 0.0) + float((y * y).sum())
    for s in num:
        assert rec["nrmse"][s] == pytest.approx(math.sqrt(num[s] / den[s]), rel=1e-5)


def _win_map(tmp_path: Path):  # noqa: ANN202
    src, tgt = tok_pair()
    docs = docset(4, 2, lengths=(70, 64, 81))
    ctx = win_context(src, tgt, docs, tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    m, _ = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    return src, tgt, docs, m


# ------------------------------------------------------------------------------------------------- applications
def test_application_paths_supply_the_same_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_SLOT_CACHE", "on")
    src, tgt, docs, m = _win_map(tmp_path)
    emb = src.model.embed.weight.detach()
    ids = list(docs.select[0].ids)
    assert len(ids) > 60
    t = torch.tensor([ids])
    want = np_window(emb, ids, range(len(ids)))
    sl = bridge.source_slots(src, t)                                       # whole prefill
    assert torch.equal(sl[SLOT][SHARED_LAYER][0], want) and "tok" not in sl
    sl2 = bridge.source_slots(src, t, stride=3)                            # a strided prefill
    assert torch.equal(sl2[SLOT][SHARED_LAYER][0], np_window(emb, ids, range(0, len(ids), 3)))
    plain_src, _ = gqa_pair()                                              # no switch: no slot, and the map refuses
    assert SLOT not in bridge.source_slots(plain_src, t)
    with pytest.raises(KeyError, match=SLOT):
        bridge.mapped_prefix(plain_src, tgt, m, t, map_dtype=torch.float32)
    cache = bridge.mapped_prefix(src, tgt, m, t, map_dtype=torch.float32)  # eval prefix == the map by hand
    got = tgt.to_slots(cache)
    manual = m.apply({**src.to_slots(src.prefill(t).cache), SLOT: [want[None], None]}, dtype=torch.float32)
    ref = tgt.to_slots(tgt.from_slots(manual, positions=torch.arange(len(ids)), dtype=tgt.dtype, frozen=False))
    for s in ("k", "v"):
        for a, b in zip(got[s], ref[s], strict=True):
            assert torch.equal(a, b)
    # piecewise eval prefix: source pieces of 7 tokens; each piece's window reads the ids before it (exact)
    from kvt.evals.arms import MappedPrefix

    seen: list[torch.Tensor] = []
    real_attach = tokfeat.attach

    def spy(*a, **k):  # noqa: ANN002, ANN003, ANN202
        out = real_attach(*a, **k)
        seen.append(out[SLOT][SHARED_LAYER][0])
        return out

    monkeypatch.setattr(tokfeat, "attach", spy)
    mp = MappedPrefix(key="d", ids=tuple(ids), source=src, slot_map=m, map_dtype="fp32")
    orig = src.capture_chunks
    src.capture_chunks = lambda i, stride, chunk: orig(i, stride=stride, chunk=7)   # type: ignore[method-assign]
    pieces = list(mp.pieces(tgt, chunk=5))
    src.capture_chunks = orig  # type: ignore[method-assign]
    monkeypatch.setattr(tokfeat, "attach", real_attach)
    assert len(seen) == math.ceil(len(ids) / 7) and torch.equal(torch.cat(seen), want)
    whole = tgt.to_slots(mp.build(tgt))
    for s in ("k", "v"):
        for layer in range(3):
            cat = torch.cat([tgt.to_slots(p)[s][layer] for p in pieces], dim=1)
            scale = float(whole[s][layer].abs().max())   # a chunked source prefill: float noise only
            assert float((cat - whole[s][layer]).abs().max()) <= 1e-5 * scale
    # the stage-1 lookup in chunks (moments capture stride / held-out pass): every piece's rows, captured or read
    for stride in (1, 2, 3):
        lk = Lookup(src, stride)
        for _ in range(2):
            rows = torch.cat([p[SLOT][SHARED_LAYER][0] for p in lk.pieces(ids, 8)])
            assert torch.equal(rows, np_window(emb, ids, range(0, len(ids), stride))), stride
        assert lk.hits >= 1
        whole_doc = lk.slots([docs.select[0]])[0]
        assert torch.equal(whole_doc[SLOT][SHARED_LAYER][0], np_window(emb, ids, range(0, len(ids), stride)))
    # packed stage-2 sources (bridge.packed_source_slots' attach: flat ids + per-sequence positions; the toy adapter
    # cannot pack, tests/tp/test_tokfeat_tp.py runs the real one): the window resets at each sequence
    a_ids, b_ids = list(docs.select[0].ids), list(docs.select[1].ids)
    pos = torch.cat([torch.arange(len(a_ids)), torch.arange(len(b_ids))])[None]
    flat = {"k": [torch.zeros(1, len(a_ids) + len(b_ids), 2)] * 2}
    packed = tokfeat.attach(flat, src, torch.tensor([a_ids + b_ids]), positions=pos)
    assert torch.equal(packed[SLOT][SHARED_LAYER][0], torch.cat([np_window(emb, a_ids, range(len(a_ids))),
                                                                  np_window(emb, b_ids, range(len(b_ids)))]))
    packed = sl       # the trainable map at init == the base map on the source's slots
    from kvt.maps.trainable import TrainableMap

    tm = TrainableMap(m, LowRankAdapter(rank=4, init_std=0.02, alpha=None, train_means=False), ("k", "v"))
    y_t, y_b = tm(packed), m.apply(packed, dtype=torch.float32)
    for s in ("k", "v"):
        for x, y in zip(y_t[s], y_b[s], strict=True):
            assert float((x.detach() - y).abs().max()) <= 1e-4 * float(y.abs().max())
    assert tokfeat.map_kind(tm.fold()) == KIND


def test_attach_left_padded_batch_and_offsets() -> None:
    src, _ = tok_pair()
    tokfeat.enable(src, KIND)
    emb = src.model.embed.weight.detach()
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(4, 61, (2, 40), generator=g)
    pos = torch.tensor([[0, 0, 0] + list(range(37)), list(range(40))])
    slots = {"k": [torch.zeros(2, 40, 2)] * 2}
    got = tokfeat.attach(slots, src, ids, positions=pos)[SLOT][SHARED_LAYER]
    for b in range(2):
        assert torch.equal(got[b], np_window(emb, ids[b].tolist(), range(40), pos[b].tolist()))
    # a piece of rows 31.. at stride 2 (start = an absolute column): the window reaches back before the piece
    one = ids[1:]
    part = {"k": [torch.zeros(1, 4, 2)] * 2}
    got = tokfeat.attach(part, src, one, start=31, stride=2)[SLOT][SHARED_LAYER][0]
    assert torch.equal(got, np_window(emb, one[0].tolist(), range(31, 39, 2)))
    with pytest.raises(ValueError, match="outside"):
        tokfeat.attach({"k": [torch.zeros(1, 6, 2)] * 2}, src, one, start=31, stride=2)


def test_map_round_trips_with_window_inputs(tmp_path: Path) -> None:
    _src, _tgt, _docs, m = _win_map(tmp_path)
    m.save(tmp_path / "m.safetensors")
    back = SlotMap.load(tmp_path / "m.safetensors")
    assert back.digest() == m.digest() and tokfeat.map_kind(back) == KIND
    assert all(lm.inputs[-1] == (SHARED_LAYER, SLOT) for lm in back.layers)
