"""Context taps (``ReldepthRidgeConfig.context_taps``, ``kvt.maps.taps``) on a toy GQA pair and a synthetic design:

* key neutrality: configs, feature groups and maps without taps serialise exactly as before; the config validates;
* a target that depends on the source feature one token back: the tapped ridge recovers it, the plain ridge cannot;
* the fit == an explicit float64 ridge on [x_t | x_{t-k} P] (P = top eigenvectors of the band's Sxx, computed here);
  ``context_rank`` = the full width == the uncompressed taps; untapped slots keep their maps;
* every application path supplies the same taps: whole prefill, streamed / chunked builds (carry across pieces),
  packed sequences (reset at each start), ``MappedPrefix.pieces``; the stage-1 lookup in pieces; save / load.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from stage1_helpers import SPEED, context, docset, gqa_pair

from kvt.config.keys import plain
from kvt.config.schema import ConfigError, DocSetConfig, LowRankAdapter, ReldepthRidgeConfig
from kvt.maps import bridge, taps
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import stage1_plugin
from kvt.methods.reldepth_ridge import tap_moments
from kvt.methods.ridge import ridge_from_moments
from kvt.models.base import CacheSpec, Slot, feature_groups
from kvt.stats.base import FeatureGroup
from kvt.stats.capture import Lookup, capture_moments, doc_slots
from kvt.stats.moments import MomentAccumulator, feeds
from kvt.store.checkpoint import Checkpoint

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=6, n_select=2, context_len=100, stride=2,
                    scan_limit=10, token_cap=0)
LONG = (96, 90, 100)
LAGS = (1, 2)


def cfg_of(rank: int = 0, lags: tuple[int, ...] = LAGS, slots: tuple[str, ...] = ("k",)) -> ReldepthRidgeConfig:
    on = {"context_taps": lags, "context_slots": slots, "context_rank": rank} if rank else {}
    return ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, **on)


def shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """[B, T, w] -> the rows k tokens back, zeros before the start (a direct reference)."""
    out = torch.zeros_like(x)
    out[:, k:] = x[:, :x.shape[1] - k]
    return out


def tap_context(src, tgt, docs, root: Path, slots=("k",)):  # noqa: ANN001, ANN201
    """A Stage1Context whose moments carry the taps of ``slots`` (as kvt.fit.fit_inputs builds them)."""
    ctx = context(src, tgt, docs, root)
    groups = taps.with_taps(ctx.groups, feeds(ctx.routing, ctx.groups), slots, LAGS)
    taps.enable(src, *taps.of_groups(groups))
    cache: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in cache:
            cache["m"] = capture_moments(src, tgt, docs, ctx.routing, groups, stride=DOCS.stride, target_cov=False,
                                         ckpt=Checkpoint("tap-moments", {"t": 1}, root=root / "mom-tap"), speed=SPEED,
                                         log=lambda s: None)
        return cache["m"]

    ctx.groups, ctx.moments = groups, moments
    return ctx


# ------------------------------------------------------------------------------------------------- keys / config
def test_keys_without_taps_are_unchanged_and_config_validates() -> None:
    g = FeatureGroup(name="k", slots=("k",), layers=(0, 1), widths=(16,))
    assert plain(g) == {"name": "k", "slots": ["k"], "layers": [0, 1], "widths": [16]}
    assert not {"context_taps", "context_slots", "context_rank"} & set(plain(cfg_of()))
    on = plain(cfg_of(8))
    assert (on["context_taps"], on["context_slots"], on["context_rank"]) == ([1, 2], ["k"], 8)
    lm = SlotLayerMap(target_layer=0, target_slot="k", inputs=((0, "k"),), heads=1, W=torch.ones(16, 4), x_mean=None,
                      y_mean=None)
    assert "proj_rank" not in lm.structure() and list(lm.tensors()) == ["W"]
    for bad in ({"context_taps": (2, 1), "context_slots": ("k",), "context_rank": 4},
                {"context_taps": (0,), "context_slots": ("k",), "context_rank": 4},
                {"context_taps": (1,), "context_slots": (), "context_rank": 4},
                {"context_taps": (1,), "context_slots": ("k",), "context_rank": 0},
                {"context_slots": ("k",)}, {"context_rank": 4}):
        with pytest.raises(ConfigError, match="context"):
            ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, **bad)


def test_recipes_load_with_tuples() -> None:
    from kvt.config.load import load_pair

    p = load_pair("qwen3.5-4b__qwen3.8-27b", maps=["sup1k_s1_tok_ctx124_r512"])
    s1 = p.maps["sup1k_s1_tok_ctx124_r512"].method.stage1
    assert (s1.context_taps, s1.context_slots, s1.context_rank) == ((1, 2, 4), ("k", "v"), 512)
    p = load_pair("gemma-4-e4b__gemma-4-31b", maps=["sup1k_s1_tad_nu4_tok_ctx1_r512"])
    s1 = p.maps["sup1k_s1_tad_nu4_tok_ctx1_r512"].method.stage1
    assert (s1.context_taps, s1.context_slots, s1.context_rank) == ((1,), ("k_g",), 512)


def test_group_layout_with_taps() -> None:
    g = FeatureGroup(name="k+tok", slots=("k",), layers=(0, 1), widths=(4,), shared=("tok",), shared_widths=(6,),
                     taps=(1, 3))
    assert g.base_features == 14 and g.n_features == 42
    assert g.blocks() == [("k", 0), ("k", 1), ("tok", 0), ("k@1", 0), ("k@1", 1), ("tok@1", 0), ("k@3", 0),
                          ("k@3", 1), ("tok@3", 0)]
    assert g.offset("tok", 0) == 8 and g.offset("k@1", 1) == 18 and g.offset("tok@3", 0) == 36
    assert g.index(((1, "k@3"),)).tolist() == list(range(32, 36))
    with pytest.raises(ValueError, match="no tap 2"):
        g.offset("k@2", 0)
    with pytest.raises(ValueError, match="strictly increasing"):
        FeatureGroup(name="k", slots=("k",), layers=(0,), widths=(4,), taps=(2, 1))


# ------------------------------------------------------------------------------------------------- streams
def _src(lags=LAGS, names=("a",)):  # noqa: ANN001, ANN202
    s = SimpleNamespace()
    taps.enable(s, lags, names)
    return s


def test_stream_pieces_equal_the_whole_and_packed_sequences_reset() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 23, 5, generator=g)
    slots = {"a": [x, None], "b": [x]}
    whole = taps.Stream(_src((1, 2, 4)))(slots)
    for k in (1, 2, 4):
        assert torch.equal(whole[f"a@{k}"][0], shift(x, k)) and whole[f"a@{k}"][1] is None
    assert "b@1" not in whole and whole["b"][0] is x
    st = taps.Stream(_src((1, 2, 4)))
    parts = [st({"a": [x[:, a:a + n], None], "b": [x[:, a:a + n]]}) for a, n in ((0, 3), (3, 1), (4, 9), (13, 10))]
    for k in (1, 2, 4):
        assert torch.equal(torch.cat([p[f"a@{k}"][0] for p in parts], 1), whole[f"a@{k}"][0])
    pos = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, *range(15)]])                    # three packed sequences
    got = taps.Stream(_src((1, 2)))({"a": [x]}, positions=pos)
    for k in (1, 2):
        want = torch.cat([shift(x[:, a:b], k) for a, b in ((0, 5), (5, 8), (8, 23))], 1)
        assert torch.equal(got[f"a@{k}"][0], want)
    assert taps.Stream(SimpleNamespace())(slots) is slots                         # off: the slots themselves
    with pytest.raises(KeyError, match="lack 'c'"):
        taps.Stream(_src(names=("c",)))(slots)


# ------------------------------------------------------------------------------------------------- synthetic recovery
def test_taps_recover_a_lag_one_dependence() -> None:
    """y_t = x_{t-1} A on a 2-layer source feature: the tapped ridge (rank = width) fits it, the plain one cannot."""
    w, q, T = 6, 4, 400
    src = CacheSpec(2, (Slot("a", w, 1, None, (0, 1)),))
    tgt = CacheSpec(1, (Slot("y", q, 1, None, (0,)),))
    route = {"y": ("a",)}
    groups = taps.with_taps(feature_groups(route, src), {"a": ["y"]}, ["y"], (1,))
    acc = MomentAccumulator(groups, route, tgt, target_cov=False, device="cpu")
    g = torch.Generator().manual_seed(3)
    A = torch.randn(w, q, generator=g)
    stream_src = _src((1,), ("a",))

    def doc() -> tuple[dict, dict]:
        xs = [torch.randn(1, T, w, generator=g) for _ in range(2)]
        s = taps.Stream(stream_src)({"a": xs})
        return {k: [v[:, ::2] for v in per] for k, per in s.items()}, {"y": [(shift(xs[0], 1) @ A)[:, ::2]]}

    for _ in range(4):
        acc.add(*doc())
    gm = acc.result(docs_sha="x", stride=2, n_docs=4).groups["a"]
    base = gm.group.index(((0, "a"), (1, "a")))
    sx, sy = doc()
    x = torch.cat([sx["a"][0], sx["a"][1]], -1)[0].double()
    xt = torch.cat([x, torch.cat([sx["a@1"][0], sx["a@1"][1]], -1)[0].double()], -1)
    y = sy["y"][0][0].double()

    def nrmse(pred: torch.Tensor) -> float:
        return float((pred - y).norm() / y.norm())

    W, _, _ = ridge_from_moments(gm, base, "y", 0, width=q, lam=1e-6, center=False, intercept=False,
                                 solve_dtype="float64")
    one, P, kept, total = tap_moments(gm, base, "y", 0, width=q, lags=(1,), rank=2 * w)
    Wt, _, _ = ridge_from_moments(one, torch.arange(one.G.shape[0]), "y", 0, width=q, lam=1e-6, center=False,
                                  intercept=False, solve_dtype="float64")
    d = 2 * w
    feats = torch.cat([xt[:, :d], xt[:, d:] @ P.double()], -1)
    plain_err, tap_err = nrmse(x @ W.double()), nrmse(feats @ Wt.double())
    print(f"\nlag-1 target: held-out NRMSE plain ridge {plain_err:.3f}, tapped ridge {tap_err:.2e} "
          f"(energy kept {kept / total:.3f})")
    assert plain_err > 0.9 and tap_err < 1e-2 and kept == pytest.approx(total)


# ------------------------------------------------------------------------------------------------- the fit
def _design(src, docs, which: str, stride: int, inputs, lags) -> torch.Tensor:  # noqa: ANN001
    """[N, d_x * (1 + taps)] float64 of bf16-rounded [x_t | x_{t-k} ...] built here from stride-1 source slots."""
    rows = []
    for d in getattr(docs, which):
        s = doc_slots(src, torch.tensor([list(d.ids)]), stride=1)
        x = torch.cat([s[slot][layer] for layer, slot in inputs], -1)
        x = torch.cat([x, *(shift(x, k) for k in lags)], -1)[0, ::stride]
        rows.append(x.to(torch.bfloat16).double())
    return torch.cat(rows, 0)


def _targets(tgt, docs, which: str, stride: int, slot: str, layer: int) -> torch.Tensor:  # noqa: ANN001
    return torch.cat([doc_slots(tgt, torch.tensor([list(d.ids)]), stride=stride)[slot][layer][0]
                      .to(torch.bfloat16).double() for d in getattr(docs, which)])


@pytest.mark.parametrize("rank", [8, 32])
def test_fit_equals_explicit_tapped_ridge(tmp_path: Path, rank: int) -> None:
    src, tgt = gqa_pair()
    docs = docset(6, 2, lengths=LONG)
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg_of(rank), tap_context(src, tgt, docs, tmp_path))
    assert rec["context_taps"]["taps"] == [1, 2] and rec["context_taps"]["slots"] == ["k"]
    worst = 0.0
    for lm in m.layers:
        if lm.target_slot != "k":
            assert lm.proj is None
            continue
        base = lm.inputs[:2]
        assert lm.inputs[2:] == tuple((layer, f"k@{k}") for k in LAGS for layer, _ in base)
        assert lm.taps == LAGS and tuple(lm.proj.shape) == (32, rank) and lm.d_in == 32 + 2 * rank
        X = _design(src, docs, "train", DOCS.stride, base, LAGS)
        y = _targets(tgt, docs, "train", DOCS.stride, "k", lm.target_layer)
        vals, vecs = torch.linalg.eigh(X[:, :32].T @ X[:, :32])
        P = vecs[:, -rank:]
        Z = torch.cat([X[:, :32], X[:, 32:64] @ P, X[:, 64:] @ P], -1)
        ref = Z @ torch.linalg.solve(Z.T @ Z + 0.01 * torch.eye(Z.shape[1], dtype=torch.float64), Z.T @ y)
        pred = lm.apply(X[None].float(), dtype=torch.float32)[0].double()
        worst = max(worst, float((pred - ref).norm() / ref.norm()))
        if rank == 32:   # the full width: the uncompressed taps (ridge is rotation invariant)
            full = X @ torch.linalg.solve(X.T @ X + 0.01 * torch.eye(96, dtype=torch.float64), X.T @ y)
            worst = max(worst, float((pred - full).norm() / full.norm()))
    print(f"\ntapped fit (rank {rank}) vs the explicit float64 tapped ridge: predictions rel {worst:.2e}")
    assert worst < 1e-3
    # the untapped slot keeps its map; the tapped one fits its training rows better
    off, rec_off = stage1_plugin("reldepth_ridge")().fit(cfg_of(), context(src, tgt, docs, tmp_path / "off"))
    for a, b in zip(m.layers, off.layers, strict=True):
        if a.target_slot == "v":
            assert a.inputs == b.inputs and torch.allclose(a.W, b.W, rtol=1e-5, atol=1e-6)
    assert rec["nrmse_train"]["k"] < rec_off["nrmse_train"]["k"]
    assert rec["nrmse"]["k"] > 0 and rec["nrmse"]["v"] == pytest.approx(rec_off["nrmse"]["v"], rel=1e-5)


def _tap_map(tmp_path: Path):  # noqa: ANN202
    src, tgt = gqa_pair()
    docs = docset(6, 2, lengths=LONG)
    m, _ = stage1_plugin("reldepth_ridge")().fit(cfg_of(8), tap_context(src, tgt, docs, tmp_path))
    return src, tgt, docs, m


def test_application_paths_supply_the_same_taps(tmp_path: Path) -> None:
    src, tgt, docs, m = _tap_map(tmp_path)
    assert taps.of_map(m) == (LAGS, frozenset({"k"}))
    ids = list(docs.select[0].ids)
    t = torch.tensor([ids])
    # whole prefill: the map on manually shifted rows
    sl = bridge.source_slots(src, t)
    raw = src.to_slots(src.prefill(t).cache)
    for k in LAGS:
        for layer in range(2):
            assert torch.equal(sl[f"k@{k}"][layer], shift(raw["k"][layer], k))
    manual = m.apply({**raw, **{f"k@{k}": [shift(x, k) for x in raw["k"]] for k in LAGS}}, dtype=torch.float32)
    once = m.apply(sl, dtype=torch.float32)
    for s in ("k", "v"):
        for a, b in zip(once[s], manual[s], strict=True):
            assert torch.equal(a, b)
    # chunked map application == one application (row-wise; GEMM blocking noise only)
    chunked = bridge.map_chunked(sl, m, map_dtype=torch.float32, chunk=7)
    for s in ("k", "v"):
        for a, b in zip(chunked[s], once[s], strict=True):
            assert float((a - b).abs().max()) <= 1e-6 * float(b.abs().max())
    # a source without the switch carries no taps, and a map reading them refuses it
    plain_src, _ = gqa_pair()
    assert "k@1" not in bridge.source_slots(plain_src, t)
    with pytest.raises(KeyError, match="k@1"):
        bridge.mapped_prefix(plain_src, tgt, m, t, map_dtype=torch.float32)
    # streamed build (source in 7-token ranges, rows carried over) == the one-prefill build
    whole = tgt.to_slots(bridge.mapped_prefix(src, tgt, m, t, map_dtype=torch.float32))
    streamed = tgt.to_slots(bridge.mapped_prefix(src, tgt, m, t, map_dtype=torch.float32, source_chunk=7))
    for s in ("k", "v"):
        for a, b in zip(streamed[s], whole[s], strict=True):
            assert float((a - b).abs().max()) <= 1e-5 * float(b.abs().max())
    # piecewise eval prefix (paged decode / vLLM export builds): taps across piece boundaries
    from kvt.evals.arms import MappedPrefix

    mp = MappedPrefix(key="d", ids=tuple(ids), source=src, slot_map=m, map_dtype="fp32")
    orig = src.capture_chunks
    src.capture_chunks = lambda i, stride, chunk: orig(i, stride=stride, chunk=7)   # type: ignore[method-assign]
    pieces = list(mp.pieces(tgt, chunk=5))
    src.capture_chunks = orig  # type: ignore[method-assign]
    built = tgt.to_slots(mp.build(tgt))
    for s in ("k", "v"):
        for layer in range(3):
            cat = torch.cat([tgt.to_slots(p)[s][layer] for p in pieces], dim=1)
            assert float((cat - built[s][layer]).abs().max()) <= 1e-5 * float(built[s][layer].abs().max())
    # packed sources: the taps reset at each sequence start (the toy has no packed attention: rows as they come)
    from contextlib import nullcontext

    src.pack = lambda *a: nullcontext()   # type: ignore[attr-defined]
    to_slots = src.to_slots
    src.to_slots = lambda cache, positions=None, stride=1: to_slots(cache, stride=stride)   # type: ignore[method-assign]
    packed = bridge.packed_source_slots(src, [ids[:30], ids[30:50]])
    for k in LAGS:
        for layer in range(2):
            x = packed["k"][layer]
            want = torch.cat([shift(x[:, :30], k), shift(x[:, 30:], k)], 1)
            assert torch.equal(packed[f"k@{k}"][layer], want)
    src.to_slots = to_slots   # type: ignore[method-assign]
    # the stage-1 lookup in pieces (held-out pass / capture): every piece's tap rows at the stride
    lk = Lookup(src, 2)
    every = torch.cat([p["k"][1] for p in Lookup(src, 1).pieces(ids, 8)], 1)   # the same 8-token prefills
    pieces2 = list(lk.pieces(ids, 8))
    whole2 = lk.slots([docs.select[0]])[0]
    for k in LAGS:
        assert torch.equal(torch.cat([p[f"k@{k}"][1] for p in pieces2], 1), shift(every, k)[:, ::2])
        want = sl[f"k@{k}"][1][:, ::2]   # one prefill: float noise only
        assert float((whole2[f"k@{k}"][1] - want).abs().max()) <= 1e-5 * float(want.abs().max())
    assert torch.equal(torch.cat([p["k"][1] for p in pieces2], 1), every[:, ::2])
    # stage 2 trains a tapped map: it starts at the stage-1 map (tests/stage2/test_joint_maps.py trains it)
    from kvt.maps.trainable import TrainableMap

    tm = TrainableMap(m, LowRankAdapter(rank=4, init_std=0.02, alpha=None, train_means=False), ("k", "v"))
    with torch.no_grad():
        got = tm(sl)
    for s in ("k", "v"):
        for a, b in zip(got[s], once[s], strict=True):
            assert float((a - b).abs().max()) <= 1e-4 * float(b.abs().max())


def test_tapped_map_round_trips(tmp_path: Path) -> None:
    _src, _tgt, _docs, m = _tap_map(tmp_path)
    m.save(tmp_path / "m.safetensors")
    back = SlotMap.load(tmp_path / "m.safetensors")
    assert back.digest() == m.digest() and taps.of_map(back) == (LAGS, frozenset({"k"}))
    lm = next(x for x in back.layers if x.target_slot == "k")
    assert lm.structure()["proj_rank"] == 8 and torch.equal(lm.proj, m.layer(lm.target_layer, "k").proj)
    shard = lm.head_block(slice(0, 1))
    x = torch.randn(1, 5, lm.x_width)
    assert torch.allclose(shard.apply(x, dtype=torch.float32), lm.apply(x, dtype=torch.float32)[..., :lm.d_out // 2],
                          rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="tap inputs"):
        SlotLayerMap(target_layer=0, target_slot="k", inputs=((0, "k"), (0, "k@1"), (1, "k@1")), heads=1,
                     W=torch.ones(3, 2), x_mean=None, y_mean=None, proj=torch.ones(1, 1))
