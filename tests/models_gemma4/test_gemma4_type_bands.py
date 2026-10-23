"""Gemma-4 type bands (``stage1.band = "type_abs_depth"``, 2026-10-24; D39): each receiver layer reads the ``nu``
source layers of its OWN attention type nearest its ABSOLUTE depth (s / (L_src - 1) vs t / (L_tgt - 1), every layer
incl. the KV-shared ones; ties -> lower; nu capped at the type's count); a KV-owning source layer contributes its own
[K | V] (``src_kv_*``), a KV-shared one its attention input h (``src_h_*``), so one design concatenates mixed-width
blocks (``kvt.models.gemma4.TYPE_SLOTS``, ``kvt.methods.reldepth_ridge.type_abs_depth_bands``).

* the real pair's bands: Gemma-4-E4B -> Gemma-4-31B at nu 4 (layer types / KV sharing as in the pinned HF configs,
  cross-checked against configs/models/gemma-4-{e4b,31b}.toml geometry);
* a single-type source without KV sharing (toy GQA): the rule is the relative-depth band;
* CPU exactness on tiny Gemma-4 models (E2B-shaped source with 4 KV-shared layers -> 31B-shaped receiver): the
  type-band slots equal [k | v] of the own-KV layers and HF's ``input_layernorm(hidden_states[i])`` on the shared ones;
  the fit (plain and + token features) == the explicit float64 ridge on the design built here;
* knob off: the switched-on source's other slots, the relative-band fit and every key are bitwise unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.config.keys import plain
from kvt.config.load import load_model
from kvt.config.schema import ReldepthRidgeConfig
from kvt.methods.base import stage1_plugin
from kvt.methods.reldepth_ridge import band_record, reldepth_bands, type_abs_depth_bands
from kvt.models.base import CacheSpec, Slot, feature_groups
from kvt.models.gemma4 import (
    FULL,
    SLIDING,
    TYPE_SLOTS,
    Layout,
    geometry,
    type_band_cache,
    type_band_routes,
)
from kvt.stats.base import FeatureGroup
from kvt.stats.capture import capture_moments
from kvt.store.checkpoint import Checkpoint
from tests.models_gemma4.test_gemma4 import tiny_adapter, tiny_kv_adapter
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import SPEED, context, docset, gqa_pair, groups_of, strided


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield


# ------------------------------------------------------------------------------------------------- the real pair
def _real_layout(n: int, shared: int, kv: tuple[int, int, int, int], hidden: int) -> Layout:
    """A Gemma-4 layout of the pinned HF configs' pattern: every 6th layer full (5, 11, ...; E4B 5..41, 31B 5..59),
    the last ``shared`` layers KV-shared (E4B 18: layers 24-41)."""
    types = tuple(FULL if i % 6 == 5 else SLIDING for i in range(n))
    own = tuple(range(n - shared))
    return Layout(n_layers=n, types=types, own=own, sliding=tuple(i for i in own if types[i] == SLIDING),
                  full=tuple(i for i in own if types[i] == FULL), window=512, n_q=8, kv_sw=kv[0], hd_sw=kv[1],
                  kv_g=kv[2], hd_g=kv[3], k_eq_v=False, hidden=hidden)


def _receiver_cache(lay: Layout) -> CacheSpec:
    return CacheSpec(n_layers=lay.n_layers, slots=(Slot("k_sw", lay.kv_sw * lay.hd_sw, lay.kv_sw, None, lay.sliding),
                                                  Slot("v_sw", lay.kv_sw * lay.hd_sw, lay.kv_sw, None, lay.sliding),
                                                  Slot("k_g", lay.kv_g * lay.hd_g, lay.kv_g, None, lay.full)))


def test_e4b_to_31b_bands() -> None:
    e4b = _real_layout(42, 18, (2, 256, 2, 512), 2560)
    g31 = _real_layout(60, 0, (16, 256, 4, 512), 5376)
    for lay, name in ((e4b, "gemma-4-e4b"), (g31, "gemma-4-31b")):     # the repo's pinned geometry agrees
        geo = dict(load_model(name).geometry)
        assert {k: geo[k] for k in ("layers", "kv_layers", "sliding_layers")} == {
            k: geometry(lay)[k] for k in ("layers", "kv_layers", "sliding_layers")}, name
    assert [i for i, t in enumerate(e4b.types) if t == FULL] == [5, 11, 17, 23, 29, 35, 41] and len(e4b.own) == 24
    src = type_band_cache(CacheSpec(n_layers=42, slots=()), e4b)
    tgt = _receiver_cache(g31)
    route = type_band_routes(src, tgt)
    assert route == {"k_sw": TYPE_SLOTS[SLIDING], "v_sw": TYPE_SLOTS[SLIDING], "k_g": TYPE_SLOTS[FULL]}
    groups = feature_groups(route, src)
    sw, g = groups
    assert sw.layers_of("src_kv_sw") == e4b.sliding and sw.layers_of("src_h_sw") == e4b.shared_of(SLIDING)
    assert len(sw.layers) == 35 and g.layers == (5, 11, 17, 23, 29, 35, 41)
    assert sw.n_features == 20 * 1024 + 15 * 2560 and g.n_features == 4 * 2048 + 3 * 2560
    rec = band_record(type_abs_depth_bands(src, tgt, route, groups, 4), route, groups, tgt)
    assert rec["59"] == [41, 35, 29, 23] and rec["5"] == [5, 11, 17, 23] and rec["0"] == [0, 1, 2, 3]
    assert 23 in g.layers_of("src_kv_g") and {29, 35, 41} <= set(g.layers_of("src_h_g"))   # KV 23, h 29 / 35 / 41
    assert {0, 1, 2, 3} <= set(sw.layers_of("src_kv_sw"))
    # nu caps at each type's count: "all" (35) reads all 7 full / 35 sliding layers
    full = type_abs_depth_bands(src, tgt, route, groups, 35)
    assert {len(b) for b in full["k_g"].values()} == {7} and {len(b) for b in full["k_sw"].values()} == {35}


def test_single_type_source_is_the_relative_band() -> None:
    src, tgt = gqa_pair()
    route, groups = groups_of(src, tgt)
    for nu in range(1, src.cache.n_layers + 1):
        assert type_abs_depth_bands(src.cache, tgt.cache, route, groups, nu) == reldepth_bands(
            src.cache, tgt.cache, route, groups, nu)


# ------------------------------------------------------------------------------------------------- tiny models
def _tad_context(src, tgt, docs, root: Path, *, tokens: bool):  # noqa: ANN001, ANN202
    """The stage-1 context of the type-band pair (as kvt.fit.fit_inputs builds it)."""
    from kvt.maps import tokfeat

    src.enable_type_bands()
    ctx = context(src, tgt, docs, root)
    ctx.src_cache = src.cache
    ctx.routing = type_band_routes(src.cache, tgt.cache)
    groups = feature_groups(ctx.routing, src.cache)
    if tokens:
        tokfeat.enable(src, tc.KIND)
        groups = tokfeat.with_tokens(groups, tc.KIND, int(tc.emb_of(src).shape[1]))
    ctx.groups = groups
    box: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in box:
            box["m"] = capture_moments(src, tgt, docs, ctx.routing, groups, stride=2, target_cov=False,
                                       ckpt=Checkpoint("tad", {"t": int(tokens)}, root=root / "mom-tad"),
                                       speed=SPEED, log=lambda s: None)
        return box["m"]

    ctx.moments = moments
    return ctx


def _hf_h(src, ids: torch.Tensor) -> list[torch.Tensor]:  # noqa: ANN001
    """HF's own attention inputs: ``input_layernorm(hidden_states[i])`` of a plain HF forward."""
    from kvt.models.gqa import _attn_impl

    m = src.model
    with torch.no_grad(), _attn_impl(m, "sdpa"):
        hs = m.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    return [m.model.layers[i].input_layernorm(hs[i]) for i in range(src.lay.n_layers)]


def test_type_band_slots(tmp_path: Path) -> None:
    src, plain_src = tiny_kv_adapter(tmp_path / "kv"), tiny_kv_adapter(tmp_path / "kv")
    ids = torch.randint(16, 97, (1, 21), generator=torch.Generator().manual_seed(3))
    before = plain_src.capture_slots(ids, stride=1)
    src.enable_type_bands()
    lay = src.lay
    assert lay.own == tuple(range(6)) and lay.shared_of(SLIDING) == (6, 7, 8) and lay.shared_of(FULL) == (9,)
    for stride, chunk in ((1, None), (2, 6)):
        got = src.capture_slots(ids, stride=stride, chunk=chunk)
        ref = plain_src.capture_slots(ids, stride=stride, chunk=chunk)
        for name, per in ref.items():           # every existing slot bitwise unchanged
            assert all((a is None and b is None) or torch.equal(a, b) for a, b in zip(per, got[name], strict=True))
        hf = _hf_h(src, ids)
        for i in range(lay.n_layers):
            t = lay.types[i]
            kv, h = TYPE_SLOTS[t]
            if i in lay.own:
                k, v = ("k_sw", "v_sw") if t == SLIDING else ("k_g", "v_g")
                assert torch.equal(got[kv][i], torch.cat([got[k][i], got[v][i]], -1))
                assert got[h][i] is None if h in got else True
            else:
                assert got[kv][i] is None
                want = hf[i][:, ::stride]
                assert float((got[h][i] - want).abs().max() / want.abs().max()) < 1e-5, i
    whole = src.to_slots(src.prefill(ids).cache)
    assert torch.equal(whole["src_h_sw"][7], src.capture_slots(ids)["src_h_sw"][7])
    assert set(before) | set(TYPE_SLOTS[SLIDING]) | set(TYPE_SLOTS[FULL]) == set(whole)


def _design(src, docs, which: str, stride: int, inputs) -> torch.Tensor:  # noqa: ANN001
    """[N, p] float64 of bf16-rounded features built here: [k | v] of the source's own k_* / v_* slots, h from its
    src_h_* slot (equal to HF's to float tolerance: :func:`test_type_band_slots`; bf16 rounding of a float-noise
    difference would flip single features), tokens from the embedding table."""
    emb = tc.emb_of(src).cpu()
    rows = []
    for d, s in zip(getattr(docs, which), strided(src, docs, stride, which), strict=True):
        parts = []
        for layer, slot in inputs:
            if slot == "tok":
                parts.append(tc.ref_tokens(emb, list(d.ids), range(0, len(d.ids), stride)))
            elif slot.startswith("src_kv"):
                k, v = ("k_sw", "v_sw") if slot.endswith("_sw") else ("k_g", "v_g")
                parts.append(torch.cat([s[k][layer][0], s[v][layer][0]], -1))
            else:
                parts.append(s[slot][layer][0])
        rows.append(torch.cat([p.to(torch.bfloat16).double() for p in parts], -1))
    return torch.cat(rows, 0)


def _expected_band(src_lay: Layout, tgt_lay: Layout, t: int, nu: int) -> set[int]:
    same = [s for s in range(src_lay.n_layers) if src_lay.types[s] == tgt_lay.types[t]]
    S, T = src_lay.n_layers - 1, tgt_lay.n_layers - 1
    return set(sorted(same, key=lambda s: (abs(s / S - t / T), s))[:nu])


@pytest.mark.parametrize("tokens", [False, True])
def test_fit_equals_explicit_ridge(tmp_path: Path, tokens: bool) -> None:
    src, tgt = tiny_kv_adapter(tmp_path / "kv"), tiny_adapter(tmp_path, "31b")
    docs = docset(6, 2, lengths=(40, 37, 44), vocab=97)
    ctx = _tad_context(src, tgt, docs, tmp_path, tokens=tokens)
    cfg = ReldepthRidgeConfig(docs=tc.DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"},
                              token_features=tc.KIND if tokens else "none", band="type_abs_depth")
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    assert rec["band"] == "type_abs_depth"
    mixed = 0
    t_train = strided(tgt, docs, 2, "train")
    for lm in m.layers:
        layers = {layer for layer, s in lm.inputs if s != "tok"}
        assert layers == _expected_band(src.lay, tgt.lay, lm.target_layer, 2), (lm.target_slot, lm.target_layer)
        for layer, s in lm.inputs:
            if s != "tok":
                assert s == TYPE_SLOTS[src.lay.types[layer]][0 if layer in src.lay.own else 1]
        mixed += len({s for _, s in lm.inputs if s != "tok"}) > 1
        assert (lm.inputs[-1][1] == "tok") == tokens
        x = _design(src, docs, "train", 2, lm.inputs)
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double() for t in t_train])
        gm = ctx.moments().group_of(ctx.routing[lm.target_slot][0])
        idx = gm.group.index(lm.inputs)
        pos = tgt.cache.slot(lm.target_slot).layers.index(lm.target_layer)
        G, C = gm.G[idx[:, None], idx[None, :]], gm.C[lm.target_slot][idx][:, pos * lm.d_out:(pos + 1) * lm.d_out]
        xx, xy = x.T @ x, x.T @ y
        assert float((G - xx).abs().max() / xx.abs().max()) < 1e-5
        assert float((C - xy).abs().max() / xy.abs().max()) < 1e-5
        exact = torch.linalg.solve(xx + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), xy)
        pred, ref = x @ lm.W.double(), x @ exact
        assert float((pred - ref).norm() / ref.norm()) < 1e-3
    assert mixed > 0      # some designs mix [K | V] and h blocks of different widths


def test_knob_off_is_unchanged(tmp_path: Path) -> None:
    """The relative-band fit on a switched-on source == on a plain one (bitwise); default keys carry no new field."""
    docs = docset(4, 2, lengths=(40, 37, 44), vocab=97)
    cfg = ReldepthRidgeConfig(docs=tc.DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})
    assert "band" not in plain(cfg) and "slot_layers" not in plain(FeatureGroup("g", ("k",), (0,), (4,)))
    maps = []
    for on in (False, True):
        src, tgt = tiny_kv_adapter(tmp_path / f"kv{on}"), tiny_adapter(tmp_path / f"r{on}", "31b")
        if on:
            src.enable_type_bands()
        ctx = context(src, tgt, docs, tmp_path / f"c{on}", job=f"j{on}")
        assert [g.name for g in ctx.groups] == ["k_src+v_src"]
        maps.append(stage1_plugin("reldepth_ridge")().fit(cfg, ctx)[0])
    for a, b in zip(maps[0].layers, maps[1].layers, strict=True):
        assert a.inputs == b.inputs and torch.equal(a.W, b.W)
