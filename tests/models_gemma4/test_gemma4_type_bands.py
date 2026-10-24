"""Gemma-4 type bands (``stage1.band = "type_abs_depth"``, 2026-10-24; D39): each receiver layer reads the ``nu``
source layers of its OWN attention type nearest its ABSOLUTE depth (s / (L_src - 1) vs t / (L_tgt - 1), every layer
incl. the KV-shared ones; ties -> lower; nu capped at the type's count); a KV-owning source layer contributes its own
[K | V] (``src_kv_*``), a KV-shared one its attention input h (``src_h_*``), so one design concatenates mixed-width
blocks (``kvt.models.gemma4.TYPE_SLOTS``, ``kvt.methods.reldepth_ridge.type_abs_depth_bands``).

* the real pairs' bands: Gemma-4-E4B / E2B -> Gemma-4-31B at nu 4 (layer types / KV sharing read from the pinned
  HF configs; skipped when they are not in the local HF cache); the nu-sweep cap: "all" = the source's layer count;
* a type-band source drops the padded ``k_src`` / ``v_src`` it does not read (not captured, not stored);
* a single-type source without KV sharing (toy GQA): the rule is the relative-depth band;
* CPU exactness on tiny Gemma-4 models (E2B-shaped source with 4 KV-shared layers -> 31B-shaped receiver): the
  type-band slots equal [k | v] of the own-KV layers and HF's ``input_layernorm(hidden_states[i])`` on the shared ones;
  the fit (plain and + token features) == the explicit float64 ridge on the design built here;
* application paths (plain and + token features; ``tests/stage1/tokfeat_checks.check_paths``): ``mapped_prefix`` ==
  the map applied by hand, ``MappedPrefix.pieces``, ``TrainableMap`` at init == the base map, the eval switch
  (``enable_type_bands_for``);
* the plain type-band moments read off the token type-band moments (``drop_shared``) == a real plain pass, bitwise;
* knob off: the switched-on source's other slots are bitwise unchanged; no key (the stage-1 config, stats_key's
  feature groups, the SlotCache dir) carries a new field.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.config.keys import h16, plain
from kvt.config.load import load_model
from kvt.config.schema import ReldepthRidgeConfig
from kvt.methods.base import Stage1Context, stage1_plugin
from kvt.methods.reldepth_ridge import band_record, reldepth_bands, type_abs_depth_bands
from kvt.models.base import CacheSpec, feature_groups
from kvt.models.gemma4 import (
    FULL,
    SLIDING,
    SRC_K,
    SRC_V,
    TYPE_SLOT_NAMES,
    TYPE_SLOTS,
    Layout,
    enable_type_bands_for,
    type_band_cache,
    type_band_routes,
)
from kvt.stats.base import FeatureGroup
from kvt.stats.capture import capture_moments
from kvt.store.checkpoint import Checkpoint
from tests.models_gemma4.test_gemma4 import tiny_adapter, tiny_kv_adapter
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import SPEED, context, docset, gqa_pair, groups_of, strided

TB_CFG = {"docs": tc.DOCS, "lam": 0.01, "center": False, "intercept": {"*": "none"}, "band": "type_abs_depth"}


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield


# ------------------------------------------------------------------------------------------------- the real pairs
def _pinned(name: str) -> tuple[Layout, CacheSpec]:
    """(layout, cache spec) of model ``name`` from its pinned HF config in the local HF cache (skip when absent); the
    cache spec asserts the toml's geometry."""
    from kvt.models import registry
    from kvt.models.gemma4 import layout, text_config

    spec = load_model(name)
    try:
        cfg = registry.hf_config(spec, local_files_only=True)
    except (OSError, ValueError) as e:
        pytest.skip(f"{name}: pinned HF config not in the local HF cache ({type(e).__name__})")
    return layout(text_config(cfg)), registry.adapter_class(spec.adapter).cache_spec_for(spec, cfg)


def _bands_to_31b(src_name: str, nu: int):  # noqa: ANN202
    lay, cache = _pinned(src_name)
    g31, tgt = _pinned("gemma-4-31b")
    assert [i for i, t in enumerate(g31.types) if t == FULL] == list(range(5, 60, 6)) and len(g31.own) == 60
    src = type_band_cache(cache, lay)
    assert SRC_K in cache.slot_names and not {SRC_K, SRC_V} & set(src.slot_names)   # dropped: never read
    route = type_band_routes(src, tgt)
    assert route == {s.name: TYPE_SLOTS[SLIDING if s.name.endswith("_sw") else FULL] for s in tgt.mapped_slots}
    groups = feature_groups(route, src)
    sw, g = groups
    assert sw.layers_of(TYPE_SLOTS[SLIDING][0]) == lay.sliding
    assert sw.layers_of(TYPE_SLOTS[SLIDING][1]) == lay.shared_of(SLIDING)
    assert g.layers_of(TYPE_SLOTS[FULL][0]) == lay.full and g.layers_of(TYPE_SLOTS[FULL][1]) == lay.shared_of(FULL)
    rec = band_record(type_abs_depth_bands(src, tgt, route, groups, nu), route, groups, tgt)
    return lay, src, tgt, route, groups, rec


def test_e4b_to_31b_bands() -> None:
    e4b, src, tgt, route, groups, rec = _bands_to_31b("gemma-4-e4b", 4)
    sw, g = groups
    assert [i for i, t in enumerate(e4b.types) if t == FULL] == [5, 11, 17, 23, 29, 35, 41] and len(e4b.own) == 24
    assert len(sw.layers) == 35 and g.layers == (5, 11, 17, 23, 29, 35, 41)
    assert sw.n_features == 20 * 1024 + 15 * 2560 and g.n_features == 4 * 2048 + 3 * 2560
    assert rec["59"] == [41, 35, 29, 23] and rec["5"] == [5, 11, 17, 23] and rec["0"] == [0, 1, 2, 3]
    assert 23 in g.layers_of("src_kv_g") and {29, 35, 41} <= set(g.layers_of("src_h_g"))   # KV 23, h 29 / 35 / 41
    assert {0, 1, 2, 3} <= set(sw.layers_of("src_kv_sw"))
    # nu caps at each type's count: "all" (35) reads all 7 full / 35 sliding layers
    full = type_abs_depth_bands(src, tgt, route, groups, 35)
    assert {len(b) for b in full["k_g"].values()} == {7} and {len(b) for b in full["k_sw"].values()} == {35}


def test_e2b_to_31b_bands() -> None:
    e2b, src, tgt, route, groups, rec = _bands_to_31b("gemma-4-e2b", 4)
    sw, g = groups
    assert g.layers == (4, 9, 14, 19, 24, 29, 34) and len(sw.layers) == 28 and len(e2b.own) == 15
    assert rec["59"] == [34, 29, 24, 19] and rec["5"] == [4, 9, 14, 19]
    assert g.layers_of("src_kv_g") == (4, 9, 14) and g.layers_of("src_h_g") == (19, 24, 29, 34)
    full = type_abs_depth_bands(src, tgt, route, groups, 35)   # "all": 7 full / 28 sliding layers
    assert {len(b) for b in full["k_g"].values()} == {7} and {len(b) for b in full["k_sw"].values()} == {28}


def test_nu_cap() -> None:
    """``kvt.fit.check_nus``: a type-band sweep takes nu up to the source's layer count ("all" = 35 on E2B, whose
    sliding type has 28 layers: each type reads min(nu, its count)); the relative band keeps its cap (the largest
    group's layer count: E2B's 15 own-KV layers)."""
    from types import SimpleNamespace

    from kvt.fit import check_nus
    from kvt.models.base import routing
    from kvt.models.gemma4 import Gemma4Adapter, Gemma4KvAdapter

    _, src, tgt, _, groups, _ = _bands_to_31b("gemma-4-e2b", 4)
    tad = SimpleNamespace(stage1=ReldepthRidgeConfig(nu=4, **TB_CFG))
    check_nus(tad, groups, src, (2, 4, 8, 28, 35))   # type: ignore[arg-type]
    for bad in ((36,), (0,), (4, 4)):
        with pytest.raises(ValueError, match="nu list"):
            check_nus(tad, groups, src, bad)   # type: ignore[arg-type]
    _, cache = _pinned("gemma-4-e2b")
    rel = SimpleNamespace(stage1=ReldepthRidgeConfig(nu=4, **{**TB_CFG, "band": "relative"}))
    rel_groups = feature_groups(routing(Gemma4KvAdapter, Gemma4Adapter, cache, tgt), cache)
    check_nus(rel, rel_groups, cache, (15,))   # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\[1, 15\]"):
        check_nus(rel, rel_groups, cache, (16,))   # type: ignore[arg-type]


def test_single_type_source_is_the_relative_band() -> None:
    src, tgt = gqa_pair()
    route, groups = groups_of(src, tgt)
    for nu in range(1, src.cache.n_layers + 1):
        assert type_abs_depth_bands(src.cache, tgt.cache, route, groups, nu) == reldepth_bands(
            src.cache, tgt.cache, route, groups, nu)


# ------------------------------------------------------------------------------------------------- tiny models
def _tad_context(src, tgt, docs, root: Path, *, tokens: bool) -> Stage1Context:  # noqa: ANN001
    """The stage-1 context of the type-band pair (as kvt.fit.fit_inputs builds it)."""
    from kvt.maps import tokfeat

    src.enable_type_bands()
    route = type_band_routes(src.cache, tgt.cache)
    groups = feature_groups(route, src.cache)
    if tokens:
        tokfeat.enable(src, tc.KIND)
        groups = tokfeat.with_tokens(groups, tc.KIND, int(tc.emb_of(src).shape[1]))
    box: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in box:
            box["m"] = capture_moments(src, tgt, docs, route, groups, stride=2, target_cov=False,
                                       ckpt=Checkpoint("tad", {"t": int(tokens)}, root=root / "mom-tad"),
                                       speed=SPEED, log=lambda s: None)
        return box["m"]

    def no_captures():  # noqa: ANN202
        raise AssertionError("reldepth_ridge reads moments only")

    return Stage1Context(pair=None, map_name="test", method=None, src_spec=src.spec,  # type: ignore[arg-type]
                         tgt_spec=tgt.spec, src_cache=src.cache, tgt_cache=tgt.cache, routing=route, groups=groups,
                         docs=lambda: docs, moments=moments, captures=no_captures, models=lambda: (src, tgt),
                         ckpt=Checkpoint("job", {"t": int(tokens)}, root=root / "fit"), speed=SPEED,
                         log=lambda s: None)


def _tad_fit(ctx: Stage1Context, tokens: bool, nu: int = 2):  # noqa: ANN202
    cfg = ReldepthRidgeConfig(nu=nu, token_features=tc.KIND if tokens else "none", **TB_CFG)
    return stage1_plugin("reldepth_ridge")().fit(cfg, ctx)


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
        assert not {SRC_K, SRC_V} & set(got)     # the padded KV features: not read, not captured
        for name, per in ref.items():           # every other existing slot bitwise unchanged
            if name in (SRC_K, SRC_V):
                continue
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
    assert (set(before) - {SRC_K, SRC_V}) | set(TYPE_SLOTS[SLIDING]) | set(TYPE_SLOTS[FULL]) == set(whole)
    def size(a, names) -> int:  # noqa: ANN001
        return a.dtype.itemsize * sum(a.cache.slot(n).width * len(a.cache.slot(n).layers) for n in names)

    # capture sizing counts the type slots in place of k_src / v_src
    assert src.capture_bytes()[0] == (plain_src.capture_bytes()[0] - size(plain_src, (SRC_K, SRC_V))
                                      + size(src, [n for n in src.cache.slot_names if n in TYPE_SLOT_NAMES]))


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
    m, rec = _tad_fit(ctx, tokens)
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


@pytest.mark.parametrize("tokens", [False, True])
def test_application_paths(tmp_path: Path, tokens: bool) -> None:
    """A type-band map (mixed [K | V] / h blocks) on every application path: ``mapped_prefix`` == the map applied by
    hand, ``MappedPrefix.pieces`` == the whole prefix, ``TrainableMap`` at init == the base map (+ the token checks
    with token features); the eval's switch (``kvt.evals.run.load_arm``) turns a fresh source on from the map's reads
    and gives the same prefix."""
    from kvt.maps import bridge, tokfeat

    src, tgt = tiny_kv_adapter(tmp_path / "kv"), tiny_adapter(tmp_path, "31b")
    docs = docset(4, 2, lengths=(40, 37, 44), vocab=97)
    m, _ = _tad_fit(_tad_context(src, tgt, docs, tmp_path, tokens=tokens), tokens)
    reads = {s for lm in m.layers for _, s in lm.inputs}
    assert reads & set(TYPE_SLOTS[SLIDING]) and reads & set(TYPE_SLOTS[FULL])
    plain_src = None
    if tokens:              # type bands on, token features off: a map reading tok refuses it
        plain_src = tiny_kv_adapter(tmp_path / "kv-plain")
        plain_src.enable_type_bands()
    tc.check_paths(src, tgt, docs, m, plain_src=plain_src, trainable_slots=("k_sw", "v_sw", "k_g"),
                   prefix_tol=1e-5)   # Gemma's sliding tail: fp32 tiling noise
    # the eval's switch: off for a relative-band map's reads, on for this map's
    fresh = tiny_kv_adapter(tmp_path / "kv-eval")
    tokfeat.enable(fresh, tokfeat.map_kind(m))
    enable_type_bands_for(fresh, {SRC_K, SRC_V})
    assert fresh.slot_cache_tag is None and SRC_K in fresh.cache.slot_names
    enable_type_bands_for(fresh, reads)
    assert fresh.slot_cache_tag == "type_abs_depth" and fresh.cache == src.cache
    t = torch.tensor([list(docs.select[0].ids)])
    a, b = (tgt.to_slots(bridge.mapped_prefix(x, tgt, m, t, map_dtype=torch.float32)) for x in (fresh, src))
    for s in b:
        assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a[s], b[s], strict=True)), s
    with pytest.raises(ValueError, match="gemma4_kv"):
        enable_type_bands_for(tgt, reads)        # not a gemma4_kv adapter


def _bitwise(a, b) -> None:  # noqa: ANN001
    from kvt.stats.moments import moment_tensors

    ta, tb = moment_tensors(a.groups), moment_tensors(b.groups)
    assert set(ta) == set(tb)
    for k in ta:
        assert ta[k].shape == tb[k].shape and torch.equal(ta[k], tb[k]), k
    assert (a.n_docs, a.docs_sha, a.stride, a.target_cov) == (b.n_docs, b.docs_sha, b.stride, b.target_cov)
    assert [g.n for g in a.groups.values()] == [g.n for g in b.groups.values()]


def test_plain_moments_from_token_moments(tmp_path: Path) -> None:
    """The plain type-band recipe reads its moments off the token type-band recipe's (``kvt.fit.moments_files``,
    ``drop_shared``; groups with ``slot_layers``): bitwise a real plain pass on the CPU, and the plain map solved
    from either is the same."""
    from kvt.stats.moments import drop_shared

    src, tgt = tiny_kv_adapter(tmp_path / "kv"), tiny_adapter(tmp_path, "31b")
    docs = docset(6, 2, lengths=(40, 37, 44), vocab=97)
    plain_ctx = _tad_context(src, tgt, docs, tmp_path / "plain", tokens=False)
    assert all(g.slot_layers for g in plain_ctx.groups)
    plain_m = plain_ctx.moments()                                          # a real plain pass
    tok_ctx = _tad_context(src, tgt, docs, tmp_path / "tok", tokens=True)
    sliced = drop_shared(tok_ctx.moments(), plain_ctx.groups)
    _bitwise(sliced, plain_m)
    maps = []
    for m in (plain_m, sliced):
        plain_ctx.moments = lambda m=m: m
        maps.append(_tad_fit(plain_ctx, False)[0])
    assert maps[0].digest() == maps[1].digest()


def test_knob_off_is_unchanged(tmp_path: Path) -> None:
    """The default path: no key carries a new field (the stage-1 config, the feature groups of ``stats_key``, the
    SlotCache dir; the DAG's plain stats node identity: tests/pipeline/test_tokstats_dag.py
    ``test_plain_stats_identity_unchanged``) and the relative-band fit reads the plain source's ``k_src+v_src``; a
    switched-on source has its own SlotCache dir and no ``k_src`` / ``v_src`` (a relative-band route refuses it)."""
    import transformers

    from kvt.models.base import routing
    from kvt.stats.slot_cache import SLOTS_FORMAT, SlotCache, _code_sha, root

    docs = docset(4, 2, lengths=(40, 37, 44), vocab=97)
    cfg = ReldepthRidgeConfig(docs=tc.DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})
    assert "band" not in plain(cfg) and "slot_layers" not in plain(FeatureGroup("g", ("k",), (0,), (4,)))
    src, tgt = tiny_kv_adapter(tmp_path / "kv"), tiny_adapter(tmp_path / "r", "31b")
    ctx = context(src, tgt, docs, tmp_path / "c")
    assert [g.name for g in ctx.groups] == ["k_src+v_src"]
    assert [set(plain(g)) for g in ctx.groups] == [{"name", "slots", "layers", "widths"}]   # stats_key's groups
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    assert "band" not in rec and {s for lm in m.layers for _, s in lm.inputs} == {SRC_K, SRC_V}
    cls = type(src)
    want = root() / h16({"format": SLOTS_FORMAT, "model": src.spec.identity(), "scheme": cls.SLOT_SCHEME,
                         "dtype": str(src.dtype), "code": _code_sha(cls.__module__), "torch": torch.__version__,
                         "transformers": transformers.__version__})
    assert SlotCache(src, 2).dir == want
    src.enable_type_bands()
    assert SlotCache(src, 2).dir != want and not {SRC_K, SRC_V} & set(src.cache.slot_names)
    with pytest.raises(ValueError, match="source lacks"):
        routing(type(src), type(tgt), src.cache, tgt.cache)
