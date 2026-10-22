"""reldepth_ridge end to end on a tiny Qwen3.5 pair (2 -> 3 blocks): capture (recording prefill) -> moments -> the
type-matched band solve -> held-out NRMSE through the receiver's from_slots. Attention targets read the source's k / v,
every DeltaNet target the source's DeltaNet feature slot ``h`` over the band reldepth_bands names; ``h`` is never a
target; the recorded in-sample NRMSE (read off the moments) equals the map applied to the training docs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.methods.base import stage1_plugin
from kvt.methods.reldepth_ridge import reldepth_bands
from tests.models_qwen35.q35_tiny import tiny_adapter
from tests.stage1.stage1_helpers import context, design, docset, strided

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
TARGETS = {"k", "v", "q_pre", "k_pre", "v_pre", "a", "b"}


def test_reldepth_ridge_on_a_hybrid_pair(tmp_path: Path) -> None:
    src = tiny_adapter(tmp_path, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(tmp_path, blocks=3, hidden=64, seed=2, name="tiny-q35-tgt")
    docs = docset(4, 2, vocab=97)
    ctx = context(src, tgt, docs, tmp_path)
    assert ctx.routing == {"k": ("k",), "v": ("v",), **{s: ("h",) for s in ("q_pre", "k_pre", "v_pre", "a", "b")}}
    assert sorted(g.name for g in ctx.groups) == ["h", "k", "v"]
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=1, lam=0.01, center=False, intercept={"*": "none"})
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    bands = reldepth_bands(src.cache, tgt.cache, ctx.routing, ctx.groups, 1)
    assert {(lm.target_layer, lm.target_slot) for lm in m.layers} == {
        (t, s.name) for s in tgt.cache.slots if s.name in TARGETS for t in s.layers}
    for lm in m.layers:
        sources = ctx.routing[lm.target_slot]
        grp = next(g for g in ctx.groups if sources[0] in g.slots)
        assert lm.inputs == tuple((grp.layers[i], sources[0]) for i in bands[lm.target_slot][lm.target_layer])
    assert m.layer(11, "k").inputs == ((7, "k"),) and m.layer(10, "a").inputs == ((6, "h"), (5, "h"), (4, "h"))
    assert m.layer(10, "v_pre").W.shape == (3 * 48, tgt.cache.slot("v_pre").width)
    assert rec["bands"]["0"] == [0, 1, 2] and rec["bands"]["3"] == [3]
    assert set(rec["nrmse"]) == TARGETS | {"pooled"}
    assert all(v == v and v >= 0 for v in rec["nrmse"].values())
    # in-sample NRMSE off the moments == the map applied to the training docs (bf16-rounded features, float64), up to
    # the moments' fp32 chunk sums: SSE = Syy - 2 tr + tr cancels, so NRMSE is good to ~1e-3 absolute (this fit: 4e-4)
    assert set(rec["nrmse_train"]) == TARGETS | {"pooled"} and "insample_s" not in rec
    s_tr, t_tr = strided(src, docs, 2), strided(tgt, docs, 2)
    for lm in m.layers:
        x = design(s_tr, lm.inputs).cpu()
        y = design(t_tr, ((lm.target_layer, lm.target_slot),)).cpu()
        sse = float(((x @ lm.W.double() - y) ** 2).sum())
        direct = math.sqrt(sse / float((y * y).sum()))
        assert rec["nrmse_train_layers"][lm.target_slot][str(lm.target_layer)] == pytest.approx(direct, rel=1e-2,
                                                                                                abs=2e-3)
