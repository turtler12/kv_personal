"""reldepth_ridge end to end on a tiny Qwen3.5 pair (2 -> 3 blocks): capture (recording prefill) -> moments -> the
type-matched band solve -> held-out NRMSE through the receiver's from_slots; every map reads its own layer type's
slot and the band reldepth_bands names."""

from __future__ import annotations

from pathlib import Path

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.methods.base import stage1_plugin
from kvt.methods.reldepth_ridge import reldepth_bands
from tests.models_qwen35.q35_tiny import tiny_adapter
from tests.stage1.stage1_helpers import context, docset

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def test_reldepth_ridge_on_a_hybrid_pair(tmp_path: Path) -> None:
    src = tiny_adapter(tmp_path, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(tmp_path, blocks=3, hidden=64, seed=2, name="tiny-q35-tgt")
    ctx = context(src, tgt, docset(4, 2, vocab=97), tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=1, lam=0.01, center=False, intercept={"*": "none"})
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    bands = reldepth_bands(src.cache, tgt.cache, ctx.routing, ctx.groups, 1)
    assert {(lm.target_layer, lm.target_slot) for lm in m.layers} == {
        (t, s.name) for s in tgt.cache.slots for t in s.layers}
    for lm in m.layers:
        grp = next(g for g in ctx.groups if lm.target_slot in g.slots)
        assert lm.inputs == tuple((grp.layers[i], lm.target_slot) for i in bands[lm.target_slot][lm.target_layer])
    assert m.layer(11, "k").inputs == ((7, "k"),) and m.layer(10, "a").inputs == ((6, "a"), (5, "a"), (4, "a"))
    assert rec["bands"]["0"] == [0, 1, 2] and rec["bands"]["3"] == [3]
    assert set(rec["nrmse"]) == {"k", "v", "q_pre", "k_pre", "v_pre", "a", "b", "pooled"}
    assert all(v == v and v >= 0 for v in rec["nrmse"].values())
