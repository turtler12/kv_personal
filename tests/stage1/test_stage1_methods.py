"""The stage-1 plug-ins end to end on toy pairs: reldepth_ridge (intercept none / auto, NRMSE vs a direct computation,
NRMSE resume), topk_ridge (k grid -> canonical k), recolor (GQA and MLA; matched covariance), rwridge (uniform
weights == centered top-k ridge; tempered weights run)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from stage1_helpers import context, design, docset, gqa_pair, mla_pair, strided

from kvt.config.schema import DocSetConfig, RecolorConfig, ReldepthRidgeConfig, RwridgeConfig, TopkRidgeConfig
from kvt.methods.base import stage1_plugin
from kvt.methods.nrmse import heldout_pass
from kvt.models.base import Capability

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def fit(kind: str, cfg, ctx):  # noqa: ANN001, ANN201
    return stage1_plugin(kind)().fit(cfg, ctx)


def direct_nrmse(m, src, tgt, docs) -> dict[str, float]:  # noqa: ANN001
    """Independent NRMSE: full stride-1 designs of every held-out doc, fp32 map, fp64 sums."""
    s_slots, t_slots = strided(src, docs, 1, "select"), strided(tgt, docs, 1, "select")
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    for lm in m.layers:
        x = design(s_slots, lm.inputs).float()
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double() for t in t_slots])
        pred = x @ lm.W
        if lm.x_mean is not None:
            pred = (x - lm.x_mean[0]) @ lm.W
        if lm.y_mean is not None:
            pred = pred + lm.y_mean
        num[lm.target_slot] = num.get(lm.target_slot, 0.0) + float(((pred.double() - y) ** 2).sum())
        den[lm.target_slot] = den.get(lm.target_slot, 0.0) + float((y * y).sum())
    out = {s: math.sqrt(num[s] / den[s]) for s in num}
    out["pooled"] = math.sqrt(sum(num.values()) / sum(den.values()))
    return out


def test_reldepth_ridge_uncentered_with_nrmse(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 2)
    ctx = context(src, tgt, docs, tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})
    m, rec = fit("reldepth_ridge", cfg, ctx)
    assert {(lm.target_layer, lm.target_slot) for lm in m.layers} == {(t, s) for t in range(3) for s in ("k", "v")}
    assert all(lm.x_mean is None and lm.y_mean is None for lm in m.layers)
    assert m.layer(1, "k").inputs == ((0, "k"), (1, "k")) and m.layer(2, "v").inputs == ((1, "v"), (0, "v"))
    want = direct_nrmse(m, src, tgt, docs)
    for s, v in want.items():
        assert rec["nrmse"][s] == pytest.approx(v, rel=1e-5)
    assert rec["intercept"] == {"k": "none", "v": "none"}


def test_reldepth_ridge_mla_index_intercept_auto(tmp_path: Path) -> None:
    src, tgt = mla_pair()
    docs = docset(4, 2)
    ctx = context(src, tgt, docs, tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none", "index": "auto"})
    m, rec = fit("reldepth_ridge", cfg, ctx)
    auto = rec["nrmse_auto"]["index"]
    chosen = "fit" if auto["fit"] < auto["none"] else "none"
    assert rec["intercept"]["index"] == chosen and rec["intercept"]["rope_k"] == "none"
    for lm in m.layers:
        assert (lm.y_mean is not None) == (lm.target_slot == "index" and chosen == "fit")
        if lm.target_slot == "index":
            band = [layer for layer, slot in lm.inputs if slot == "rope_k"]
            assert lm.inputs == tuple((b, "rope_k") for b in band) + tuple((b, "latent") for b in band)
        else:
            assert {slot for _, slot in lm.inputs} == {lm.target_slot}
    want = direct_nrmse(m, src, tgt, docs)
    assert rec["nrmse"]["index"] == pytest.approx(want["index"], rel=1e-5)
    assert rec["nrmse"]["pooled"] == pytest.approx(want["pooled"], rel=1e-5)


def test_nrmse_resumes_per_doc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 3)
    ctx = context(src, tgt, docs, tmp_path)
    m, _ = fit("reldepth_ridge", ReldepthRidgeConfig(docs=DOCS, nu=1, lam=0.01, center=True, intercept={"*": "none"}),
               ctx)
    whole = heldout_pass({"m": m}, ctx, tag="whole", nll=False)["m"].nrmse()
    real = tgt.prefill
    calls = {"n": 0}

    def crashing(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    tgt.prefill = crashing  # type: ignore[method-assign]
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-crash"))  # an empty slot cache: the crash run prefills
    with pytest.raises(RuntimeError):
        heldout_pass({"m": m}, ctx, tag="crash", nll=False)
    tgt.prefill = real  # type: ignore[method-assign]
    log: list[str] = []
    ctx.log = log.append
    assert heldout_pass({"m": m}, ctx, tag="crash", nll=False)["m"].nrmse() == whole
    assert any("resumed after 2/3" in s for s in log)


def test_topk_ridge_selects_from_grid(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path)
    cfg = TopkRidgeConfig(docs=DOCS, lam=0.01, score_lam=1e-6, score_slots=("k", "v"), k_candidates=(1, 2),
                          center=True)
    m, rec = fit("topk_ridge", cfg, ctx)
    assert rec["k"] in (1, 2) and rec["k_decision"]["selected_k"] == rec["k"]
    assert m.digest() == rec["k_decision"]["selected_digest"]
    assert all(lm.x_mean is not None and len(lm.inputs) == rec["k"] for lm in m.layers)
    assert [c["k"] for c in rec["k_decision"]["candidates"]] == [1, 2]
    assert all("pooled" in c["nrmse"] for c in rec["k_decision"]["candidates"])
    assert rec["solve_fallbacks"] == {}


def test_unscorable_score_slot_is_refused(tmp_path: Path) -> None:
    src, tgt = mla_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path)
    cfg = TopkRidgeConfig(docs=DOCS, lam=0.01, score_lam=1e-6, score_slots=("rope_k", "index"), k_candidates=(1,),
                          center=True)
    with pytest.raises(ValueError, match="'index' cannot be scored"):
        fit("topk_ridge", cfg, ctx)


@pytest.mark.parametrize("family", ["gqa", "mla"])
def test_recolor_matches_target_covariance(tmp_path: Path, family: str) -> None:
    src, tgt = gqa_pair() if family == "gqa" else mla_pair()
    assert stage1_plugin("recolor").requires == Capability.NONE        # runs on MLA (DECISIONS #1)
    ctx = context(src, tgt, docset(4, 0), tmp_path, target_cov=True)
    cfg = RecolorConfig(docs=DOCS, radius=1, jitter=1e-6)
    m, rec = fit("recolor", cfg, ctx)
    mom = ctx.moments()
    checked = 0
    for lm in m.layers:
        gm = next(g for g in mom.groups.values() if lm.inputs[0][1] in g.group.slots)
        idx = gm.group.index(lm.inputs)
        n = gm.n
        sx = gm.xs[idx]
        cov_x = (gm.G[idx][:, idx] - torch.outer(sx, sx) / n) / n
        pos = tgt.cache.slot(lm.target_slot).layers.index(lm.target_layer)
        w = lm.d_out
        sy = gm.ys[lm.target_slot][pos * w:(pos + 1) * w]
        cov_y = (gm.yy_block[lm.target_slot][pos] - torch.outer(sy, sy) / n) / n
        if cov_x.shape[0] >= w and torch.linalg.matrix_rank(cov_x) == cov_x.shape[0]:
            A = lm.W.double()
            torch.testing.assert_close(A.T @ cov_x @ A, cov_y, rtol=1e-3, atol=1e-4)
            checked += 1
    assert checked >= len(m.layers) // 2
    assert set(rec["neighbourhoods"]) == {str(t) for t in range(tgt.cache.n_layers)}


def test_rwridge_uniform_weights_equal_centered_topk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    src, tgt = gqa_pair()
    docs = docset(4, 2)
    ctx = context(src, tgt, docs, tmp_path / "a", rw=(4, 8, 1))
    # gamma = 0: every weight is 1 after tempering -> the weighted fit is the plain centered ridge
    rw = RwridgeConfig(docs=DOCS, lam=0.01, score_lam=1e-6, score_slots=("k", "v"), k_candidates=(1, 2), gamma=0.0,
                       clip_min=0.1, clip_max=10.0, min_gap=8, query_every=4, sinks=1)
    m_rw, rec_rw = fit("rwridge", rw, ctx)
    ctx2 = context(src, tgt, docs, tmp_path / "b")
    tk = TopkRidgeConfig(docs=DOCS, lam=0.01, score_lam=1e-6, score_slots=("k", "v"), k_candidates=(1, 2),
                         center=True)
    m_tk, rec_tk = fit("topk_ridge", tk, ctx2)
    assert rec_rw["k"] == rec_tk["k"]
    for a in m_rw.layers:
        b = m_tk.layer(a.target_layer, a.target_slot)
        assert a.inputs == b.inputs
        assert a.x_mean.shape[0] == a.heads
        torch.testing.assert_close(a.W, b.W, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(a.x_mean, b.x_mean.expand_as(a.x_mean), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a.y_mean, b.y_mean, rtol=1e-5, atol=1e-6)


def test_rwridge_tempered_weights_change_the_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path, rw=(4, 8, 1))
    rw = RwridgeConfig(docs=DOCS, lam=0.01, score_lam=1e-6, score_slots=("k", "v"), k_candidates=(1,), gamma=0.5,
                       clip_min=0.1, clip_max=10.0, min_gap=8, query_every=4, sinks=1)
    m, rec = fit("rwridge", rw, ctx)
    assert rec["k"] == 1 and all(lm.x_mean.shape == (lm.heads, lm.d_in) for lm in m.layers)
    assert stage1_plugin("rwridge").requires == Capability.ATTENTION_SCORES
