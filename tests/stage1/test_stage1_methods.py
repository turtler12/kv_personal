"""The stage-1 plug-in end to end on toy pairs: reldepth_ridge (intercept none / auto, NRMSE vs a direct computation,
NRMSE resume)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from stage1_helpers import context, design, docset, gqa_pair, mla_pair, strided

from kvt.config.schema import DocSetConfig, IdentityConfig, ReldepthRidgeConfig
from kvt.methods.base import stage1_plugin
from kvt.methods.nrmse import heldout_pass

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def fit(kind: str, cfg, ctx):  # noqa: ANN001, ANN201
    return stage1_plugin(kind)().fit(cfg, ctx)


def test_identity_is_exact_and_stats_free(tmp_path: Path) -> None:
    src, _ = gqa_pair()
    docs = docset(1, 0)
    ctx = context(src, src, docs, tmp_path)
    ctx.moments = lambda: (_ for _ in ()).throw(AssertionError("identity must not read moments"))
    m, rec = fit("identity", IdentityConfig(docs=DOCS), ctx)
    assert stage1_plugin("identity").stats == "none"
    assert rec == {"kind": "identity", "stats": "none"}
    assert len(m.layers) == sum(len(slot.layers) for slot in src.cache.mapped_slots)
    for lm in m.layers:
        assert lm.inputs == ((lm.target_layer, lm.target_slot),)
        assert torch.equal(lm.W, torch.eye(lm.d_out))
        assert lm.x_mean is None and lm.y_mean is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cache: replace(cache, n_layers=cache.n_layers + 1), "layer counts differ"),
        (lambda cache: replace(cache, slots=cache.slots[:-1]), "slot names differ"),
        (lambda cache: replace(cache, slots=(replace(cache.slots[0], layers=(0,)), *cache.slots[1:])),
         "geometry differs"),
        (lambda cache: replace(cache, slots=(replace(cache.slots[0], width=cache.slots[0].width + 1),
                                             *cache.slots[1:])), "geometry differs"),
        (lambda cache: replace(cache, slots=(replace(cache.slots[0], heads=cache.slots[0].heads + 1),
                                             *cache.slots[1:])), "geometry differs"),
    ],
)
def test_identity_refuses_incompatible_cache_geometry(tmp_path: Path, change, message: str) -> None:  # noqa: ANN001
    src, _ = gqa_pair()
    ctx = context(src, src, docset(1, 0), tmp_path)
    ctx.tgt_cache = change(ctx.tgt_cache)
    with pytest.raises(ValueError, match=message):
        fit("identity", IdentityConfig(docs=DOCS), ctx)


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


def test_heldout_resume_uses_rank0_maps_and_resume_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under TP a rank whose re-solved map differs from rank 0's scores rank 0's map (broadcast) and resumes where
    rank 0 resumes, so every rank runs the same docs."""
    import dataclasses

    from kvt.train import parallel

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
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-crash"))
    with pytest.raises(RuntimeError):
        heldout_pass({"m": m}, ctx, tag="crash", nll=False)
    tgt.prefill = real  # type: ignore[method-assign]
    other = dataclasses.replace(m, layers=tuple(dataclasses.replace(lm, W=lm.W * 1.001) for lm in m.layers))
    agreed: list[object] = []
    monkeypatch.setattr(parallel, "agree_map", lambda mm: m)                  # rank 0's map, as the broadcast gives
    monkeypatch.setattr(parallel, "agree", lambda v: agreed.append(v) or v)
    log: list[str] = []
    ctx.log = log.append
    assert heldout_pass({"m": other}, ctx, tag="crash", nll=False)["m"].nrmse() == whole
    assert any("resumed after 2/3" in s for s in log) and agreed and agreed[0][0] == 2
