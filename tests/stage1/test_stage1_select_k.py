"""The canonical k rule: ordering (NLL, then cosine, then time, then k), the boundary protocol on an identity map
(== the native next-token NLL, cosine 1), per-(k, doc) resume, invalid candidates."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from stage1_helpers import context, docset, gqa_pair
from torch.nn import functional as F

from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.ridge import fit_layers, relative_depth_band, ridge_from_moments
from kvt.methods.select_k import CandidateScore, decide, select
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig


def cs(k: int, nll: float, cos: float, ms: float, valid: bool = True) -> CandidateScore:
    return CandidateScore(k=k, digest=str(k), valid=valid, invalid_reason=None if valid else "x",
                          mean_nll=nll if valid else None, mean_cosine=cos if valid else None, mean_ms=ms)


def test_decision_order() -> None:
    assert decide([cs(1, 2.0, 0.5, 1.0), cs(2, 1.0, 0.1, 9.0), cs(4, 1.5, 0.9, 0.1)]) == 2          # NLL first
    assert decide([cs(1, 1.0, 0.5, 1.0), cs(2, 1.0, 0.7, 9.0), cs(4, 1.0, 0.6, 0.1)]) == 2          # then cosine
    assert decide([cs(1, 1.0, 0.5, 3.0), cs(2, 1.0, 0.5, 2.0), cs(4, 1.0, 0.5, 2.5)]) == 2          # then time
    assert decide([cs(4, 1.0, 0.5, 2.0), cs(2, 1.0, 0.5, 2.0), cs(1, 1.0, 0.5, 2.0)]) == 1          # then smaller k
    assert decide([cs(1, 0.1, 0.5, 2.0, valid=False), cs(2, 9.0, 0.5, 2.0)]) == 2                   # invalid skipped
    with pytest.raises(RuntimeError):
        decide([cs(1, 0.1, 0.5, 2.0, valid=False)])


def identity_map(adapter: FakeAdapter) -> SlotMap:
    layers = []
    for slot in adapter.cache.slots:
        for t in slot.layers:
            layers.append(SlotLayerMap(target_layer=t, target_slot=slot.name, inputs=((t, slot.name),),
                                       heads=slot.heads, W=torch.eye(slot.width), x_mean=None, y_mean=None))
    ident = adapter.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=adapter.cache.n_layers, layers=tuple(layers), meta={})


def test_identity_map_reproduces_native_boundary(tmp_path: Path) -> None:
    cfg = FakeConfig(family="gqa", layers=3, hidden=32, heads=4, kv_heads=2, head_dim=8, seed=11)
    a, b = FakeAdapter.build(cfg, name="same"), FakeAdapter.build(cfg, name="same")
    docs = docset(1, 3)
    ctx = context(a, b, docs, tmp_path)
    k, rec = select({1: identity_map(b)}, ctx)
    assert k == 1
    nlls = []
    for d in docs.select:
        ids = torch.tensor([list(d.ids)])
        logits = b.prefill(ids[:, :-1], logits_to_keep=1).logits[:, -1]
        nlls.append(float(F.cross_entropy(logits.float(), ids[:, -1])))
    cand = rec["candidates"][0]
    assert cand["mean_selection_nll"] == pytest.approx(sum(nlls) / len(nlls), rel=1e-5)
    assert cand["mean_attention_output_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert cand["valid"] and cand["mean_mapping_ms"] >= 0


def candidates(ctx) -> dict[int, SlotMap]:  # noqa: ANN001
    m = ctx.moments()
    out = {}
    for nu in (1, 2):
        layers = fit_layers(m, ctx.routing, ctx.groups, ctx.tgt_cache, lambda t, nu=nu: relative_depth_band(t, 2, 3, nu),
                            ridge_from_moments, lambda s: {"lam": 0.01, "center": True, "intercept": False,
                                                          "solve_dtype": "float32"})
        out[nu] = SlotMap(source=ctx.src_spec.identity(), receiver=ctx.tgt_spec.identity(),
                          n_target_layers=ctx.tgt_cache.n_layers, layers=tuple(layers), meta={})
    return out


def test_resume_per_k_and_doc(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 3)
    ref_ctx = context(src, tgt, docs, tmp_path / "ref")
    cands = candidates(ref_ctx)
    k_ref, rec_ref = select(cands, ref_ctx)

    ctx = context(src, tgt, docs, tmp_path / "run")
    real = tgt.forward
    calls = {"n": 0}

    def crashing(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == 4:          # (k=1, doc 0), (k=2, doc 0), (k=1, doc 1) done; crash on (k=2, doc 1)
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    tgt.forward = crashing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        select(cands, ctx)
    calls["n"] = -1000
    k, rec = select(cands, ctx)
    tgt.forward = real  # type: ignore[method-assign]
    resumed_forwards = calls["n"] + 1000
    assert resumed_forwards == 3      # only (k=2, doc 1), (k=1, doc 2), (k=2, doc 2) recomputed
    assert k == k_ref
    for a, b in zip(rec["candidates"], rec_ref["candidates"], strict=True):
        assert a["digest"] == b["digest"]
        assert a["mean_selection_nll"] == b["mean_selection_nll"]
        assert a["mean_attention_output_cosine"] == b["mean_attention_output_cosine"]


def test_non_finite_candidate_is_invalid(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 2)
    ctx = context(src, tgt, docs, tmp_path)
    cands = candidates(ctx)
    bad = cands[2]
    lm0 = bad.layers[0]
    nan = SlotLayerMap(target_layer=lm0.target_layer, target_slot=lm0.target_slot, inputs=lm0.inputs, heads=lm0.heads,
                       W=torch.full_like(lm0.W, math.nan), x_mean=lm0.x_mean, y_mean=lm0.y_mean)
    cands[2] = SlotMap(source=bad.source, receiver=bad.receiver, n_target_layers=bad.n_target_layers,
                       layers=(nan,) + bad.layers[1:], meta={})
    k, rec = select(cands, ctx)
    assert k == 1
    by_k = {c["k"]: c for c in rec["candidates"]}
    assert not by_k[2]["valid"] and "finite" in by_k[2]["invalid_reason"]
    assert by_k[2]["mean_selection_nll"] is None
