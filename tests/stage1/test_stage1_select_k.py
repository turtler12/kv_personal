"""The k rule: lowest mean held-out boundary NLL, then smaller k; the boundary protocol on an identity map (== the
native next-token NLL); one prefill per model per held-out doc for every candidate (NRMSE and NLL together);
per-doc resume; invalid candidates."""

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


def cs(k: int, nll: float, valid: bool = True) -> CandidateScore:
    return CandidateScore(k=k, digest=str(k), invalid_reason=None if valid else "x", mean_nll=nll if valid else None,
                          nrmse={})


def test_decision_order() -> None:
    assert decide([cs(1, 2.0), cs(2, 1.0), cs(4, 1.5)]) == 2          # lowest NLL
    assert decide([cs(4, 1.0), cs(2, 1.0), cs(1, 1.0)]) == 1          # ties -> smaller k
    assert decide([cs(1, 0.1, valid=False), cs(2, 9.0)]) == 2         # invalid skipped
    with pytest.raises(RuntimeError):
        decide([cs(1, 0.1, valid=False)])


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
    assert cand["valid"] and cand["nrmse"]["pooled"] == pytest.approx(0.0, abs=1e-2)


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


def test_one_prefill_per_model_per_doc(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 3)
    ctx = context(src, tgt, docs, tmp_path)
    cands = candidates(ctx)
    calls = {"src": 0, "tgt": 0}
    for name, a in (("src", src), ("tgt", tgt)):
        real = a.capture_slots

        def counted(*args, _real=real, _name=name, **kw):  # noqa: ANN002, ANN003, ANN202
            calls[_name] += 1
            return _real(*args, **kw)

        a.capture_slots = counted  # type: ignore[method-assign]
    select(cands, ctx)
    assert calls == {"src": 3, "tgt": 3}


def test_resume_per_doc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        if calls["n"] == 6:          # 3 receiver forwards per doc (capture prefill, k=1, k=2); crash on doc 1, k=2
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    tgt.forward = crashing  # type: ignore[method-assign]
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-crash"))  # empty slot caches: every receiver capture prefills
    with pytest.raises(RuntimeError, match="simulated crash"):
        select(cands, ctx)
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-resume"))
    calls["n"] = -1000
    k, rec = select(cands, ctx)
    tgt.forward = real  # type: ignore[method-assign]
    assert calls["n"] + 1000 == 6     # docs 1 and 2 recomputed (doc 0 restored)
    assert k == k_ref
    assert rec["candidates"] == rec_ref["candidates"]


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
