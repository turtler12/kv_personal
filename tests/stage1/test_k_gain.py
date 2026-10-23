"""Variance-calibrated K (ReldepthRidgeConfig.k_gain): "none" is the old solve bitwise, the per-column in-sample SSE
sums to insample_sse, the gain on toy moments is the analytic sqrt(Syy / (Syy - SSE)) per head (clipped to [1, 4]),
and a "variance" fit scales exactly the k maps' head columns by it (v untouched)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from stage1_helpers import context, docset, gqa_pair

from kvt.config.keys import plain
from kvt.config.schema import ConfigError, DocSetConfig, ReldepthRidgeConfig
from kvt.methods.reldepth_ridge import K_GAIN_CLIP, _solve, k_gains
from kvt.methods.ridge import group_for, insample_sse, insample_sse_columns, ridge_from_moments
from kvt.stats.base import FeatureGroup, GroupMoments

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
CFG = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})


def _toy(n: int = 400, d: int = 10, heads: int = 2, hd: int = 3) -> tuple[GroupMoments, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    noise = torch.tensor([0.2] * hd + [1.5] * hd, dtype=torch.float64)       # head 0 well explained, head 1 poorly
    y = x @ torch.randn(d, heads * hd, generator=g, dtype=torch.float64) * 0.5 + noise * torch.randn(
        n, heads * hd, generator=g, dtype=torch.float64)
    grp = FeatureGroup(name="h", slots=("h",), layers=(0, 1), widths=(d // 2,))
    m = GroupMoments(group=grp, n=n, G=x.T @ x, xs=x.sum(0), C={"k": x.T @ y}, ys={"k": y.sum(0)},
                     yy_diag={"k": (y * y).sum(0)}, yy_block=None)
    return m, x, y


def test_k_gain_is_key_neutral_and_uncentered_only() -> None:
    assert plain(CFG) == plain(replace(CFG, k_gain="none"))
    assert plain(replace(CFG, k_gain="variance"))["k_gain"] == "variance"
    with pytest.raises(ConfigError):
        replace(CFG, center=True, k_gain="variance")


@pytest.mark.parametrize("intercept", [False, True])
def test_columns_sum_to_insample_sse(intercept: bool) -> None:
    m, _, _ = _toy()
    idx = torch.arange(10)
    W, _, ym = ridge_from_moments(m, idx, "k", 0, width=6, lam=0.01, center=False, intercept=intercept,
                                  solve_dtype="float64")
    sse, syy = insample_sse_columns(m, idx, "k", 0, W=W, y_mean=ym)
    want_sse, want_syy = insample_sse(m, idx, "k", 0, W=W, x_mean=None, y_mean=ym)
    assert float(sse.sum()) == pytest.approx(want_sse, rel=1e-10) and float(syy.sum()) == pytest.approx(want_syy)


def test_gain_is_analytic_on_toy_moments() -> None:
    m, x, y = _toy()
    idx = torch.arange(10)
    W, _, _ = ridge_from_moments(m, idx, "k", 0, width=6, lam=0.01, center=False, intercept=False,
                                 solve_dtype="float64")
    pred = x @ W.double()
    g = k_gains(*insample_sse_columns(m, idx, "k", 0, W=W, y_mean=None), heads=2)
    for h in range(2):
        c = slice(3 * h, 3 * h + 3)
        syy, sse = float((y[:, c] ** 2).sum()), float(((pred[:, c] - y[:, c]) ** 2).sum())
        assert float(g[h]) == pytest.approx(min(4.0, max(1.0, (syy / (syy - sse)) ** 0.5)), rel=1e-6)
        # least squares: Syy - SSE = sum yhat^2 (lam tiny), so g^2 = the key's second-moment ratio
        assert float(g[h]) ** 2 == pytest.approx(syy / float((pred[:, c] ** 2).sum()), rel=1e-3)
    assert 1.0 < float(g[0]) < float(g[1])                                    # the poorly explained head gains more
    # clipping: a perfect fit -> 1; SSE >= Syy (nothing explained) -> the upper clip
    assert k_gains(torch.zeros(4), torch.ones(4), 2).tolist() == [1.0, 1.0]
    assert k_gains(torch.full((4,), 2.0), torch.ones(4), 2).tolist() == [K_GAIN_CLIP[1]] * 2
    assert k_gains(torch.tensor([0.99, 0.99, 0.0, 0.0]), torch.ones(4), 2).tolist() == [K_GAIN_CLIP[1], 1.0]


def test_none_is_the_old_solve_and_variance_scales_k_heads(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path)
    none = _solve(CFG, ctx, every_choice=False)
    m = ctx.moments()
    for lm in none.base:                                  # the old solve: ridge_from_moments per (layer, slot), bitwise
        grp = group_for(ctx.routing[lm.target_slot], ctx.groups)
        slot = tgt.cache.slot(lm.target_slot)
        W, _, _ = ridge_from_moments(m.groups[grp.name], grp.index(lm.inputs), lm.target_slot,
                                     slot.layers.index(lm.target_layer), width=slot.width, lam=0.01, center=False,
                                     intercept=False, solve_dtype="float32")
        assert torch.equal(lm.W, W)
    assert "k_gain" not in none.rec
    var = _solve(replace(CFG, k_gain="variance"), ctx, every_choice=False)
    gains = var.rec["k_gain"]["gains"]                                       # type: ignore[index]
    assert sorted(gains) == ["0", "1", "2"]
    for a, b in zip(none.base, var.base, strict=True):
        if a.target_slot == "v":
            assert torch.equal(a.W, b.W)
            continue
        g = torch.tensor(gains[str(a.target_layer)], dtype=torch.float32)
        assert len(g) == a.heads and all(K_GAIN_CLIP[0] <= x <= K_GAIN_CLIP[1] for x in g.tolist())
        assert torch.equal(b.W, a.W * g.repeat_interleave(a.d_out // a.heads))
        grp = group_for(ctx.routing["k"], ctx.groups)
        sse, syy = insample_sse_columns(m.groups[grp.name], grp.index(a.inputs), "k", a.target_layer, W=a.W,
                                        y_mean=None)
        assert g.tolist() == pytest.approx(k_gains(sse, syy, a.heads).tolist(), rel=1e-6)
