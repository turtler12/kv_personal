"""In-sample SSE read off the moments (kvt.methods.ridge.insample_sse) equals the SSE of the map applied to the
training rows, for the uncentered, intercept and centered solves of ridge_from_moments (synthetic moments, CPU)."""

from __future__ import annotations

import pytest
import torch

from kvt.methods.ridge import insample_sse, ridge_from_moments
from kvt.stats.base import FeatureGroup, GroupMoments


def _moments(n: int = 300, d: int = 12, w: int = 5, layers: int = 2) -> tuple[GroupMoments, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, d, generator=g, dtype=torch.float64) + 0.7
    y = x @ torch.randn(d, layers * w, generator=g, dtype=torch.float64) + 0.3 * torch.randn(
        n, layers * w, generator=g, dtype=torch.float64) + 1.5
    grp = FeatureGroup(name="h", slots=("h",), layers=(0, 1), widths=(d // 2,))
    m = GroupMoments(group=grp, n=n, G=x.T @ x, xs=x.sum(0), C={"t": x.T @ y}, ys={"t": y.sum(0)},
                     yy_diag={"t": (y * y).sum(0)}, yy_block=None)
    return m, x, y


@pytest.mark.parametrize(("center", "intercept"), [(False, False), (False, True), (True, False)])
def test_insample_sse_matches_direct(center: bool, intercept: bool) -> None:
    m, x, y = _moments()
    idx = torch.tensor([0, 2, 3, 5, 7, 8, 11])
    for pos in (0, 1):
        W, xm, ym = ridge_from_moments(m, idx, "t", pos, width=5, lam=0.01, center=center, intercept=intercept,
                                       solve_dtype="float64")
        xi, yt = x[:, idx], y[:, pos * 5:(pos + 1) * 5]
        pred = (xi if xm is None else xi - xm.double()) @ W.double() + (0 if ym is None else ym.double())
        sse_direct, syy_direct = float(((pred - yt) ** 2).sum()), float((yt * yt).sum())
        sse, syy = insample_sse(m, idx, "t", pos, W=W, x_mean=xm, y_mean=ym)
        assert syy == pytest.approx(syy_direct, rel=1e-12)
        assert sse == pytest.approx(sse_direct, rel=1e-6)
        assert 0 < sse < syy
