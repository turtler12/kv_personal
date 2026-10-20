"""Stage1 Recolor (HeteroFold base): per target layer and slot, the closed-form moment-matching affine map over the fixed
source neighbourhood {pi - radius, pi, pi + radius} (paper Eq. 1-2, clipped and de-duplicated, ascending), read off
the fp64 moments with target covariances (``target_cov``): whiten the source, rotate onto the whitened target
(orthogonal Procrustes), recolor to the target covariance. Ports ``~/kvt_ref/kvt/moment_match.py``
(``recolor_from_moments``) and ``mapper.fit_heterofold_map_from_moments`` (population covariances /N in fp64, cast to
``GlobalsConfig.fit.solve_dtype``, eigenvalue floor ``jitter * (mean diag + jitter)``).

Needs no receiver capability (``requires = NONE``): it is pure moment algebra over cache slots, so it runs on MLA
pairs too (DECISIONS #1, the user's decision). Only ``attn_calib`` and the per-layer stage-2 losses are
capability-gated.
"""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from torch import Tensor

from kvt.config.schema import RecolorConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.ridge import _dtype, _square, build_map, fit_layers, stage1_rules
from kvt.models.base import Capability
from kvt.stats.base import GroupMoments


def alignment_neighbourhood(target_layer: int, n_source: int, n_target: int, *, radius: int) -> tuple[int, ...]:
    """HeteroFold layer alignment: pi(t) = round(t (S-1)/(T-1)) (Python round, half to even, as the old code; 0 when
    T == 1) and the source positions clip_[0, S-1]{pi - radius, pi, pi + radius}, de-duplicated, ascending."""
    center = 0 if n_target <= 1 else round(target_layer * (n_source - 1) / (n_target - 1))
    return tuple(sorted({min(max(center + off, 0), n_source - 1) for off in (-radius, 0, radius)}))


def _symmetric_power(matrix: Tensor, power: float, *, floor: float) -> Tensor:
    """``matrix ** power`` of a symmetric PSD matrix by eigendecomposition, eigenvalues clamped at ``floor``."""
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    scaled = torch.clamp(eigenvalues, min=floor).pow(power)
    return (eigenvectors * scaled.unsqueeze(-2)) @ eigenvectors.transpose(-2, -1)


def recolor_from_moments(cov_x: Tensor, cov_y: Tensor, cov_xy: Tensor, *, jitter: float) -> Tensor:
    """The Recolor matrix A [p, d] (``moment_match.recolor_from_moments``): ``A = Sx^-1/2 U Q^T Sy^1/2`` with
    ``U S Q^T = svd(Sx^-1/2 Sxy Sy^-1/2)``; floors ``jitter * (mean diag + jitter)`` keep the inverse roots finite."""
    floor_x = jitter * (torch.diagonal(cov_x).mean().clamp_min(0.0) + jitter)
    floor_y = jitter * (torch.diagonal(cov_y).mean().clamp_min(0.0) + jitter)
    inv_sqrt_x = _symmetric_power(cov_x, -0.5, floor=float(floor_x))
    sqrt_y = _symmetric_power(cov_y, 0.5, floor=float(floor_y))
    inv_sqrt_y = _symmetric_power(cov_y, -0.5, floor=float(floor_y))
    u, _s, vh = torch.linalg.svd(inv_sqrt_x @ cov_xy @ inv_sqrt_y, full_matrices=False)
    return inv_sqrt_x @ (u @ vh) @ sqrt_y


def recolor_solve(gm: GroupMoments, x_index: Tensor, target_slot: str, target_layer_pos: int, *, width: int,
                  jitter: float, solve_dtype: str) -> tuple[Tensor, Tensor, Tensor]:
    """(A [p, width], x_mean [1, p], y_mean [width]) fp32 of one (target layer, slot) from the group moments: the
    centered sums (symmetrised) / n, cast to ``solve_dtype``, into :func:`recolor_from_moments`."""
    if gm.yy_block is None:
        raise ValueError("recolor needs moments collected with target_cov (yy_block)")
    work = _dtype(solve_dtype)
    n = float(gm.n)
    idx = x_index.to(gm.G.device)
    cols = slice(target_layer_pos * width, (target_layer_pos + 1) * width)
    sx, sy = gm.xs[idx], gm.ys[target_slot][cols]
    xx = _square(gm.G, idx) - torch.outer(sx, sx) / n
    xx = 0.5 * (xx + xx.transpose(0, 1))
    xy = gm.C[target_slot][:, cols][idx] - torch.outer(sx, sy) / n
    yy = gm.yy_block[target_slot][target_layer_pos] - torch.outer(sy, sy) / n
    yy = 0.5 * (yy + yy.transpose(0, 1))
    if xx.shape[0] < yy.shape[0]:
        raise ValueError(f"source feature dim {xx.shape[0]} must be >= target feature dim {yy.shape[0]}")
    coef = recolor_from_moments((xx / n).to(work), (yy / n).to(work), (xy / n).to(work), jitter=jitter)
    return coef.float(), (sx / n).to(work).float()[None], (sy / n).to(work).float()


@register_stage1
class Recolor:
    kind: ClassVar[str] = "recolor"
    Config: ClassVar[type] = RecolorConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = True

    def fit(self, cfg: RecolorConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        dtype = stage1_rules().fit.solve_dtype
        m = ctx.moments()
        n_src = len(ctx.groups[0].layers)
        n_tgt = ctx.tgt_cache.n_layers

        def band(t: int) -> tuple[int, ...]:
            return alignment_neighbourhood(t, n_src, n_tgt, radius=cfg.radius)

        layers = fit_layers(m, ctx.routing, ctx.groups, ctx.tgt_cache, band, recolor_solve,
                            lambda s: {"jitter": cfg.jitter, "solve_dtype": dtype})
        out = build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache, layers)
        return out, {"kind": self.kind, "radius": cfg.radius, "jitter": cfg.jitter,
                     "neighbourhoods": {str(t): list(band(t)) for t in range(n_tgt)}}
