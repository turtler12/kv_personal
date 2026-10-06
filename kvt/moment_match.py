"""Closed-form moment-matching ("Recolor") KV-transfer map (HeteroFold, same family).

The centered ridge in :mod:`kvt.ridge` minimizes reconstruction MSE of the target K/V.
HeteroFold's *Recolor* stage instead produces the affine map that matches the target's
first two moments exactly: whiten the source design, align it to the whitened target with
an orthogonal Procrustes rotation, then recolor to the target covariance.

Given centered source ``Xc = X - mu_X`` (``[N, p]``) and target ``Yc = Y - mu_Y`` (``[N, d]``)
with sample covariances ``Sx, Sy`` and cross-covariance ``Sxy``:

    M  = Sx^{-1/2} @ Sxy @ Sy^{-1/2}          # whitened cross-covariance (p x d)
    M  = U S Qᵀ                               # thin SVD
    R* = U Qᵀ                                 # orthogonal Procrustes rotation (p x d)
    A  = Sx^{-1/2} @ R* @ Sy^{1/2}            # recolor  (p x d)

The paper's per-token RMS scalar ``r`` cancels out once the map is centered (it divides both
the whitened cross-covariance and the recolor symmetrically), so nothing beyond ``(mu_X, A,
mu_Y)`` is stored. The result is returned as a :class:`kvt.ridge.RidgeMap` — the identical
``(x_mean, coef, y_mean)`` triple the ridge produces — so it is a drop-in for the whole fit /
save / apply / selection path. The matched moments satisfy, in exact arithmetic,

    x_mean @ coef + (y_mean - x_mean @ coef) == y_mean      (mean)
    coefᵀ @ Sx @ coef == Sy                                 (covariance)

which the CPU exactness test checks directly.
"""

from __future__ import annotations

from typing import Any

from .ridge import RidgeMap, _check_design, _require_torch


def _symmetric_power(matrix: Any, power: float, *, floor: float) -> Any:
    """Return ``matrix ** power`` for a symmetric PSD ``matrix`` via eigendecomposition.

    Eigenvalues are clamped at ``floor`` so the inverse square root of a (near-)singular
    covariance stays finite; this is the numerical-stability jitter from the plan.
    """

    torch = _require_torch()
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    clamped = torch.clamp(eigenvalues, min=floor)
    scaled = clamped.pow(power)
    return (eigenvectors * scaled.unsqueeze(-2)) @ eigenvectors.transpose(-2, -1)


def fit_recolor_map(
    x: Any,
    y: Any,
    *,
    solve_dtype: str | None = None,
    jitter: float = 1e-6,
) -> RidgeMap:
    """Fit a centered moment-matching (Recolor) map from ``x`` to multi-output ``y``.

    ``x`` is ``[samples, p]`` and ``y`` is ``[samples, d]`` with ``p >= d`` (guaranteed here:
    the source design concatenates ``k >= 1`` layers of the shared head geometry, so ``p`` is a
    multiple of ``d``). Returns a :class:`RidgeMap` whose ``coef`` is the recolor matrix ``A``
    and whose ``regularization`` records the applied ``jitter`` for provenance.
    """

    torch = _require_torch()
    _check_design(x, y)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("fit_recolor_map expects 2-D [samples, features] tensors")
    if not (isinstance(jitter, int | float) and jitter > 0):
        raise ValueError("jitter must be a positive float")

    common_dtype = torch.promote_types(x.dtype, y.dtype)
    if common_dtype in {torch.float16, torch.bfloat16}:
        common_dtype = torch.float32
    if solve_dtype is not None:
        solve_dtypes = {"float32": torch.float32, "float64": torch.float64}
        if solve_dtype not in solve_dtypes:
            raise ValueError("solve_dtype must be 'float32' or 'float64'")
        common_dtype = solve_dtypes[solve_dtype]

    x_work = x.to(dtype=common_dtype)
    y_work = y.to(dtype=common_dtype, device=x.device)
    samples, p = x_work.shape
    d = y_work.shape[1]
    if p < d:
        raise ValueError(f"source feature dim {p} must be >= target feature dim {d}")

    x_mean = x_work.mean(dim=0)
    y_mean = y_work.mean(dim=0)
    x_centered = x_work - x_mean
    y_centered = y_work - y_mean
    del x_work, y_work

    denom = float(samples)
    cov_x = (x_centered.transpose(0, 1) @ x_centered) / denom
    cov_y = (y_centered.transpose(0, 1) @ y_centered) / denom
    cov_xy = (x_centered.transpose(0, 1) @ y_centered) / denom
    del x_centered, y_centered

    # Jitter floor scaled by the mean diagonal so it is dimensionless across KV feature scales.
    floor_x = jitter * (torch.diagonal(cov_x).mean().clamp_min(0.0) + jitter)
    floor_y = jitter * (torch.diagonal(cov_y).mean().clamp_min(0.0) + jitter)
    inv_sqrt_x = _symmetric_power(cov_x, -0.5, floor=float(floor_x))
    sqrt_y = _symmetric_power(cov_y, 0.5, floor=float(floor_y))
    inv_sqrt_y = _symmetric_power(cov_y, -0.5, floor=float(floor_y))

    whitened = inv_sqrt_x @ cov_xy @ inv_sqrt_y  # [p, d]
    u, _s, vh = torch.linalg.svd(whitened, full_matrices=False)  # u:[p,d] vh:[d,d]
    rotation = u @ vh  # orthogonal Procrustes R* (p x d)
    coef = inv_sqrt_x @ rotation @ sqrt_y  # recolor matrix A (p x d)

    return RidgeMap(
        x_mean=x_mean.detach().clone(),
        y_mean=y_mean.detach().clone(),
        coef=coef.detach().clone(),
        regularization=float(jitter),
    )
