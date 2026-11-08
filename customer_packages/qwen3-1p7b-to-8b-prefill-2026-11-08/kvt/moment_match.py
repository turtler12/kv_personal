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

from collections.abc import Iterable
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

    return recolor_from_moments(x_mean, y_mean, cov_x, cov_y, cov_xy, jitter=jitter)


def recolor_from_moments(
    x_mean: Any,
    y_mean: Any,
    cov_x: Any,
    cov_y: Any,
    cov_xy: Any,
    *,
    jitter: float = 1e-6,
) -> RidgeMap:
    """The Recolor solve given only the sufficient statistics ``(mu_X, mu_Y, Sx, Sy, Sxy)``.

    Recolor depends on the data ONLY through these first and second moments (see the module
    docstring), which is what lets :func:`streamed_recolor_moments` accumulate them in chunks
    without ever materializing the full ``[N, p]`` design. :func:`fit_recolor_map` calls this
    with its full-tensor moments, so its result is unchanged by the refactor.
    """

    torch = _require_torch()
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


def streamed_recolor_moments(chunks: Iterable[tuple[Any, Any]]) -> tuple[Any, Any, Any, Any, Any, int]:
    """Accumulate ``(mu_X, mu_Y, Sx, Sy, Sxy, N)`` over ``(x_chunk, y_chunk)`` row blocks.

    Each chunk is ``[n_i, p]`` / ``[n_i, d]`` (any float dtype, any device; all chunks on one
    device). Moments are permutation invariant, so the row order of the chunks is irrelevant.
    Accumulation is in float64 around a fixed shift ``c`` (the first chunk's mean):
    ``S = sum(x - c)``, ``G = sum((x - c)(x - c)^T)`` and ``Sigma = G/N - m m^T`` with
    ``m = S/N`` -- the shift keeps ``m`` small, so the one-pass formula has no catastrophic
    cancellation, and the result equals the two-pass full-tensor covariance to float64
    rounding. Returned tensors are float64 on the chunks' device (population covariances, /N,
    exactly as :func:`fit_recolor_map`).
    """

    torch = _require_torch()
    shift_x = shift_y = None
    sum_x = sum_y = gram_x = gram_y = gram_xy = None
    samples = 0
    for x_chunk, y_chunk in chunks:
        if x_chunk.ndim != 2 or y_chunk.ndim != 2 or x_chunk.shape[0] != y_chunk.shape[0]:
            raise ValueError("chunks must be 2-D [rows, features] with matching row counts")
        x64 = x_chunk.to(dtype=torch.float64)
        y64 = y_chunk.to(dtype=torch.float64, device=x64.device)
        if shift_x is None:
            shift_x, shift_y = x64.mean(dim=0), y64.mean(dim=0)
            p, d = x64.shape[1], y64.shape[1]
            sum_x = torch.zeros(p, dtype=torch.float64, device=x64.device)
            sum_y = torch.zeros(d, dtype=torch.float64, device=x64.device)
            gram_x = torch.zeros((p, p), dtype=torch.float64, device=x64.device)
            gram_y = torch.zeros((d, d), dtype=torch.float64, device=x64.device)
            gram_xy = torch.zeros((p, d), dtype=torch.float64, device=x64.device)
        x64 = x64 - shift_x
        y64 = y64 - shift_y
        sum_x += x64.sum(dim=0)
        sum_y += y64.sum(dim=0)
        gram_x += x64.transpose(0, 1) @ x64
        gram_y += y64.transpose(0, 1) @ y64
        gram_xy += x64.transpose(0, 1) @ y64
        samples += int(x64.shape[0])
        del x64, y64
    if samples == 0:
        raise ValueError("streamed_recolor_moments needs at least one non-empty chunk")
    n = float(samples)
    m_x, m_y = sum_x / n, sum_y / n
    cov_x = gram_x / n - torch.outer(m_x, m_x)
    cov_y = gram_y / n - torch.outer(m_y, m_y)
    cov_xy = gram_xy / n - torch.outer(m_x, m_y)
    cov_x = 0.5 * (cov_x + cov_x.transpose(0, 1))  # exact symmetry for eigh
    cov_y = 0.5 * (cov_y + cov_y.transpose(0, 1))
    return shift_x + m_x, shift_y + m_y, cov_x, cov_y, cov_xy, samples


def fit_recolor_map_streamed(
    chunks: Iterable[tuple[Any, Any]],
    *,
    solve_dtype: str = "float32",
    jitter: float = 1e-6,
) -> RidgeMap:
    """:func:`fit_recolor_map` from streamed moments (constant memory in the sample count).

    The moments are accumulated in float64 (:func:`streamed_recolor_moments`), cast to
    ``solve_dtype`` and passed to the same :func:`recolor_from_moments` solve, so the result
    equals the full-tensor fit to floating-point tolerance (not bit-for-bit: the covariance
    summation order differs, and is in fact more accurate here).
    """

    torch = _require_torch()
    if not (isinstance(jitter, int | float) and jitter > 0):
        raise ValueError("jitter must be a positive float")
    solve_dtypes = {"float32": torch.float32, "float64": torch.float64}
    if solve_dtype not in solve_dtypes:
        raise ValueError("solve_dtype must be 'float32' or 'float64'")
    work = solve_dtypes[solve_dtype]
    x_mean, y_mean, cov_x, cov_y, cov_xy, _n = streamed_recolor_moments(chunks)
    if cov_x.shape[0] < cov_y.shape[0]:
        raise ValueError(f"source feature dim {cov_x.shape[0]} must be >= target feature dim {cov_y.shape[0]}")
    return recolor_from_moments(
        x_mean.to(work), y_mean.to(work), cov_x.to(work), cov_y.to(work), cov_xy.to(work), jitter=jitter,
    )
