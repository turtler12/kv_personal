"""Centered ridge regression for KV-cache transfer maps."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any, TypeAlias, cast

Tensor: TypeAlias = Any


@dataclass(frozen=True, slots=True)
class RidgeMap:
    """A serialization-friendly centered affine map ``(x - x_mean) @ coef + y_mean``."""

    x_mean: Tensor
    y_mean: Tensor
    coef: Tensor
    regularization: float

    @property
    def coefficients(self) -> Tensor:
        """Regression coefficients with shape ``[..., x_features, y_features]``."""
        return self.coef

    @property
    def source_mean(self) -> Tensor:
        """Mean of the source/design tensor along the sample axis."""
        return self.x_mean

    @property
    def target_mean(self) -> Tensor:
        """Mean of the target/output tensor along the sample axis."""
        return self.y_mean

    def predict(self, x: Tensor) -> Tensor:
        """Apply the fitted affine ridge map."""
        _require_torch()
        return (x - self.x_mean.unsqueeze(-2)) @ self.coef + self.y_mean.unsqueeze(-2)

    def as_state_dict(self) -> dict[str, Tensor]:
        """Return deterministic tensor-only state suitable for torch.save."""
        torch = _require_torch()
        regularization = torch.as_tensor(
            self.regularization,
            dtype=self.coef.dtype,
            device=self.coef.device,
        )
        return {
            "x_mean": self.x_mean.detach().clone(),
            "y_mean": self.y_mean.detach().clone(),
            "coef": self.coef.detach().clone(),
            "regularization": regularization,
        }


def torch_available() -> bool:
    """Return whether PyTorch can be imported without importing it here."""
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def _require_torch() -> Any:
    try:
        module: ModuleType = importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover - depends on environment.
        raise RuntimeError("PyTorch is required for real KV-transfer ridge operations") from exc
    return cast(Any, module)


def _check_design(x: Tensor, y: Tensor) -> None:
    torch = _require_torch()
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError("x and y must have at least sample and feature dimensions")
    if x.shape[:-2] != y.shape[:-2]:
        raise ValueError("x and y batch dimensions must match")
    if x.shape[-2] != y.shape[-2]:
        raise ValueError("x and y must have the same sample count")
    if x.shape[-2] < 1:
        raise ValueError("at least one sample is required")
    if x.shape[-1] < 1 or y.shape[-1] < 1:
        raise ValueError("feature dimensions must be positive")
    if not torch.is_floating_point(x) or not torch.is_floating_point(y):
        raise TypeError("x and y must be floating-point tensors")
    from .mapper import _all_finite_chunked  # bounded temporaries (exact); lazy: mapper imports this module

    if not _all_finite_chunked(x) or not _all_finite_chunked(y):
        raise ValueError("x and y must contain only finite values")


def _solve_spd(matrix: Tensor, rhs: Tensor) -> Tensor:
    """Solve SPD systems without forming an inverse, using Cholesky when possible."""
    torch = _require_torch()
    factor, info = torch.linalg.cholesky_ex(matrix)
    if bool((info == 0).all().item()):
        return torch.cholesky_solve(rhs, factor)
    return torch.linalg.solve(matrix, rhs)


def fit_centered_ridge(
    x: Tensor,
    y: Tensor,
    *,
    regularization: object = 0.0,
    solve_dtype: str | None = None,
    standardize: bool = False,
    center: bool = True,
) -> RidgeMap:
    """Fit a (optionally centered) ridge map from ``x`` to multi-output ``y``.

    ``x`` and ``y`` are shaped ``[..., samples, features]``. Leading batch
    dimensions are solved independently and may represent layers, heads, or any
    deterministic grouping. The implementation solves ``(Xc.T @ Xc + λI) B =
    Xc.T @ Yc`` using Cholesky or a direct solver and never forms a matrix
    inverse.

    ``center`` (default True) subtracts the per-feature sample means, giving the
    centered/affine map ``(x - x_mean) @ coef + y_mean``. With ``center=False`` the
    means are held at zero, so the fit is a **pure linear, no-bias** map ``x @ coef``
    on the raw second moments -- the KV-Lingo-paper translator family (no intercept).
    """
    torch = _require_torch()
    _check_design(x, y)
    if not isinstance(regularization, int | float) or not math.isfinite(regularization):
        raise ValueError("regularization must be a finite float")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    regularization = float(regularization)

    common_dtype = torch.promote_types(x.dtype, y.dtype)
    # Cache shards are stored in BF16/FP16, but the experiment specification
    # requires covariance formation and the linear solve in float32. PyTorch's
    # Cholesky kernels also do not support low-precision CPU inputs.
    if common_dtype in {torch.float16, torch.bfloat16}:
        common_dtype = torch.float32
    if solve_dtype is not None:
        solve_dtypes = {"float32": torch.float32, "float64": torch.float64}
        if solve_dtype not in solve_dtypes:
            raise ValueError("solve_dtype must be 'float32' or 'float64'")
        common_dtype = solve_dtypes[solve_dtype]
    x_work = x.to(dtype=common_dtype)
    y_work = y.to(dtype=common_dtype, device=x.device)
    if center:
        x_mean = x_work.mean(dim=-2)
        y_mean = y_work.mean(dim=-2)
    else:  # no-bias: zero means -> predict() applies the pure linear map x @ coef
        x_mean = x_work.new_zeros(x_work.shape[:-2] + x_work.shape[-1:])
        y_mean = y_work.new_zeros(y_work.shape[:-2] + y_work.shape[-1:])
    x_centered = x_work - x_mean.unsqueeze(-2)
    y_centered = y_work - y_mean.unsqueeze(-2)
    del x_work, y_work

    x_scale = None
    y_scale = None
    if standardize:
        # Make λ dimensionless and invariant to the heterogeneous scale of KV
        # features. Constant features retain unit scale and therefore zero
        # centered contribution rather than producing NaNs.
        epsilon = torch.finfo(common_dtype).eps
        x_scale = torch.mean(x_centered.square(), dim=-2).sqrt()
        y_scale = torch.mean(y_centered.square(), dim=-2).sqrt()
        x_scale = torch.where(x_scale > epsilon, x_scale, torch.ones_like(x_scale))
        y_scale = torch.where(y_scale > epsilon, y_scale, torch.ones_like(y_scale))
        x_centered.div_(x_scale.unsqueeze(-2))
        y_centered.div_(y_scale.unsqueeze(-2))

    xt = x_centered.transpose(-2, -1)
    sample_count = int(x.shape[-2])
    feature_count = x.shape[-1]
    if regularization > 0 and sample_count < feature_count:
        # Woodbury-equivalent dual form. This avoids constructing and factoring a
        # huge feature-by-feature matrix during small real-checkpoint smoke fits.
        # X.T @ solve(X @ X.T + λI, Y) is exactly the same ridge solution.
        kernel = x_centered @ xt
        eye = torch.eye(sample_count, dtype=common_dtype, device=x.device)
        dual = _solve_spd(kernel + (regularization * eye), y_centered)
        coef = xt @ dual
    else:
        gram = xt @ x_centered
        eye = torch.eye(feature_count, dtype=common_dtype, device=x.device)
        rhs = xt @ y_centered
        coef = _solve_spd(gram + (regularization * eye), rhs)
    if standardize:
        assert x_scale is not None and y_scale is not None
        coef = coef * y_scale.unsqueeze(-2) / x_scale.unsqueeze(-1)
    return RidgeMap(
        x_mean=x_mean.detach().clone(),
        y_mean=y_mean.detach().clone(),
        coef=coef.detach().clone(),
        regularization=regularization,
    )


def ridge_from_moments(
    xx: Tensor,
    xy: Tensor,
    x_mean: Tensor,
    y_mean: Tensor,
    n: int,
    *,
    regularization: object = 0.0,
    solve_dtype: str = "float32",
    standardize: bool = False,
    center: bool = True,
) -> RidgeMap:
    """:func:`fit_centered_ridge` from second moments (``kvt.suffstats.Moments``) instead of the rows.

    ``xx`` ``[p, p]`` / ``xy`` ``[p, d]`` are the UNNORMALIZED sums over the ``n`` rows: centered
    (``sum (x - x_mean)(x - x_mean)^T``) for ``center=True``, raw (``sum x x^T``) for ``center=False`` -- exactly the
    ``Xc.T @ Xc`` / ``Xc.T @ Yc`` that :func:`fit_centered_ridge` forms, so ``(xx + λI) B = xy`` is the same system
    with the same λ, solved by the same :func:`_solve_spd` in ``solve_dtype`` (float32 as the full-tensor fits use for
    bf16 captures). Standardization uses the same per-feature RMS scales (``sqrt(diag/n)``, eps floor). The dual
    (Woodbury) branch :func:`fit_centered_ridge` takes when ``n < p`` is the identical solution in exact arithmetic;
    here the primal is always solved. Equal to the full-tensor fit to float tolerance (the moments are float64)."""
    torch = _require_torch()
    if not isinstance(regularization, int | float) or not math.isfinite(regularization):
        raise ValueError("regularization must be a finite float")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    regularization = float(regularization)
    solve_dtypes = {"float32": torch.float32, "float64": torch.float64}
    if solve_dtype not in solve_dtypes:
        raise ValueError("solve_dtype must be 'float32' or 'float64'")
    if xx.ndim != 2 or xx.shape[0] != xx.shape[1] or xy.ndim != 2 or xy.shape[0] != xx.shape[0]:
        raise ValueError("xx must be [p, p] and xy [p, d]")
    if n < 1:
        raise ValueError("at least one sample is required")
    work = solve_dtypes[solve_dtype]
    p, d = int(xy.shape[0]), int(xy.shape[1])
    if center:
        x_mean_w, y_mean_w = x_mean.to(work), y_mean.to(work)
    else:
        x_mean_w = torch.zeros(p, dtype=work, device=xx.device)
        y_mean_w = torch.zeros(d, dtype=work, device=xx.device)
    gram = xx.to(work)
    rhs = xy.to(work)
    x_scale = None
    if standardize:
        # fit_centered_ridge divides X by its per-feature RMS scale (sqrt(mean of squared (centered) features), eps
        # floor) and Y by its own, then multiplies the solution by y_scale / x_scale: the Y scale cancels exactly,
        # so only the X scale enters the moment form.
        epsilon = torch.finfo(work).eps
        x_scale = (torch.diagonal(xx).clamp_min(0.0) / n).sqrt().to(work)
        x_scale = torch.where(x_scale > epsilon, x_scale, torch.ones_like(x_scale))
        gram = gram / (x_scale.unsqueeze(-1) * x_scale.unsqueeze(-2))
        rhs = rhs / x_scale.unsqueeze(-1)
    eye = torch.eye(p, dtype=work, device=xx.device)
    coef = _solve_spd(gram + (regularization * eye), rhs)
    if not bool(torch.isfinite(coef).all().item()) and work != torch.float64:
        # Numerically singular in the solve dtype (e.g. n <= p rows, where the full-tensor fit switched to the dual
        # form): the same system solved in float64, cast back. Never taken when the fp32 solve is finite.
        print(f"[warn] ridge_from_moments: {solve_dtype} solve non-finite (n={n}, p={p}); re-solving in float64",
              flush=True)
        g64, r64 = xx.to(torch.float64), xy.to(torch.float64)
        if x_scale is not None:
            s64 = x_scale.to(torch.float64)
            g64, r64 = g64 / (s64.unsqueeze(-1) * s64.unsqueeze(-2)), r64 / s64.unsqueeze(-1)
        coef = _solve_spd(g64 + regularization * torch.eye(p, dtype=torch.float64, device=xx.device), r64).to(work)
    if x_scale is not None:
        coef = coef / x_scale.unsqueeze(-1)
    return RidgeMap(
        x_mean=x_mean_w.detach().clone(),
        y_mean=y_mean_w.detach().clone(),
        coef=coef.detach().clone(),
        regularization=regularization,
    )


def predict_centered_ridge(x: Tensor, model: RidgeMap) -> Tensor:
    """Apply a fitted centered ridge model."""
    return model.predict(x)


fit_ridge = fit_centered_ridge
