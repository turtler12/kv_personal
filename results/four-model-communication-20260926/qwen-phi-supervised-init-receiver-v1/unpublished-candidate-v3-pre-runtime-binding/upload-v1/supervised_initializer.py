"""Fixed reduced-rank ridge initializer for standardized receiver features."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


RIDGE_FRACTION = 0.01
DEFAULT_RANK = 256
SIGN_RULE = "largest-absolute-left-entry-nonnegative-lowest-index-tie"


@dataclass(frozen=True)
class ReducedRankRidgeResult:
    """Factors use the mathematical orientation ``prediction = X @ E @ D``."""

    encoder: Any
    decoder: Any
    diagnostics: dict[str, Any]


def _tensor(value: Any, name: str, torch: Any) -> Any:
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 tensor")
    if value.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must be float32 or float64")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} is nonfinite")
    return value


def _canonical_svd_signs(left: Any, right: Any, torch: Any) -> tuple[Any, Any]:
    """Resolve each SVD sign from the lowest-index largest-magnitude left entry."""

    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("SVD factor geometry changed")
    pivots = left.abs().argmax(dim=0)
    columns = torch.arange(left.shape[1], device=left.device)
    signs = torch.where(left[pivots, columns] < 0, -1.0, 1.0).to(left.dtype)
    return left * signs.unsqueeze(0), right * signs.unsqueeze(1)


def _chunked_objective(
    x: Any,
    y: Any,
    encoder: Any,
    decoder: Any,
    ridge_lambda: float,
    chunk_rows: int,
    torch: Any,
) -> tuple[float, float, float]:
    reconstruction = torch.zeros((), dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], chunk_rows):
        stop = min(start + chunk_rows, x.shape[0])
        residual = (x[start:stop] @ encoder) @ decoder - y[start:stop]
        reconstruction = reconstruction + residual.square().sum()
    regularizer = torch.zeros((), dtype=torch.float64, device=x.device)
    # Avoid materializing the full input_width x output_width coefficient.
    output_chunk = max(1, min(chunk_rows, decoder.shape[1]))
    for start in range(0, decoder.shape[1], output_chunk):
        stop = min(start + output_chunk, decoder.shape[1])
        regularizer = regularizer + (encoder @ decoder[:, start:stop]).square().sum()
    objective = reconstruction + ridge_lambda * regularizer
    return (
        float(reconstruction.item()),
        float(regularizer.item()),
        float(objective.item()),
    )


def _cholesky_relative_residual(
    regularized_gram: Any, cholesky: Any, chunk_rows: int, torch: Any
) -> float:
    error_squared = torch.zeros((), dtype=torch.float64, device=regularized_gram.device)
    for start in range(0, regularized_gram.shape[0], chunk_rows):
        stop = min(start + chunk_rows, regularized_gram.shape[0])
        residual = cholesky[start:stop] @ cholesky.T - regularized_gram[start:stop]
        error_squared = error_squared + residual.square().sum()
    denominator = regularized_gram.square().sum().sqrt()
    if not bool(torch.isfinite(error_squared)) or not bool(torch.isfinite(denominator)):
        raise ValueError("Cholesky residual is nonfinite")
    value = float((error_squared.sqrt() / denominator).item())
    if not math.isfinite(value) or value > 1e-10:
        raise ValueError("Cholesky residual exceeds the FP64 guard")
    return value


def fit_supervised_reduced_rank_ridge(
    x: Any,
    y: Any,
    *,
    rank: int = DEFAULT_RANK,
    ridge_fraction: float = RIDGE_FRACTION,
    chunk_rows: int = 128,
) -> ReducedRankRidgeResult:
    """Fit the exact rank-constrained solution to a regularized ridge objective.

    ``x`` and ``y`` must already contain the prospectively frozen FIT rows and
    FIT-only standardization. The function never centers, scales, or selects rows.
    """

    import torch

    source = _tensor(x, "x", torch)
    target = _tensor(y, "y", torch)
    if source.device != target.device or source.shape[0] != target.shape[0]:
        raise ValueError("x and y must share device and row count")
    rows, input_width = source.shape
    output_width = target.shape[1]
    if rows < 2 or input_width < 1 or output_width < 1:
        raise ValueError("ridge geometry is empty")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 < rank <= min(input_width, output_width)
    ):
        raise ValueError("rank is outside the factor geometry")
    if (
        isinstance(chunk_rows, bool)
        or not isinstance(chunk_rows, int)
        or chunk_rows <= 0
    ):
        raise ValueError("chunk_rows must be a positive integer")
    if (
        isinstance(ridge_fraction, bool)
        or not isinstance(ridge_fraction, (int, float))
        or not math.isfinite(float(ridge_fraction))
        or float(ridge_fraction) != RIDGE_FRACTION
    ):
        raise ValueError("ridge_fraction must remain exactly 0.01")

    source64 = source.to(dtype=torch.float64)
    target64 = target.to(dtype=torch.float64)
    gram = source64.T @ source64
    mean_diagonal = float(gram.diagonal().mean().item())
    ridge_lambda = RIDGE_FRACTION * mean_diagonal
    if not math.isfinite(ridge_lambda) or ridge_lambda <= 0:
        raise ValueError("ridge scale is zero or nonfinite")
    gram.diagonal().add_(ridge_lambda)
    cholesky, info = torch.linalg.cholesky_ex(gram, check_errors=False)
    if int(info.item()) != 0 or not bool(torch.isfinite(cholesky).all()):
        raise ValueError("regularized Gram matrix is not positive definite")
    cholesky_relative_residual = _cholesky_relative_residual(
        gram, cholesky, chunk_rows, torch
    )
    rhs = source64.T @ target64
    whitened = torch.linalg.solve_triangular(cholesky, rhs, upper=False)
    left, singular, right = torch.linalg.svd(whitened, full_matrices=False)
    if not (
        bool(torch.isfinite(left).all())
        and bool(torch.isfinite(singular).all())
        and bool(torch.isfinite(right).all())
    ):
        raise ValueError("whitened SVD is nonfinite")
    left_rank, right_rank = _canonical_svd_signs(left[:, :rank], right[:rank], torch)
    root_singular = singular[:rank].sqrt()
    weighted_left = left_rank * root_singular.unsqueeze(0)
    encoder64 = torch.linalg.solve_triangular(cholesky.T, weighted_left, upper=True)
    decoder64 = root_singular.unsqueeze(1) * right_rank
    if not bool(torch.isfinite(encoder64).all()) or not bool(
        torch.isfinite(decoder64).all()
    ):
        raise ValueError("reduced-rank factors are nonfinite")

    reconstruction, regularizer, objective = _chunked_objective(
        source64,
        target64,
        encoder64,
        decoder64,
        ridge_lambda,
        chunk_rows,
        torch,
    )
    zero_objective = float(target64.square().sum().item())
    full_objective = zero_objective - float(singular.square().sum().item())
    closed_form = zero_objective - float(singular[:rank].square().sum().item())
    objective_tolerance = 1e-9 * max(1.0, abs(closed_form), abs(objective))
    if (
        full_objective < -objective_tolerance
        or closed_form + objective_tolerance < full_objective
        or not math.isclose(objective, closed_form, rel_tol=1e-9, abs_tol=1e-7)
    ):
        raise ValueError("reduced-rank ridge objective identity failed")

    encoder = encoder64.to(dtype=torch.float32)
    decoder = decoder64.to(dtype=torch.float32)
    post_reconstruction, post_regularizer, post_objective = _chunked_objective(
        source64,
        target64,
        encoder.to(dtype=torch.float64),
        decoder.to(dtype=torch.float64),
        ridge_lambda,
        chunk_rows,
        torch,
    )
    factors_finite = bool(torch.isfinite(encoder).all()) and bool(
        torch.isfinite(decoder).all()
    )
    if not factors_finite:
        raise ValueError("post-cast factors are nonfinite")
    diagnostics = {
        "schema": "qwen-phi-supervised-reduced-rank-ridge/v1",
        "rows": int(rows),
        "input_width": int(input_width),
        "output_width": int(output_width),
        "rank": rank,
        "ridge_fraction": RIDGE_FRACTION,
        "ridge_lambda": ridge_lambda,
        "gram_mean_diagonal": mean_diagonal,
        "cholesky_info": int(info.item()),
        "cholesky_relative_residual": cholesky_relative_residual,
        "retained_singular_values": [
            float(value) for value in singular[:rank].detach().cpu().tolist()
        ],
        "zero_objective": zero_objective,
        "full_rank_ridge_objective": full_objective,
        "reduced_rank_closed_form_objective": closed_form,
        "reconstruction_sse": reconstruction,
        "regularizer_squared_norm": regularizer,
        "reduced_rank_chunked_objective": objective,
        "postcast_reconstruction_sse": post_reconstruction,
        "postcast_regularizer_squared_norm": post_regularizer,
        "postcast_objective": post_objective,
        "objective_relative_error": abs(objective - closed_form)
        / max(1.0, abs(closed_form)),
        "factorization_objective_relative_residual": abs(objective - closed_form)
        / max(1.0, abs(closed_form)),
        "full_rank_lower_bound_gap": closed_form - full_objective,
        "factors_finite": factors_finite,
        "factor_dtype": "torch.float32",
        "deterministic_sign_rule": SIGN_RULE,
        "chunk_rows": chunk_rows,
        "initialization_train_targets_used": True,
        "dev_or_validation_targets_used": False,
    }
    return ReducedRankRidgeResult(
        encoder=encoder, decoder=decoder, diagnostics=diagnostics
    )
