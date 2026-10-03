"""Pure numerical kernels for the frozen Qwen-to-Phi latent bottleneck probe.

This module performs no file, model, checkpoint, or device selection I/O.  The
caller supplies already-frozen feature blocks and native K/V targets.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


RIDGE_FRACTION = 0.01
SCALE_FLOOR = 1e-6
BOOTSTRAP_SEED = 2026100209
PROJECTION_SEED = 2026100210
BOOTSTRAP_SAMPLES = 10_000
TREATED_LAYERS = 25


@dataclass(frozen=True)
class FeatureNormalization:
    means: tuple[Any, ...]
    scales: tuple[Any, ...]
    widths: tuple[int, ...]
    source_dtype: Any


def _tensor(value: Any, name: str, ndim: int, torch: Any) -> Any:
    if not isinstance(value, torch.Tensor) or value.ndim != ndim:
        raise ValueError(f"{name} must be a rank-{ndim} tensor")
    if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite floating point")
    if min(value.shape) <= 0:
        raise ValueError(f"{name} has an empty dimension")
    return value


def _targets(value: Any, name: str, torch: Any) -> Any:
    if not isinstance(value, torch.Tensor) or value.ndim not in (2, 3):
        raise ValueError(
            f"{name} must have shape [samples,2,width] or [samples,2*width]"
        )
    target = _tensor(value, name, value.ndim, torch)
    if target.ndim == 2:
        if target.shape[1] % 2:
            raise ValueError(f"{name} width must split evenly into K and V")
        half = target.shape[1] // 2
        target = torch.stack((target[:, :half], target[:, half:]), dim=1)
    if target.ndim != 3 or target.shape[1] != 2:
        raise ValueError(f"{name} must have shape [samples,2,width] or [samples,2*width]")
    return target


def _validate_blocks(
    blocks: Sequence[Any], name: str, torch: Any, *, samples: int | None = None
) -> tuple[Any, ...]:
    if not isinstance(blocks, Sequence) or not blocks:
        raise ValueError(f"{name} must contain at least one feature block")
    values = tuple(_tensor(value, f"{name}[{index}]", 2, torch) for index, value in enumerate(blocks))
    count = int(values[0].shape[0])
    device, dtype = values[0].device, values[0].dtype
    if samples is not None and count != samples:
        raise ValueError(f"{name} sample count changed")
    if any(value.shape[0] != count or value.device != device or value.dtype != dtype for value in values):
        raise ValueError(f"{name} blocks must share samples, device, and dtype")
    return values


def fit_block_normalization(
    fit_blocks: Sequence[Any], torch: Any, *, scale_floor: float = SCALE_FLOOR
) -> tuple[Any, FeatureNormalization]:
    """Fit per-coordinate block normalization on FIT rows only."""

    blocks = _validate_blocks(fit_blocks, "fit_blocks", torch)
    if not math.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError("scale_floor must be finite and positive")
    means, scales, normalized = [], [], []
    for block in blocks:
        source64 = block.to(dtype=torch.float64)
        mean = source64.mean(dim=0, keepdim=True)
        centered = source64 - mean
        scale = torch.sqrt(centered.square().mean(dim=0, keepdim=True)).clamp_min(
            scale_floor
        )
        value = (centered / scale).to(dtype=block.dtype)
        if not bool(torch.isfinite(value).all()):
            raise ValueError("FIT feature normalization is nonfinite")
        means.append(mean)
        scales.append(scale)
        normalized.append(value)
    combined = torch.cat(normalized, dim=1)
    return combined, FeatureNormalization(
        means=tuple(means),
        scales=tuple(scales),
        widths=tuple(int(block.shape[1]) for block in blocks),
        source_dtype=blocks[0].dtype,
    )


def apply_block_normalization(
    blocks: Sequence[Any], fitted: FeatureNormalization, torch: Any
) -> Any:
    values = _validate_blocks(blocks, "eval_blocks", torch)
    if (
        len(values) != len(fitted.widths)
        or tuple(int(value.shape[1]) for value in values) != fitted.widths
        or any(value.dtype != fitted.source_dtype for value in values)
    ):
        raise ValueError("evaluation feature block geometry changed")
    normalized = [
        ((value.to(dtype=torch.float64) - mean) / scale).to(dtype=value.dtype)
        for value, mean, scale in zip(values, fitted.means, fitted.scales, strict=True)
    ]
    combined = torch.cat(normalized, dim=1)
    if not bool(torch.isfinite(combined).all()):
        raise ValueError("evaluation feature normalization is nonfinite")
    return combined


def fixed_gaussian_projection(
    width: int,
    torch: Any,
    *,
    maximum_width: int = 6144,
    rank: int = 256,
    seed: int = PROJECTION_SEED,
) -> Any:
    """Return the frozen CPU-float64 prefix of one shared Gaussian matrix."""

    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or not 0 < width <= maximum_width
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or rank <= 0
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError("invalid fixed projection geometry or seed")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(
        (maximum_width, rank), generator=generator, dtype=torch.float64, device="cpu"
    ) / math.sqrt(rank)
    return matrix[:width].clone()


def _kernel_stats(kernel: Any, ridge: float, torch: Any) -> dict[str, Any]:
    eigenvalues = torch.linalg.eigvalsh(kernel).to(dtype=torch.float64)
    tolerance = max(float(eigenvalues.abs().max().item()), 1.0) * 1e-10
    if float(eigenvalues.min().item()) < -tolerance:
        raise ValueError("kernel Gram matrix is not positive semidefinite")
    values = eigenvalues.clamp_min(0)
    trace = float(values.sum().item())
    squared_trace = float(values.square().sum().item())
    if trace <= 0 or squared_trace <= 0:
        raise ValueError("kernel trace is zero")
    numerical_tolerance = max(kernel.shape) * torch.finfo(torch.float64).eps * float(
        values.max().item()
    )
    numerical_rank = int((values > numerical_tolerance).sum().item())
    effective_rank = trace * trace / squared_trace
    effective_dof = float((values / (values + ridge)).sum().item())
    condition = (float(values.max().item()) + ridge) / (
        float(values.min().item()) + ridge
    )
    result = {
        "samples": int(kernel.shape[0]),
        "trace": trace,
        "mean_diagonal": trace / kernel.shape[0],
        "eigenvalues": [float(value) for value in values.detach().cpu().tolist()],
        "numerical_rank": numerical_rank,
        "effective_rank": effective_rank,
        "ridge_effective_degrees_of_freedom": effective_dof,
        "regularized_condition_number": condition,
        "ridge_lambda": ridge,
        "ridge_fraction": RIDGE_FRACTION,
    }
    if not all(
        math.isfinite(value)
        for key, value in result.items()
        if isinstance(value, float) and key != "eigenvalues"
    ):
        raise ValueError("kernel diagnostic is nonfinite")
    return result


def _scores(
    prediction: Any,
    observed: Any,
    *,
    samples_per_document: int,
    torch: Any,
) -> dict[str, Any]:
    if (
        isinstance(samples_per_document, bool)
        or not isinstance(samples_per_document, int)
        or samples_per_document <= 0
        or prediction.shape != observed.shape
        or prediction.shape[0] % samples_per_document
    ):
        raise ValueError("samples do not form equal nonempty documents")
    residual = prediction.to(dtype=torch.float64) - observed.to(dtype=torch.float64)
    documents = prediction.shape[0] // samples_per_document
    error = residual.square().reshape(documents, -1).sum(dim=1)
    total = observed.to(dtype=torch.float64).square().reshape(documents, -1).sum(dim=1)
    if not bool(torch.isfinite(error).all()) or not bool(torch.isfinite(total).all()) or bool(
        (total <= 0).any()
    ):
        raise ValueError("target variance is zero or nonfinite")
    document = 1.0 - error / total
    pooled = 1.0 - error.sum() / total.sum()
    if not bool(torch.isfinite(document).all()) or not bool(torch.isfinite(pooled)):
        raise ValueError("predictive R2 is nonfinite")
    values = [float(value) for value in document.detach().cpu().tolist()]
    return {
        "documents": documents,
        "samples_per_document": samples_per_document,
        "sse": float(error.sum().item()),
        "total": float(total.sum().item()),
        "pooled_r2": float(pooled.item()),
        "document_r2": values,
        "article_macro_r2": math.fsum(values) / len(values),
    }


def kernel_fit_evaluate_kv(
    kernel_fit: Any,
    kernel_eval_fit: Any,
    target_fit: Any,
    target_eval: Any,
    torch: Any,
    *,
    samples_per_document: int = 8,
    ridge_fraction: float = RIDGE_FRACTION,
) -> dict[str, Any]:
    """Fit one dual kernel and score native K/V on FIT and held-out rows."""

    fit_kernel = _tensor(kernel_fit, "kernel_fit", 2, torch).to(dtype=torch.float64)
    cross_kernel = _tensor(kernel_eval_fit, "kernel_eval_fit", 2, torch).to(
        dtype=torch.float64
    )
    fit_target = _targets(target_fit, "target_fit", torch).to(dtype=torch.float64)
    eval_target = _targets(target_eval, "target_eval", torch).to(dtype=torch.float64)
    count = fit_kernel.shape[0]
    if (
        fit_kernel.shape != (count, count)
        or cross_kernel.shape != (eval_target.shape[0], count)
        or fit_target.shape[0] != count
        or fit_target.shape[1:] != eval_target.shape[1:]
        or count < 4
        or not torch.allclose(fit_kernel, fit_kernel.T, rtol=1e-10, atol=1e-10)
        or not math.isfinite(ridge_fraction)
        or ridge_fraction != RIDGE_FRACTION
    ):
        raise ValueError("kernel ridge geometry or frozen ridge fraction changed")
    target_mean = fit_target.mean(dim=0, keepdim=True)
    centered_fit = fit_target - target_mean
    centered_eval = eval_target - target_mean
    diagonal_mean = float(fit_kernel.diagonal().mean().item())
    ridge = ridge_fraction * diagonal_mean
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("kernel ridge scale is zero or nonfinite")
    identity = torch.eye(count, dtype=torch.float64, device=fit_kernel.device)
    coefficient = torch.linalg.solve(fit_kernel + ridge * identity, centered_fit.reshape(count, -1))
    if not bool(torch.isfinite(coefficient).all()):
        raise ValueError("kernel ridge solve is nonfinite")
    fit_prediction = (fit_kernel @ coefficient).reshape_as(centered_fit)
    eval_prediction = (cross_kernel @ coefficient).reshape_as(centered_eval)
    result: dict[str, Any] = {
        "fit_samples": count,
        "eval_samples": int(eval_target.shape[0]),
        "target_width": int(fit_target.shape[2]),
        "target_fit_mean_finite": bool(torch.isfinite(target_mean).all()),
        "kernel": _kernel_stats(fit_kernel, ridge, torch),
        "fit": {},
        "eval": {},
    }
    for index, channel in enumerate(("k", "v")):
        result["fit"][channel] = _scores(
            fit_prediction[:, index],
            centered_fit[:, index],
            samples_per_document=samples_per_document,
            torch=torch,
        )
        result["eval"][channel] = _scores(
            eval_prediction[:, index],
            centered_eval[:, index],
            samples_per_document=samples_per_document,
            torch=torch,
        )
    return result


def fit_evaluate_kv(
    fit_blocks: Sequence[Any],
    eval_blocks: Sequence[Any],
    target_fit: Any,
    target_eval: Any,
    torch: Any,
    *,
    samples_per_document: int = 8,
    ridge_fraction: float = RIDGE_FRACTION,
    projection: Any | None = None,
) -> dict[str, Any]:
    """Normalize FIT-only feature blocks, fit dual ridge, and score K/V."""

    fit, normalization = fit_block_normalization(fit_blocks, torch)
    evaluation = apply_block_normalization(eval_blocks, normalization, torch)
    if projection is not None:
        matrix = _tensor(projection, "projection", 2, torch)
        if matrix.shape[0] != fit.shape[1]:
            raise ValueError("projection input width changed")
        matrix = matrix.to(device=fit.device, dtype=torch.float64)
        fit = fit.to(dtype=torch.float64) @ matrix
        evaluation = evaluation.to(dtype=torch.float64) @ matrix
    fit64 = fit.to(dtype=torch.float64)
    eval64 = evaluation.to(dtype=torch.float64)
    result = kernel_fit_evaluate_kv(
        fit64 @ fit64.T,
        eval64 @ fit64.T,
        target_fit,
        target_eval,
        torch,
        samples_per_document=samples_per_document,
        ridge_fraction=ridge_fraction,
    )
    result["features"] = {
        "blocks": len(normalization.widths),
        "block_widths": list(normalization.widths),
        "combined_width": int(sum(normalization.widths)),
        "projected_width": None if projection is None else int(projection.shape[1]),
        "scale_floor": SCALE_FLOOR,
        "fit_only_normalization": True,
        "minimum_scales": [float(scale.min().item()) for scale in normalization.scales],
        "maximum_scales": [float(scale.max().item()) for scale in normalization.scales],
    }
    return result


def paired_document_gate(
    delta_k: Any,
    delta_v: Any,
    torch: Any,
    *,
    seed: int = BOOTSTRAP_SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Apply the frozen per-split treated-layer support criteria."""

    k = _tensor(delta_k, "delta_k", 2, torch).to(dtype=torch.float64, device="cpu")
    v = _tensor(delta_v, "delta_v", 2, torch).to(dtype=torch.float64, device="cpu")
    if (
        k.shape != v.shape
        or k.shape[0] < 2
        or k.shape[1] != TREATED_LAYERS
        or isinstance(samples, bool)
        or not isinstance(samples, int)
        or samples <= 0
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError("paired-document gate geometry changed")
    layer_k = k.mean(dim=0)
    layer_v = v.mean(dim=0)
    document_joint = 0.5 * (k.mean(dim=1) + v.mean(dim=1))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(
        0,
        k.shape[0],
        (samples, k.shape[0]),
        generator=generator,
        device="cpu",
    )
    means = document_joint[indices].mean(dim=1)
    lower, upper = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    mean_k = float(layer_k.mean().item())
    mean_v = float(layer_v.mean().item())
    joint_layers = int(((layer_k > 0) & (layer_v > 0)).sum().item())
    lower_value, upper_value = float(lower.item()), float(upper.item())
    passed = mean_k >= 0.02 and mean_v >= 0.02 and lower_value > 0 and joint_layers >= 16
    return {
        "documents": int(k.shape[0]),
        "treated_layers": TREATED_LAYERS,
        "mean_k_gain": mean_k,
        "mean_v_gain": mean_v,
        "joint_strictly_improved_layers": joint_layers,
        "paired_document_bootstrap": {
            "seed": seed,
            "samples": samples,
            "confidence": 0.95,
            "mean": float(document_joint.mean().item()),
            "lower": lower_value,
            "upper": upper_value,
        },
        "criteria": {
            "mean_k_at_least_0_02": mean_k >= 0.02,
            "mean_v_at_least_0_02": mean_v >= 0.02,
            "bootstrap_lower_strictly_positive": lower_value > 0,
            "joint_layers_at_least_16_of_25": joint_layers >= 16,
        },
        "passed": passed,
    }


def classify_signal(
    selection_k: Any,
    selection_v: Any,
    outer_k: Any,
    outer_v: Any,
    torch: Any,
) -> dict[str, Any]:
    """Classify only when every frozen criterion passes on both splits."""

    selection = paired_document_gate(
        selection_k, selection_v, torch, seed=BOOTSTRAP_SEED
    )
    outer = paired_document_gate(outer_k, outer_v, torch, seed=BOOTSTRAP_SEED)
    supported = selection["passed"] is True and outer["passed"] is True
    return {
        "selection": selection,
        "outer": outer,
        "classification": (
            "LATENT_BOTTLENECK_LINEAR_SIGNAL"
            if supported
            else "LATENT_BOTTLENECK_LINEAR_SIGNAL_NOT_SUPPORTED"
        ),
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
