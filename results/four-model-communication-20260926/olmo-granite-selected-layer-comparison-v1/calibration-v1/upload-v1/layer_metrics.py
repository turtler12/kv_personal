"""Descriptive all-layer CKA and frozen layer-correspondence utilities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True)
class FrozenLayerMapping:
    """A TRAIN-derived mapping that can only be applied, never updated."""

    source_by_target: tuple[int, ...]
    strategy: str
    source_layers: int
    target_layers: int
    train_documents: int

    def __post_init__(self) -> None:
        learned = {"independent_argmax", "monotone_maximum_sum"}
        fixed = {"normalized_depth", "source0_anchor"}
        if (
            self.strategy not in learned | fixed
            or self.source_layers <= 0
            or self.target_layers <= 0
            or (self.strategy in learned and self.train_documents <= 0)
            or (self.strategy in fixed and self.train_documents != 0)
            or len(self.source_by_target) != self.target_layers
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < self.source_layers
                for index in self.source_by_target
            )
            or (
                self.strategy in {"monotone_maximum_sum", "normalized_depth"}
                and any(
                    left > right
                    for left, right in zip(
                        self.source_by_target, self.source_by_target[1:]
                    )
                )
            )
        ):
            raise ValueError("frozen layer mapping is malformed")


def _floating_tensor(value: Any, *, name: str, ndim: int, torch: Any) -> Any:
    if not isinstance(value, torch.Tensor) or value.ndim != ndim:
        raise ValueError(f"{name} must be a rank-{ndim} torch tensor")
    if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite and floating point")
    return value


def centered_linear_cka(source: Any, target: Any, torch: Any) -> Any:
    """Return exact centered linear CKA for every source/target layer pair.

    Inputs have shape ``[layers, shared_tokens, features]``. Feature widths may
    differ. Token Gram matrices are formed in float32 on CUDA, then centering,
    inner products, and normalization accumulate in float64.
    """

    source = _floating_tensor(source, name="source", ndim=3, torch=torch)
    target = _floating_tensor(target, name="target", ndim=3, torch=torch)
    if source.device != target.device:
        raise ValueError("source and target must share one device")
    if source.shape[1] != target.shape[1] or source.shape[1] < 4:
        raise ValueError("CKA requires the same token count with at least four samples")
    if min(source.shape[0], source.shape[2], target.shape[0], target.shape[2]) <= 0:
        raise ValueError("CKA dimensions must be positive")

    gram_dtype = torch.float32 if source.device.type == "cuda" else torch.float64

    def centered_grams(value: Any) -> Any:
        work = value.to(dtype=gram_dtype)
        work = work - work.mean(dim=1, keepdim=True)
        grams = torch.matmul(work, work.transpose(1, 2)).to(dtype=torch.float64)
        # Double centering is explicit so the returned statistic is defined by
        # centered token Gram matrices even when input roundoff leaves tiny means.
        return (
            grams
            - grams.mean(dim=1, keepdim=True)
            - grams.mean(dim=2, keepdim=True)
            + grams.mean(dim=(1, 2), keepdim=True)
        )

    source_grams = centered_grams(source)
    target_grams = centered_grams(target)
    source_flat = source_grams.flatten(1)
    target_flat = target_grams.flatten(1)
    numerator = source_flat @ target_flat.T
    source_norm = torch.linalg.vector_norm(source_flat, dim=1)
    target_norm = torch.linalg.vector_norm(target_flat, dim=1)
    denominator = source_norm[:, None] * target_norm[None, :]
    if (
        not bool(torch.isfinite(numerator).all())
        or not bool(torch.isfinite(denominator).all())
        or bool((denominator <= 0).any())
    ):
        raise ValueError("CKA is undefined for zero-variance or nonfinite layers")
    result = numerator / denominator
    if not bool(torch.isfinite(result).all()):
        raise ValueError("CKA produced nonfinite scores")
    # Cauchy-Schwarz bounds exact CKA in [0,1]; clamp only floating roundoff.
    tolerance = 1e-10
    if bool((result < -tolerance).any()) or bool((result > 1 + tolerance).any()):
        raise ValueError("CKA escaped its mathematical bounds")
    return result.clamp(0.0, 1.0)


def masked_centered_linear_cka(source: Any, target: Any, torch: Any) -> dict[str, Any]:
    """Return descriptive CKA with exact-zero layers represented as null.

    The public strict CKA function remains the assertion-oriented API. This
    companion is for evidence where a model has structurally constant cache
    channels. It never adds epsilon and never converts an undefined cell to a
    numerical score.
    """

    source = _floating_tensor(source, name="source", ndim=3, torch=torch)
    target = _floating_tensor(target, name="target", ndim=3, torch=torch)
    if source.device != target.device:
        raise ValueError("source and target must share one device")
    if source.shape[1] != target.shape[1] or source.shape[1] < 4:
        raise ValueError("CKA requires the same token count with at least four samples")
    if min(source.shape[0], source.shape[2], target.shape[0], target.shape[2]) <= 0:
        raise ValueError("CKA dimensions must be positive")
    gram_dtype = torch.float32 if source.device.type == "cuda" else torch.float64

    def grams(value: Any) -> Any:
        centered = value.to(dtype=gram_dtype)
        centered = centered - centered.mean(dim=1, keepdim=True)
        result = torch.matmul(centered, centered.transpose(1, 2)).to(dtype=torch.float64)
        return (result - result.mean(dim=1, keepdim=True)
                - result.mean(dim=2, keepdim=True)
                + result.mean(dim=(1, 2), keepdim=True))

    source_grams = grams(source).flatten(1)
    target_grams = grams(target).flatten(1)
    source_norms = torch.linalg.vector_norm(source_grams, dim=1)
    target_norms = torch.linalg.vector_norm(target_grams, dim=1)
    if not all(bool(torch.isfinite(value).all()) for value in (source_norms, target_norms)):
        raise ValueError("CKA Gram norms are nonfinite")
    source_defined = source_norms > 0
    target_defined = target_norms > 0
    numerator = source_grams @ target_grams.T
    if not bool(torch.isfinite(numerator).all()):
        raise ValueError("CKA inner products are nonfinite")
    defined_tensor = source_defined[:, None] & target_defined[None, :]
    denominator = source_norms[:, None] * target_norms[None, :]
    # One is only a placeholder for cells that remain masked and serialize as
    # null; it is never used as an epsilon or as a reported score.
    safe_denominator = torch.where(defined_tensor, denominator, torch.ones_like(denominator))
    result = numerator / safe_denominator
    tolerance = 1e-10
    valid_values = result[defined_tensor]
    if (not bool(torch.isfinite(valid_values).all())
            or bool((valid_values < -tolerance).any())
            or bool((valid_values > 1 + tolerance).any())):
        raise ValueError("CKA escaped its mathematical bounds")
    result_rows = result.clamp(0.0, 1.0).detach().cpu().tolist()
    defined = defined_tensor.detach().cpu().tolist()
    scores = [[float(value) if defined[row][column] else None
               for column, value in enumerate(values)]
              for row, values in enumerate(result_rows)]
    source_defined_rows = source_defined.detach().cpu().tolist()
    target_defined_rows = target_defined.detach().cpu().tolist()
    return {
        "scores": scores,
        "defined": defined,
        "source_defined": [bool(value) for value in source_defined_rows],
        "target_defined": [bool(value) for value in target_defined_rows],
        "invalid_source_layers": [index for index, value in enumerate(source_defined_rows) if not value],
        "invalid_target_layers": [index for index, value in enumerate(target_defined_rows) if not value],
        "source_gram_norms": [float(value) for value in source_norms.detach().cpu().tolist()],
        "target_gram_norms": [float(value) for value in target_norms.detach().cpu().tolist()],
        "undefined_policy": "exact_zero_gram_norm_serialized_as_null",
    }


def mean_score_matrix(document_scores: Any, torch: Any) -> Any:
    """Average untouched per-document ``[source,target]`` score matrices."""

    scores = _floating_tensor(
        document_scores, name="document_scores", ndim=3, torch=torch
    )
    if min(scores.shape) <= 0:
        raise ValueError("document score inventory must be nonempty")
    result = scores.to(dtype=torch.float64).mean(dim=0)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("mean score matrix is nonfinite")
    return result


def _monotone_path(matrix: Any) -> tuple[int, ...]:
    source_layers, target_layers = matrix.shape
    # Each state stores both its exact float64 sum and complete path. Comparing
    # paths on exact score ties makes the result deterministic and lexicographically
    # lowest without relying on backend argmax tie behavior.
    states: list[tuple[float, tuple[int, ...]]] = [
        (float(matrix[source, 0].item()), (source,))
        for source in range(source_layers)
    ]
    for target in range(1, target_layers):
        next_states: list[tuple[float, tuple[int, ...]]] = []
        for source in range(source_layers):
            candidates = []
            for previous_source in range(source + 1):
                score, path = states[previous_source]
                candidates.append(
                    (score + float(matrix[source, target].item()), path + (source,))
                )
            best_score = max(score for score, _path in candidates)
            tied = [path for score, path in candidates if score == best_score]
            next_states.append((best_score, min(tied)))
        states = next_states
    best_score = max(score for score, _path in states)
    return min(path for score, path in states if score == best_score)


def freeze_mapping(
    train_document_scores: Any, torch: Any, *, monotone: bool = False
) -> FrozenLayerMapping:
    """Freeze a TRAIN-only per-target mapping from document score matrices."""

    matrix = mean_score_matrix(train_document_scores, torch)
    source_layers, target_layers = matrix.shape
    if monotone:
        mapping = _monotone_path(matrix)
        strategy = "monotone_maximum_sum"
    else:
        # torch.argmax returns the first index on a tie, which is the required
        # deterministic lowest-source-layer rule.
        mapping = tuple(
            int(index)
            for index in torch.argmax(matrix, dim=0).detach().cpu().tolist()
        )
        strategy = "independent_argmax"
    return FrozenLayerMapping(
        source_by_target=mapping,
        strategy=strategy,
        source_layers=source_layers,
        target_layers=target_layers,
        train_documents=int(train_document_scores.shape[0]),
    )


def evaluate_frozen_mapping(
    test_document_scores: Any,
    mapping: FrozenLayerMapping,
    baseline: FrozenLayerMapping,
    torch: Any,
) -> dict[str, Any]:
    """Describe a frozen mapping versus a frozen baseline on untouched documents."""

    scores = _floating_tensor(
        test_document_scores, name="test_document_scores", ndim=3, torch=torch
    )
    if not isinstance(mapping, FrozenLayerMapping) or not isinstance(
        baseline, FrozenLayerMapping
    ):
        raise TypeError("evaluation requires frozen TRAIN-derived mappings")
    if (
        scores.shape[0] <= 0
        or tuple(scores.shape[1:])
        != (mapping.source_layers, mapping.target_layers)
        or (mapping.source_layers, mapping.target_layers)
        != (baseline.source_layers, baseline.target_layers)
    ):
        raise ValueError("test score geometry differs from frozen mappings")
    rows = scores.to(dtype=torch.float64)
    targets = torch.arange(mapping.target_layers, device=rows.device)
    selected = rows[:, list(mapping.source_by_target), targets].mean(dim=1)
    controls = rows[:, list(baseline.source_by_target), targets].mean(dim=1)
    deltas = selected - controls
    if not bool(torch.isfinite(deltas).all()):
        raise ValueError("frozen mapping evaluation is nonfinite")
    selected_values = tuple(float(value) for value in selected.detach().cpu().tolist())
    baseline_values = tuple(float(value) for value in controls.detach().cpu().tolist())
    delta_values = tuple(float(value) for value in deltas.detach().cpu().tolist())
    return {
        "documents": len(delta_values),
        "mapping": mapping,
        "baseline": baseline,
        "selected_scores": selected_values,
        "baseline_scores": baseline_values,
        "paired_deltas": delta_values,
        "mean_selected_score": math.fsum(selected_values) / len(selected_values),
        "mean_baseline_score": math.fsum(baseline_values) / len(baseline_values),
        "mean_paired_delta": math.fsum(delta_values) / len(delta_values),
    }


def paired_bootstrap_ci(
    paired_deltas: Sequence[float],
    *,
    seed: int,
    samples: int = 10_000,
    confidence: float = 0.95,
) -> dict[str, float | int | bool]:
    """Return a deterministic percentile CI from paired document resampling."""

    import numpy as np

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or isinstance(samples, bool)
        or not isinstance(samples, int)
        or samples <= 0
        or not 0 < confidence < 1
    ):
        raise ValueError("bootstrap configuration is invalid")
    values = np.asarray(tuple(paired_deltas), dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("bootstrap requires at least two finite document deltas")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "documents": int(len(values)),
        "bootstrap_samples": samples,
        "confidence": confidence,
        "seed": seed,
        "mean": float(values.mean(dtype=np.float64)),
        "lower": float(lower),
        "upper": float(upper),
        "paired_by_document": True,
    }


@dataclass(frozen=True)
class CenteredKernelRidgeFit:
    """FIT-only standardization and kernel solve state for held-out evaluation."""

    source_fit: Any
    target_fit: Any
    source_means: Any
    source_stds: Any
    target_means: Any
    inverse_operators: Any
    lambdas: Any
    anchor_inverse_operator: Any
    anchor_lambda: float
    regularization_fraction: float
    fit_samples: int
    source_layers: int
    target_layers: int
    source_width: int
    target_width: int


@dataclass(frozen=True)
class MaskedCenteredKernelRidgeFit:
    """FIT-only ridge state plus exact target K/V variation masks."""

    fitted: CenteredKernelRidgeFit
    channel_defined: Any
    channel_centered_energy: Any


def _kernel_inverse(features: Any, torch: Any) -> tuple[Any, float]:
    kernel = features.to(dtype=torch.float64) @ features.to(dtype=torch.float64).T
    diagonal_mean = kernel.diagonal().mean()
    if not bool(torch.isfinite(kernel).all()) or not bool(
        torch.isfinite(diagonal_mean)
    ):
        raise ValueError("kernel Gram matrix is nonfinite")
    ridge = 0.01 * float(diagonal_mean.item())
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("kernel ridge scale is zero or nonfinite")
    identity = torch.eye(kernel.shape[0], dtype=torch.float64, device=kernel.device)
    inverse = torch.linalg.solve(kernel + ridge * identity, identity)
    if not bool(torch.isfinite(inverse).all()):
        raise ValueError("kernel ridge solve is nonfinite")
    return inverse, ridge


def fit_centered_kernel_ridge(
    source_fit: Any, target_fit: Any, torch: Any
) -> CenteredKernelRidgeFit:
    """Fit all source-layer-plus-anchor kernel operators using FIT rows only.

    ``source_fit`` is ``[source_layers, samples, source_width]`` and
    ``target_fit`` is ``[target_layers, samples, full_target_width]``. The
    target width must be even because its first and second halves are K and V.
    """

    source = _floating_tensor(source_fit, name="source_fit", ndim=3, torch=torch)
    target = _floating_tensor(target_fit, name="target_fit", ndim=3, torch=torch)
    if source.device != target.device:
        raise ValueError("FIT source and target must share one device")
    if source.shape[1] != target.shape[1] or source.shape[1] < 4:
        raise ValueError("ridge FIT inputs require the same sample count of at least four")
    if min(source.shape) <= 0 or min(target.shape) <= 0 or target.shape[2] % 2:
        raise ValueError("ridge FIT geometry or full K/V target width changed")

    # Float64 reductions make FIT statistics reproducible while standardized
    # feature tensors retain the input dtype for bounded memory.
    means = source.to(dtype=torch.float64).mean(dim=1, keepdim=True)
    centered = source.to(dtype=torch.float64) - means
    stds = torch.sqrt((centered.square()).mean(dim=1, keepdim=True)).clamp_min(1e-6)
    normalized = (centered / stds).to(dtype=source.dtype)
    target_means = target.to(dtype=torch.float64).mean(dim=1, keepdim=True)
    anchor = normalized[0]
    anchor_inverse, anchor_lambda = _kernel_inverse(anchor, torch)
    inverses = []
    lambdas = []
    for layer in range(source.shape[0]):
        # Concatenation is represented as a sum of token kernels. For layer 0
        # this is exactly two copies of the anchor features.
        features = torch.cat((normalized[layer], anchor), dim=1)
        inverse, ridge = _kernel_inverse(features, torch)
        inverses.append(inverse)
        lambdas.append(ridge)
    inverse_operators = torch.stack(inverses)
    lambda_tensor = torch.tensor(lambdas, dtype=torch.float64, device=source.device)
    if not bool(torch.isfinite(target_means).all()):
        raise ValueError("target FIT means are nonfinite")
    return CenteredKernelRidgeFit(
        source_fit=source,
        target_fit=target,
        source_means=means,
        source_stds=stds,
        target_means=target_means,
        inverse_operators=inverse_operators,
        lambdas=lambda_tensor,
        anchor_inverse_operator=anchor_inverse,
        anchor_lambda=anchor_lambda,
        regularization_fraction=0.01,
        fit_samples=int(source.shape[1]),
        source_layers=int(source.shape[0]),
        target_layers=int(target.shape[0]),
        source_width=int(source.shape[2]),
        target_width=int(target.shape[2]),
    )


def _variance_weighted_r2(
    prediction: Any, observed: Any, torch: Any
) -> float:
    residual = (prediction.to(dtype=torch.float64) - observed.to(dtype=torch.float64))
    denominator = observed.to(dtype=torch.float64).square().sum()
    numerator = residual.square().sum()
    if (
        not bool(torch.isfinite(numerator))
        or not bool(torch.isfinite(denominator))
        or float(denominator.item()) <= 0
    ):
        raise ValueError("held-out target K/V variance is zero or nonfinite")
    score = 1.0 - float((numerator / denominator).item())
    if not math.isfinite(score):
        raise ValueError("held-out ridge R2 is nonfinite")
    return score


def _document_r2(
    prediction: Any,
    observed: Any,
    torch: Any,
    *,
    samples_per_document: int,
) -> Any:
    if (
        isinstance(samples_per_document, bool)
        or not isinstance(samples_per_document, int)
        or samples_per_document <= 0
        or prediction.shape[0] % samples_per_document
    ):
        raise ValueError("held-out samples do not form equal nonempty documents")
    documents = prediction.shape[0] // samples_per_document
    values = [
        _variance_weighted_r2(
            prediction[index * samples_per_document : (index + 1) * samples_per_document],
            observed[index * samples_per_document : (index + 1) * samples_per_document],
            torch,
        )
        for index in range(documents)
    ]
    return torch.tensor(values, dtype=torch.float64, device=prediction.device)


def evaluate_centered_kernel_ridge(
    fitted: CenteredKernelRidgeFit,
    source_eval: Any,
    target_eval: Any,
    torch: Any,
    *,
    samples_per_document: int | None = None,
) -> dict[str, Any]:
    """Evaluate one FIT-only ridge object on held-out rows without refitting."""

    if not isinstance(fitted, CenteredKernelRidgeFit):
        raise TypeError("evaluation requires a FIT-only ridge object")
    source = _floating_tensor(source_eval, name="source_eval", ndim=3, torch=torch)
    target = _floating_tensor(target_eval, name="target_eval", ndim=3, torch=torch)
    if (
        source.device != fitted.source_fit.device
        or target.device != fitted.target_fit.device
        or source.shape[0] != fitted.source_layers
        or source.shape[2] != fitted.source_width
        or target.shape[0] != fitted.target_layers
        or target.shape[2] != fitted.target_width
        or source.shape[1] != target.shape[1]
        or source.shape[1] < 2
    ):
        raise ValueError("held-out ridge geometry differs from FIT geometry")

    normalized_fit = (
        (fitted.source_fit.to(dtype=torch.float64) - fitted.source_means)
        / fitted.source_stds
    )
    normalized_eval = (
        (source.to(dtype=torch.float64) - fitted.source_means)
        / fitted.source_stds
    )
    anchor_train = normalized_fit[0]
    anchor_eval = normalized_eval[0]
    anchor_cross = anchor_eval @ anchor_train.T
    anchor_projection = anchor_cross @ fitted.anchor_inverse_operator
    half = fitted.target_width // 2
    k_scores = torch.empty(
        (fitted.source_layers, fitted.target_layers),
        dtype=torch.float64,
        device=source.device,
    )
    v_scores = torch.empty_like(k_scores)
    anchor_k = torch.empty(
        fitted.target_layers, dtype=torch.float64, device=source.device
    )
    anchor_v = torch.empty_like(anchor_k)
    document_k = document_v = anchor_document_k = anchor_document_v = None
    if samples_per_document is not None:
        if (
            isinstance(samples_per_document, bool)
            or not isinstance(samples_per_document, int)
            or samples_per_document <= 0
            or source.shape[1] % samples_per_document
        ):
            raise ValueError("held-out samples do not form equal nonempty documents")
        documents = source.shape[1] // samples_per_document
        document_k = torch.empty(
            (documents, fitted.source_layers, fitted.target_layers),
            dtype=torch.float64,
            device=source.device,
        )
        document_v = torch.empty_like(document_k)
        anchor_document_k = torch.empty(
            (documents, fitted.target_layers),
            dtype=torch.float64,
            device=source.device,
        )
        anchor_document_v = torch.empty_like(anchor_document_k)

    for target_layer in range(fitted.target_layers):
        fit_values = fitted.target_fit[target_layer].to(dtype=torch.float64)
        mean = fitted.target_means[target_layer]
        fit_centered = fit_values - mean
        observed = target[target_layer].to(dtype=torch.float64) - mean
        anchor_prediction = anchor_projection @ fit_centered
        anchor_k[target_layer] = _variance_weighted_r2(
            anchor_prediction[:, :half], observed[:, :half], torch
        )
        anchor_v[target_layer] = _variance_weighted_r2(
            anchor_prediction[:, half:], observed[:, half:], torch
        )
        if samples_per_document is not None:
            assert anchor_document_k is not None and anchor_document_v is not None
            anchor_document_k[:, target_layer] = _document_r2(
                anchor_prediction[:, :half],
                observed[:, :half],
                torch,
                samples_per_document=samples_per_document,
            )
            anchor_document_v[:, target_layer] = _document_r2(
                anchor_prediction[:, half:],
                observed[:, half:],
                torch,
                samples_per_document=samples_per_document,
            )
        for source_layer in range(fitted.source_layers):
            cross = (
                normalized_eval[source_layer] @ normalized_fit[source_layer].T
                + anchor_cross
            )
            projection = cross @ fitted.inverse_operators[source_layer]
            prediction = projection @ fit_centered
            k_scores[source_layer, target_layer] = _variance_weighted_r2(
                prediction[:, :half], observed[:, :half], torch
            )
            v_scores[source_layer, target_layer] = _variance_weighted_r2(
                prediction[:, half:], observed[:, half:], torch
            )
            if samples_per_document is not None:
                assert document_k is not None and document_v is not None
                document_k[:, source_layer, target_layer] = _document_r2(
                    prediction[:, :half],
                    observed[:, :half],
                    torch,
                    samples_per_document=samples_per_document,
                )
                document_v[:, source_layer, target_layer] = _document_r2(
                    prediction[:, half:],
                    observed[:, half:],
                    torch,
                    samples_per_document=samples_per_document,
                )
    if not all(
        bool(torch.isfinite(value).all())
        for value in (k_scores, v_scores, anchor_k, anchor_v, fitted.lambdas)
    ):
        raise ValueError("held-out ridge output is nonfinite")
    result = {
        "k_r2": k_scores,
        "v_r2": v_scores,
        "anchor_k_r2": anchor_k,
        "anchor_v_r2": anchor_v,
        "lambdas": fitted.lambdas.clone(),
        "anchor_lambda": fitted.anchor_lambda,
        "fit_samples": fitted.fit_samples,
        "eval_samples": int(source.shape[1]),
        "regularization_fraction": fitted.regularization_fraction,
    }
    if samples_per_document is not None:
        assert (
            document_k is not None
            and document_v is not None
            and anchor_document_k is not None
            and anchor_document_v is not None
        )
        result.update(
            {
                "pooled_k_r2": k_scores,
                "pooled_v_r2": v_scores,
                "pooled_anchor_k_r2": anchor_k,
                "pooled_anchor_v_r2": anchor_v,
                "document_k_r2": document_k,
                "document_v_r2": document_v,
                "document_anchor_k_r2": anchor_document_k,
                "document_anchor_v_r2": anchor_document_v,
                "k_r2": document_k.mean(dim=0),
                "v_r2": document_v.mean(dim=0),
                "anchor_k_r2": anchor_document_k.mean(dim=0),
                "anchor_v_r2": anchor_document_v.mean(dim=0),
                "documents": int(document_k.shape[0]),
                "samples_per_document": samples_per_document,
            }
        )
    return result


def centered_kernel_ridge_predictability(
    source_fit: Any,
    target_fit: Any,
    source_eval: Any,
    target_eval: Any,
    torch: Any,
    *,
    samples_per_document: int | None = None,
) -> dict[str, Any]:
    """Fit on one split and return all-pair held-out K/V predictability."""

    fitted = fit_centered_kernel_ridge(source_fit, target_fit, torch)
    return evaluate_centered_kernel_ridge(
        fitted,
        source_eval,
        target_eval,
        torch,
        samples_per_document=samples_per_document,
    )


def fit_centered_kernel_ridge_with_mask(
    source_fit: Any, target_fit: Any, torch: Any
) -> MaskedCenteredKernelRidgeFit:
    """Fit ridge and freeze exact FIT-only K/V target-variation masks."""

    fitted = fit_centered_kernel_ridge(source_fit, target_fit, torch)
    half = fitted.target_width // 2
    centered = fitted.target_fit.to(dtype=torch.float64) - fitted.target_means
    energy = torch.stack(
        (centered[:, :, :half].square().sum(dim=(1, 2)),
         centered[:, :, half:].square().sum(dim=(1, 2))),
        dim=1,
    )
    if not bool(torch.isfinite(energy).all()):
        raise ValueError("target FIT channel energy is nonfinite")
    return MaskedCenteredKernelRidgeFit(
        fitted=fitted,
        channel_defined=energy > 0,
        channel_centered_energy=energy,
    )


def _prediction_metric_tensors(
    prediction: Any,
    observed: Any,
    torch: Any,
    *,
    samples_per_document: int | None,
) -> dict[str, Any]:
    """Compute pooled/document metrics on-device without scalar synchronization."""

    residual = prediction.to(dtype=torch.float64) - observed.to(dtype=torch.float64)
    squared_error = residual.square().sum()
    max_error = residual.abs().max()
    denominator = observed.to(dtype=torch.float64).square().sum()
    nan = torch.full((), float("nan"), dtype=torch.float64, device=prediction.device)
    r2 = torch.where(denominator > 0, 1.0 - squared_error / denominator, nan)
    document_r2 = None
    if samples_per_document is not None:
        documents = prediction.shape[0] // samples_per_document
        residual_docs = residual.reshape(documents, samples_per_document, -1)
        observed_docs = observed.to(dtype=torch.float64).reshape(
            documents, samples_per_document, -1
        )
        document_sse = residual_docs.square().sum(dim=(1, 2))
        document_denominator = observed_docs.square().sum(dim=(1, 2))
        document_r2 = torch.where(
            document_denominator > 0,
            1.0 - document_sse / document_denominator,
            torch.full_like(document_denominator, float("nan")),
        )
    return {
        "r2": r2,
        "squared_error": squared_error,
        "max_absolute_error": max_error,
        "document_r2": document_r2,
    }


def _empty_matrix(rows: int, columns: int, value: Any = None) -> list[list[Any]]:
    return [[value for _column in range(columns)] for _row in range(rows)]


def _required_float(value: float | None) -> float:
    if value is None:
        raise ValueError("required masked metric is undefined")
    return float(value)


def assert_masked_ridge_policy_matches(
    reference: MaskedCenteredKernelRidgeFit,
    refit: MaskedCenteredKernelRidgeFit,
    torch: Any,
) -> dict[str, Any]:
    """Require refit masks and all FIT-constant expected values to be exact."""

    if not isinstance(reference, MaskedCenteredKernelRidgeFit) or not isinstance(
        refit, MaskedCenteredKernelRidgeFit
    ):
        raise TypeError("policy comparison requires masked FIT objects")
    left, right = reference.fitted, refit.fitted
    if (left.target_layers, left.target_width) != (right.target_layers, right.target_width):
        raise ValueError("refit target geometry changed")
    if not bool(torch.equal(reference.channel_defined, refit.channel_defined)):
        raise ValueError("refit target channel mask changed")
    half = left.target_width // 2
    masks = reference.channel_defined.detach().cpu().tolist()
    for layer in range(left.target_layers):
        for channel, part in enumerate((slice(None, half), slice(half, None))):
            if not masks[layer][channel] and not bool(
                torch.equal(left.target_means[layer, 0, part], right.target_means[layer, 0, part])
            ):
                raise ValueError("refit FIT-constant expected value changed")
    return {
        "matches": True,
        "target_layers": left.target_layers,
        "fit_channel_defined": {
            "k": [bool(row[0]) for row in masks],
            "v": [bool(row[1]) for row in masks],
        },
        "constant_expected_values_exact": True,
    }


def evaluate_centered_kernel_ridge_with_mask(
    policy: MaskedCenteredKernelRidgeFit,
    source_eval: Any,
    target_eval: Any,
    torch: Any,
    *,
    samples_per_document: int | None = None,
) -> dict[str, Any]:
    """Evaluate with FIT-frozen masks and batched raw constant-channel errors."""

    if not isinstance(policy, MaskedCenteredKernelRidgeFit):
        raise TypeError("evaluation requires a FIT-only masked ridge object")
    fitted = policy.fitted
    source = _floating_tensor(source_eval, name="source_eval", ndim=3, torch=torch)
    target = _floating_tensor(target_eval, name="target_eval", ndim=3, torch=torch)
    if (
        source.device != fitted.source_fit.device
        or target.device != fitted.target_fit.device
        or tuple(source.shape[::2]) != (fitted.source_layers, fitted.source_width)
        or tuple(target.shape[::2]) != (fitted.target_layers, fitted.target_width)
        or source.shape[1] != target.shape[1]
        or source.shape[1] < 2
    ):
        raise ValueError("held-out ridge geometry differs from FIT geometry")
    if samples_per_document is not None and (
        isinstance(samples_per_document, bool)
        or not isinstance(samples_per_document, int)
        or samples_per_document <= 0
        or source.shape[1] % samples_per_document
    ):
        raise ValueError("held-out samples do not form equal nonempty documents")

    normalized_fit = (
        (fitted.source_fit.to(dtype=torch.float64) - fitted.source_means)
        / fitted.source_stds
    )
    normalized_eval = (
        (source.to(dtype=torch.float64) - fitted.source_means)
        / fitted.source_stds
    )
    anchor_train = normalized_fit[0]
    anchor_cross = normalized_eval[0] @ anchor_train.T
    anchor_projection = anchor_cross @ fitted.anchor_inverse_operator
    half = fitted.target_width // 2
    sources, targets = fitted.source_layers, fitted.target_layers
    names = ("k", "v")
    device = source.device
    pooled = {name: torch.empty((sources, targets), dtype=torch.float64, device=device)
              for name in names}
    squared = {name: torch.empty((sources, targets), dtype=torch.float64, device=device)
               for name in names}
    maximum = {name: torch.empty((sources, targets), dtype=torch.float64, device=device)
               for name in names}
    anchor_pooled = {name: torch.empty(targets, dtype=torch.float64, device=device)
                     for name in names}
    anchor_squared = {name: torch.empty(targets, dtype=torch.float64, device=device)
                      for name in names}
    anchor_maximum = {name: torch.empty(targets, dtype=torch.float64, device=device)
                      for name in names}
    documents = 0 if samples_per_document is None else source.shape[1] // samples_per_document
    document = ({name: torch.empty((documents, sources, targets), dtype=torch.float64, device=device)
                 for name in names} if documents else None)
    anchor_document = ({name: torch.empty((documents, targets), dtype=torch.float64, device=device)
                        for name in names} if documents else None)
    within_eval_energy = torch.empty((targets, 2), dtype=torch.float64, device=device)
    fit_mean_deviation_energy = torch.empty_like(within_eval_energy)
    observed_relative_fit_energy = torch.empty_like(within_eval_energy)
    slices = (slice(None, half), slice(half, None))

    for target_layer in range(targets):
        fit_centered = (
            fitted.target_fit[target_layer].to(dtype=torch.float64)
            - fitted.target_means[target_layer]
        )
        target64 = target[target_layer].to(dtype=torch.float64)
        observed = target64 - fitted.target_means[target_layer]
        eval_mean = target64.mean(dim=0, keepdim=True)
        eval_centered = target64 - eval_mean
        mean_delta = eval_mean - fitted.target_means[target_layer]
        anchor_prediction = anchor_projection @ fit_centered
        for channel, (name, part) in enumerate(zip(names, slices)):
            within_eval_energy[target_layer, channel] = eval_centered[:, part].square().sum()
            fit_mean_deviation_energy[target_layer, channel] = (
                source.shape[1] * mean_delta[:, part].square().sum()
            )
            observed_relative_fit_energy[target_layer, channel] = observed[:, part].square().sum()
            metrics = _prediction_metric_tensors(
                anchor_prediction[:, part], observed[:, part], torch,
                samples_per_document=samples_per_document,
            )
            anchor_pooled[name][target_layer] = metrics["r2"]
            anchor_squared[name][target_layer] = metrics["squared_error"]
            anchor_maximum[name][target_layer] = metrics["max_absolute_error"]
            if documents:
                assert anchor_document is not None and metrics["document_r2"] is not None
                anchor_document[name][:, target_layer] = metrics["document_r2"]
        for source_layer in range(sources):
            cross = (
                normalized_eval[source_layer] @ normalized_fit[source_layer].T
                + anchor_cross
            )
            prediction = (cross @ fitted.inverse_operators[source_layer]) @ fit_centered
            for name, part in zip(names, slices):
                metrics = _prediction_metric_tensors(
                    prediction[:, part], observed[:, part], torch,
                    samples_per_document=samples_per_document,
                )
                pooled[name][source_layer, target_layer] = metrics["r2"]
                squared[name][source_layer, target_layer] = metrics["squared_error"]
                maximum[name][source_layer, target_layer] = metrics["max_absolute_error"]
                if documents:
                    assert document is not None and metrics["document_r2"] is not None
                    document[name][:, source_layer, target_layer] = metrics["document_r2"]

    masks = policy.channel_defined.detach().cpu().tolist()
    energy_rows = policy.channel_centered_energy.detach().cpu().tolist()
    within_rows = within_eval_energy.detach().cpu().tolist()
    mean_rows = fit_mean_deviation_energy.detach().cpu().tolist()
    relative_rows = observed_relative_fit_energy.detach().cpu().tolist()
    pooled_rows = {name: pooled[name].detach().cpu().tolist() for name in names}
    anchor_rows = {name: anchor_pooled[name].detach().cpu().tolist() for name in names}
    document_rows = (
        {name: document[name].detach().cpu().tolist() for name in names}
        if document is not None else None
    )
    anchor_document_rows = (
        {name: anchor_document[name].detach().cpu().tolist() for name in names}
        if anchor_document is not None else None
    )

    def masked_matrix(name: str) -> list[list[float | None]]:
        channel = names.index(name)
        return [[(float(value) if masks[target_index][channel] else None)
                 for target_index, value in enumerate(row)]
                for row in pooled_rows[name]]

    def masked_anchor(name: str) -> list[float | None]:
        channel = names.index(name)
        return [(float(value) if masks[target_index][channel] else None)
                for target_index, value in enumerate(anchor_rows[name])]

    pooled_masked = {name: masked_matrix(name) for name in names}
    anchor_pooled_masked = {name: masked_anchor(name) for name in names}
    document_masked: dict[str, list[list[list[float | None]]]] | None = None
    anchor_document_masked: dict[str, list[list[float | None]]] | None = None
    if document_rows is not None and anchor_document_rows is not None:
        document_masked = {}
        anchor_document_masked = {}
        for channel, name in enumerate(names):
            document_masked[name] = [
                [[(float(value) if masks[target_index][channel] else None)
                  for target_index, value in enumerate(source_row)]
                 for source_row in document_row]
                for document_row in document_rows[name]
            ]
            anchor_document_masked[name] = [
                [(float(value) if masks[target_index][channel] else None)
                 for target_index, value in enumerate(row)]
                for row in anchor_document_rows[name]
            ]

    # FIT-informative primary scores must remain mathematically defined.
    for channel, name in enumerate(names):
        for target_index in range(targets):
            if not masks[target_index][channel]:
                continue
            values = [row[target_index] for row in pooled_masked[name]]
            values.append(anchor_pooled_masked[name][target_index])
            if document_masked is not None and anchor_document_masked is not None:
                values.extend(
                    document_masked[name][doc][source_index][target_index]
                    for doc in range(documents) for source_index in range(sources)
                )
                values.extend(
                    anchor_document_masked[name][doc][target_index]
                    for doc in range(documents)
                )
            if any(value is None or not math.isfinite(value) for value in values):
                raise ValueError("FIT-informative channel has undefined held-out R2")

    if document_masked is None or anchor_document_masked is None:
        primary = pooled_masked
        primary_anchor = anchor_pooled_masked
    else:
        primary = {
            name: [[
                (math.fsum(_required_float(document_masked[name][doc][source_index][target_index])
                           for doc in range(documents)) / documents
                 if masks[target_index][channel] else None)
                for target_index in range(targets)]
                for source_index in range(sources)]
            for channel, name in enumerate(names)
        }
        primary_anchor = {
            name: [
                (math.fsum(_required_float(anchor_document_masked[name][doc][target_index])
                           for doc in range(documents)) / documents
                 if masks[target_index][channel] else None)
                for target_index in range(targets)]
            for channel, name in enumerate(names)
        }

    unsupported = [
        {"target_layer": target_layer, "channel": names[channel],
         "evaluation_within_centered_energy": float(within_rows[target_layer][channel]),
         "evaluation_fit_mean_deviation_energy": float(mean_rows[target_layer][channel]),
         "evaluation_relative_fit_mean_energy": float(relative_rows[target_layer][channel])}
        for target_layer in range(targets)
        for channel in range(2)
        if not masks[target_layer][channel] and relative_rows[target_layer][channel] > 0
    ]
    constant_values = {
        name: [
            (fitted.target_means[layer, 0, part].detach().cpu().tolist()
             if not masks[layer][channel] else None)
            for layer in range(targets)
        ]
        for channel, (name, part) in enumerate(zip(names, slices))
    }
    result: dict[str, Any] = {
        "k_r2": primary["k"], "v_r2": primary["v"],
        "anchor_k_r2": primary_anchor["k"], "anchor_v_r2": primary_anchor["v"],
        "pooled_k_r2": pooled_masked["k"], "pooled_v_r2": pooled_masked["v"],
        "pooled_anchor_k_r2": anchor_pooled_masked["k"],
        "pooled_anchor_v_r2": anchor_pooled_masked["v"],
        "k_squared_error": squared["k"].detach().cpu().tolist(),
        "v_squared_error": squared["v"].detach().cpu().tolist(),
        "k_max_absolute_error": maximum["k"].detach().cpu().tolist(),
        "v_max_absolute_error": maximum["v"].detach().cpu().tolist(),
        "anchor_k_squared_error": anchor_squared["k"].detach().cpu().tolist(),
        "anchor_v_squared_error": anchor_squared["v"].detach().cpu().tolist(),
        "anchor_k_max_absolute_error": anchor_maximum["k"].detach().cpu().tolist(),
        "anchor_v_max_absolute_error": anchor_maximum["v"].detach().cpu().tolist(),
        "fit_channel_defined": {
            "k": [bool(row[0]) for row in masks], "v": [bool(row[1]) for row in masks]},
        "fit_channel_centered_energy": {
            "k": [float(row[0]) for row in energy_rows],
            "v": [float(row[1]) for row in energy_rows]},
        "fit_constant_expected_values": constant_values,
        "evaluation_within_centered_energy": {
            "k": [float(row[0]) for row in within_rows],
            "v": [float(row[1]) for row in within_rows]},
        "evaluation_fit_mean_deviation_energy": {
            "k": [float(row[0]) for row in mean_rows],
            "v": [float(row[1]) for row in mean_rows]},
        "evaluation_relative_fit_mean_energy": {
            "k": [float(row[0]) for row in relative_rows],
            "v": [float(row[1]) for row in relative_rows]},
        "unsupported_outer_variation": bool(unsupported),
        "unsupported_outer_variation_channels": unsupported,
        "lambdas": [float(value) for value in fitted.lambdas.detach().cpu().tolist()],
        "anchor_lambda": fitted.anchor_lambda,
        "fit_samples": fitted.fit_samples,
        "eval_samples": int(source.shape[1]),
        "undefined_policy": "fit_exact_zero_variance_r2_serialized_as_null",
    }
    if document_masked is not None and anchor_document_masked is not None:
        result.update({
            "document_k_r2": document_masked["k"],
            "document_v_r2": document_masked["v"],
            "document_anchor_k_r2": anchor_document_masked["k"],
            "document_anchor_v_r2": anchor_document_masked["v"],
            "documents": documents,
            "samples_per_document": samples_per_document,
        })
    return result

def equal_weight_masked_selection_score(result: dict[str, Any]) -> dict[str, Any]:
    """Build the fixed equal-K/V source-selection score from masked R2 evidence."""

    required = {"k_r2", "v_r2", "anchor_k_r2", "anchor_v_r2", "fit_channel_defined"}
    if not isinstance(result, dict) or not required <= set(result):
        raise ValueError("masked ridge result is incomplete")
    k_rows, v_rows = result["k_r2"], result["v_r2"]
    if not isinstance(k_rows, list) or not k_rows or len(v_rows) != len(k_rows):
        raise ValueError("masked ridge score matrices are malformed")
    targets = len(k_rows[0])
    masks = result["fit_channel_defined"]
    scores = _empty_matrix(len(k_rows), targets, 0.0)
    for source in range(len(k_rows)):
        if len(k_rows[source]) != targets or len(v_rows[source]) != targets:
            raise ValueError("masked ridge score geometry changed")
        for target in range(targets):
            total = 0.0
            for name, rows, anchors in (
                ("k", k_rows, result["anchor_k_r2"]),
                ("v", v_rows, result["anchor_v_r2"]),
            ):
                defined = masks[name][target]
                value, anchor = rows[source][target], anchors[target]
                if defined:
                    if value is None or anchor is None:
                        raise ValueError("informative channel has undefined selection score")
                    total += float(value) - float(anchor)
                elif value is not None or anchor is not None:
                    raise ValueError("constant channel R2 must be null")
            scores[source][target] = total / 2.0
    separate_means: dict[str, list[float | None]] = {}
    for name, rows, anchors in (
        ("k", k_rows, result["anchor_k_r2"]),
        ("v", v_rows, result["anchor_v_r2"]),
    ):
        informative = [index for index, value in enumerate(masks[name]) if value]
        separate_means[name] = [
            (math.fsum(float(rows[source][target]) - float(anchors[target])
                       for target in informative) / len(informative)
             if informative else None)
            for source in range(len(rows))
        ]
    return {
        "scores": scores,
        "weighting": "fixed_equal_k_v_constant_channel_zero_term",
        "informative_k_layers": sum(bool(value) for value in masks["k"]),
        "informative_v_layers": sum(bool(value) for value in masks["v"]),
        "informative_k_mean_delta_by_source": separate_means["k"],
        "informative_v_mean_delta_by_source": separate_means["v"],
        "target_layers": targets,
    }
