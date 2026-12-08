"""Immutable finite multi-token full-KL experiment settings and update math."""

import hashlib
import json

SETTINGS = dict(
    format="inkling-full-kl-v1",
    seed=7316,
    coefficients=16,
    updates=18,
    batch_documents=6,
    perturbation=0.1,
    learning_rate=0.05,
    learning_rate_exponent=0.602,
    coefficient_bound=1.0,
    gradient_norm_bound=1.0,
    tune_steps=[0, 6, 12, 18],
    continuation_tokens=64,
    initialization="all zero equals frozen base ridge",
    basis="frozen existing rank16 checkpoint; eight global visits x cached_k/cached_v",
    objective="exact native Small full-vocabulary FP32 forward KL, document-balanced64 rows",
    selection="strict minimum tune mean KL including step0; ties keep earlier checkpoint",
    qualification=dict(
        relative_kl_improvement=0.01,
        absolute_kl_improvement=1e-6,
        no_top1_regression=True,
        no_continuation_nll_regression=True,
    ),
    fit_requests=216,
    tune_requests=24,
    excluded_requests=12,
    teacher_requests=30,
    preflight_requests=4,
    public_requests_if_qualified=4,
    public_hyperparameter_selection=False,
    seal_access=False,
    external_publication=False,
)
SETTINGS_SHA = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def update(theta, plus, minus, direction, step):
    import torch

    theta, direction = torch.tensor(theta, dtype=torch.float64), torch.tensor(direction, dtype=torch.float64)
    if theta.shape != (16,) or direction.shape != theta.shape or not bool((direction.abs() == 1).all()):
        raise ValueError("sixteen Rademacher coefficients required")
    gradient = ((plus - minus) / (2 * SETTINGS["perturbation"])) * direction
    if not torch.isfinite(gradient).all():
        raise ValueError("nonfinite black-box objective")
    gradient *= min(1.0, SETTINGS["gradient_norm_bound"] / max(float(gradient.norm()), 1e-30))
    eta = SETTINGS["learning_rate"] / step ** SETTINGS["learning_rate_exponent"]
    return (theta - eta * gradient).clamp(-1, 1).tolist()


def qualified(baseline, candidate):
    q = SETTINGS["qualification"]
    return (
        baseline["mean_kl"] - candidate["mean_kl"]
        > max(q["absolute_kl_improvement"], baseline["mean_kl"] * q["relative_kl_improvement"])
        and candidate["top1_disagreement"] <= baseline["top1_disagreement"]
        and candidate["continuation_nll"] <= baseline["continuation_nll"]
    )
