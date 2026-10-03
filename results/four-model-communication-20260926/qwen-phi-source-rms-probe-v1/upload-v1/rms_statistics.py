"""Article-paired frozen gates for the Qwen source-key RMS probe."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


LAYERS = 32
K_GAIN_GATE = 0.02
V_NONINFERIORITY_FLOOR = -0.01
ROTATED_K_GAIN_GATE = 0.01
FIT_MEAN_K_GAIN_GATE = 0.01
K_LAYER_GATE = 20
BOOTSTRAP_SEED = 2026100213
BOOTSTRAP_SAMPLES = 10_000
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class RMSStatisticsError(RuntimeError):
    """Raw score evidence does not satisfy the frozen replay contract."""


def _channel(score: Mapping[str, Any], name: str, documents: int) -> list[float]:
    if set(score) != {
        "documents",
        "samples_per_document",
        "sse",
        "total",
        "pooled_r2",
        "document_r2",
        "article_macro_r2",
    }:
        raise RMSStatisticsError(f"{name} score keys changed")
    values = score["document_r2"]
    scalars = (score["sse"], score["total"], score["pooled_r2"], score["article_macro_r2"])
    if (
        score["documents"] != documents
        or score["samples_per_document"] != 8
        or not isinstance(values, list)
        or len(values) != documents
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (*scalars, *values))
        or not all(math.isfinite(float(value)) for value in (*scalars, *values))
        or score["total"] <= 0
    ):
        raise RMSStatisticsError(f"{name} score evidence changed")
    pooled = 1.0 - float(score["sse"]) / float(score["total"])
    macro = math.fsum(float(value) for value in values) / documents
    if not math.isclose(pooled, float(score["pooled_r2"]), rel_tol=0, abs_tol=1e-12):
        raise RMSStatisticsError(f"{name} pooled R2 does not replay")
    if not math.isclose(macro, float(score["article_macro_r2"]), rel_tol=0, abs_tol=1e-12):
        raise RMSStatisticsError(f"{name} article macro does not replay")
    return [float(value) for value in values]


def _layers(
    values: Sequence[Mapping[str, Any]], arm: str, documents: int
) -> tuple[list[list[float]], list[list[float]]]:
    if not isinstance(values, Sequence) or len(values) != LAYERS:
        raise RMSStatisticsError(f"{arm} must contain exactly 32 layers")
    by_k: list[list[float]] = []
    by_v: list[list[float]] = []
    for layer, result in enumerate(values):
        if not isinstance(result, Mapping) or set(result.get("eval", {})) != {"k", "v"}:
            raise RMSStatisticsError(f"{arm} layer {layer} evaluation changed")
        by_k.append(_channel(result["eval"]["k"], f"{arm}[{layer}].k", documents))
        by_v.append(_channel(result["eval"]["v"], f"{arm}[{layer}].v", documents))
    return by_k, by_v


def _bootstrap(values: list[float], documents: int, indices: Any, torch: Any) -> dict[str, Any]:
    tensor = torch.tensor(values, dtype=torch.float64, device="cpu")
    samples = tensor[indices].mean(dim=1)
    lower, upper = torch.quantile(
        samples, torch.tensor([0.025, 0.975], dtype=torch.float64, device="cpu")
    )
    return {
        "unit": "article",
        "shared_indices": True,
        "seed": BOOTSTRAP_SEED,
        "samples": BOOTSTRAP_SAMPLES,
        "confidence": 0.95,
        "mean": math.fsum(values) / documents,
        "lower": float(lower.item()),
        "upper": float(upper.item()),
    }


def summarize_split(
    baseline_layers: Sequence[Mapping[str, Any]],
    treatment_layers: Sequence[Mapping[str, Any]],
    rotated_layers: Sequence[Mapping[str, Any]],
    fit_mean_layers: Sequence[Mapping[str, Any]],
    torch: Any,
    *,
    split: str,
) -> dict[str, Any]:
    """Replay baseline and matched rotated-RMS comparisons for one split."""

    expected = {"selection": 32, "outer": 64}
    if split not in expected:
        raise RMSStatisticsError("split must be selection or outer")
    documents = expected[split]
    baseline_k, baseline_v = _layers(baseline_layers, "baseline", documents)
    treatment_k, treatment_v = _layers(treatment_layers, "treatment", documents)
    rotated_k, rotated_v = _layers(rotated_layers, "rotated_rms", documents)
    fit_mean_k, fit_mean_v = _layers(fit_mean_layers, "fit_mean_rms", documents)

    article_k: list[float] = []
    article_v: list[float] = []
    article_null_k: list[float] = []
    article_fit_mean_k: list[float] = []
    layer_k: list[float] = []
    layer_v: list[float] = []
    layer_null_k: list[float] = []
    layer_fit_mean_k: list[float] = []
    for layer in range(LAYERS):
        k_values = [treatment_k[layer][doc] - baseline_k[layer][doc] for doc in range(documents)]
        v_values = [treatment_v[layer][doc] - baseline_v[layer][doc] for doc in range(documents)]
        null_values = [treatment_k[layer][doc] - rotated_k[layer][doc] for doc in range(documents)]
        fit_mean_values = [
            treatment_k[layer][doc] - fit_mean_k[layer][doc] for doc in range(documents)
        ]
        layer_k.append(math.fsum(k_values) / documents)
        layer_v.append(math.fsum(v_values) / documents)
        layer_null_k.append(math.fsum(null_values) / documents)
        layer_fit_mean_k.append(math.fsum(fit_mean_values) / documents)
    for doc in range(documents):
        article_k.append(math.fsum(treatment_k[layer][doc] - baseline_k[layer][doc] for layer in range(LAYERS)) / LAYERS)
        article_v.append(math.fsum(treatment_v[layer][doc] - baseline_v[layer][doc] for layer in range(LAYERS)) / LAYERS)
        article_null_k.append(math.fsum(treatment_k[layer][doc] - rotated_k[layer][doc] for layer in range(LAYERS)) / LAYERS)
        article_fit_mean_k.append(
            math.fsum(
                treatment_k[layer][doc] - fit_mean_k[layer][doc]
                for layer in range(LAYERS)
            )
            / LAYERS
        )

    generator = torch.Generator(device="cpu").manual_seed(BOOTSTRAP_SEED)
    indices = torch.randint(
        0,
        documents,
        (BOOTSTRAP_SAMPLES, documents),
        generator=generator,
        device="cpu",
    )
    k_bootstrap = _bootstrap(article_k, documents, indices, torch)
    v_bootstrap = _bootstrap(article_v, documents, indices, torch)
    null_bootstrap = _bootstrap(article_null_k, documents, indices, torch)
    fit_mean_bootstrap = _bootstrap(article_fit_mean_k, documents, indices, torch)
    mean_k = math.fsum(layer_k) / LAYERS
    mean_v = math.fsum(layer_v) / LAYERS
    mean_null_k = math.fsum(layer_null_k) / LAYERS
    mean_fit_mean_k = math.fsum(layer_fit_mean_k) / LAYERS
    positive_k_layers = sum(value > 0 for value in layer_k)
    criteria = {
        "treatment_minus_baseline_mean_k_at_least_0_02": mean_k >= K_GAIN_GATE,
        "treatment_minus_baseline_k_bootstrap_lower_positive": k_bootstrap["lower"] > 0,
        "at_least_20_of_32_layers_improve_k": positive_k_layers >= K_LAYER_GATE,
        "treatment_minus_baseline_mean_v_at_least_negative_0_01": mean_v >= V_NONINFERIORITY_FLOOR,
        "treatment_minus_baseline_v_bootstrap_lower_at_least_negative_0_01": (
            v_bootstrap["lower"] >= V_NONINFERIORITY_FLOOR
        ),
        "treatment_minus_rotated_mean_k_at_least_0_01": mean_null_k >= ROTATED_K_GAIN_GATE,
        "treatment_minus_rotated_k_bootstrap_lower_positive": null_bootstrap["lower"] > 0,
        "treatment_minus_fit_mean_mean_k_at_least_0_01": (
            mean_fit_mean_k >= FIT_MEAN_K_GAIN_GATE
        ),
        "treatment_minus_fit_mean_k_bootstrap_lower_positive": (
            fit_mean_bootstrap["lower"] > 0
        ),
    }
    return {
        "split": split,
        "documents": documents,
        "layers": LAYERS,
        "raw": {
            "baseline_document_k": baseline_k,
            "baseline_document_v": baseline_v,
            "treatment_document_k": treatment_k,
            "treatment_document_v": treatment_v,
            "rotated_document_k": rotated_k,
            "rotated_document_v": rotated_v,
            "fit_mean_document_k": fit_mean_k,
            "fit_mean_document_v": fit_mean_v,
            "article_treatment_minus_baseline_k": article_k,
            "article_treatment_minus_baseline_v": article_v,
            "article_treatment_minus_rotated_k": article_null_k,
            "article_treatment_minus_fit_mean_k": article_fit_mean_k,
            "layer_treatment_minus_baseline_k": layer_k,
            "layer_treatment_minus_baseline_v": layer_v,
            "layer_treatment_minus_rotated_k": layer_null_k,
            "layer_treatment_minus_fit_mean_k": layer_fit_mean_k,
        },
        "mean_k_gain": mean_k,
        "mean_v_gain": mean_v,
        "mean_k_gain_over_rotated_rms": mean_null_k,
        "mean_k_gain_over_fit_mean_rms": mean_fit_mean_k,
        "k_improved_layers": positive_k_layers,
        "treatment_minus_baseline_k_bootstrap": k_bootstrap,
        "treatment_minus_baseline_v_bootstrap": v_bootstrap,
        "treatment_minus_rotated_k_bootstrap": null_bootstrap,
        "treatment_minus_fit_mean_k_bootstrap": fit_mean_bootstrap,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }


def classify_signal(selection: Mapping[str, Any], outer: Mapping[str, Any]) -> dict[str, Any]:
    if selection.get("split") != "selection" or outer.get("split") != "outer":
        raise RMSStatisticsError("classification split order changed")
    supported = selection.get("passed") is True and outer.get("passed") is True
    return {
        "selection": dict(selection),
        "outer": dict(outer),
        "classification": (
            "SOURCE_RMS_METADATA_LINEAR_SIGNAL"
            if supported
            else "SOURCE_RMS_METADATA_LINEAR_SIGNAL_NOT_SUPPORTED"
        ),
        **FLAGS,
    }


__all__ = [
    "BOOTSTRAP_SAMPLES",
    "BOOTSTRAP_SEED",
    "RMSStatisticsError",
    "classify_signal",
    "summarize_split",
]
