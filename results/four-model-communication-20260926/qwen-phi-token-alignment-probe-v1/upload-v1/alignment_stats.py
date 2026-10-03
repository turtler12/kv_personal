"""Article-paired decision statistics for the token-alignment probe."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


LAYERS = 32
MEAN_GATE = 0.02
JOINT_LAYER_GATE = 20
BOOTSTRAP_SEED = 2026100213
BOOTSTRAP_SAMPLES = 10_000
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class AlignmentStatisticsError(RuntimeError):
    """Raw score evidence does not satisfy the frozen replay contract."""


def _channel(score: Mapping[str, Any], name: str, documents: int | None) -> tuple[float, ...]:
    if set(score) != {
        "documents",
        "samples_per_document",
        "sse",
        "total",
        "pooled_r2",
        "document_r2",
        "article_macro_r2",
    }:
        raise AlignmentStatisticsError(f"{name} score keys changed")
    values = score["document_r2"]
    if (
        score["samples_per_document"] != 8
        or not isinstance(values, list)
        or not values
        or score["documents"] != len(values)
        or (documents is not None and len(values) != documents)
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values)
    ):
        raise AlignmentStatisticsError(f"{name} article scores changed")
    vector = tuple(float(value) for value in values)
    scalars = (
        score["sse"],
        score["total"],
        score["pooled_r2"],
        score["article_macro_r2"],
        *vector,
    )
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in scalars):
        raise AlignmentStatisticsError(f"{name} contains a nonnumeric score")
    if not all(math.isfinite(float(value)) for value in scalars) or score["total"] <= 0:
        raise AlignmentStatisticsError(f"{name} contains a nonfinite or degenerate score")
    macro = math.fsum(vector) / len(vector)
    if not math.isclose(macro, float(score["article_macro_r2"]), rel_tol=0, abs_tol=1e-12):
        raise AlignmentStatisticsError(f"{name} article macro does not replay")
    return vector


def _layers(
    values: Sequence[Mapping[str, Any]], arm: str, documents: int | None
) -> tuple[list[list[float]], list[list[float]], int]:
    if not isinstance(values, Sequence) or len(values) != LAYERS:
        raise AlignmentStatisticsError(f"{arm} must contain exactly 32 layers")
    by_k: list[list[float]] = []
    by_v: list[list[float]] = []
    count = documents
    for layer, result in enumerate(values):
        if not isinstance(result, Mapping) or "eval" not in result or not isinstance(result["eval"], Mapping):
            raise AlignmentStatisticsError(f"{arm} layer {layer} lacks eval evidence")
        evaluation = result["eval"]
        if set(evaluation) != {"k", "v"}:
            raise AlignmentStatisticsError(f"{arm} layer {layer} channel inventory changed")
        k = _channel(evaluation["k"], f"{arm}[{layer}].k", count)
        if count is None:
            count = len(k)
        v = _channel(evaluation["v"], f"{arm}[{layer}].v", count)
        by_k.append(list(k))
        by_v.append(list(v))
    assert count is not None
    return by_k, by_v, count


def summarize_split(
    baseline_layers: Sequence[Mapping[str, Any]],
    treatment_layers: Sequence[Mapping[str, Any]],
    torch: Any,
    *,
    split: str,
    expected_documents: int,
    seed: int = BOOTSTRAP_SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Replay one split using one shared article resample across all layers/channels."""

    if split not in {"selection", "outer"}:
        raise AlignmentStatisticsError("split must be selection or outer")
    if expected_documents not in {32, 64} or expected_documents != (32 if split == "selection" else 64):
        raise AlignmentStatisticsError("split document count changed")
    if type(seed) is not int or seed != BOOTSTRAP_SEED or type(samples) is not int or samples != BOOTSTRAP_SAMPLES:
        raise AlignmentStatisticsError("bootstrap contract changed")
    baseline_k, baseline_v, documents = _layers(baseline_layers, "baseline", expected_documents)
    treatment_k, treatment_v, treatment_documents = _layers(
        treatment_layers, "treatment", expected_documents
    )
    if documents != treatment_documents or documents != expected_documents:
        raise AlignmentStatisticsError("article inventory changed")

    delta_k = [
        [treatment_k[layer][article] - baseline_k[layer][article] for layer in range(LAYERS)]
        for article in range(documents)
    ]
    delta_v = [
        [treatment_v[layer][article] - baseline_v[layer][article] for layer in range(LAYERS)]
        for article in range(documents)
    ]
    layer_k = [math.fsum(delta_k[article][layer] for article in range(documents)) / documents for layer in range(LAYERS)]
    layer_v = [math.fsum(delta_v[article][layer] for article in range(documents)) / documents for layer in range(LAYERS)]
    article_joint = [
        0.5
        * (
            math.fsum(delta_k[article]) / LAYERS
            + math.fsum(delta_v[article]) / LAYERS
        )
        for article in range(documents)
    ]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(0, documents, (samples, documents), generator=generator, device="cpu")
    joint_tensor = torch.tensor(article_joint, dtype=torch.float64, device="cpu")
    bootstrap = joint_tensor[indices].mean(dim=1)
    lower, upper = torch.quantile(
        bootstrap, torch.tensor([0.025, 0.975], dtype=torch.float64, device="cpu")
    )
    mean_k = math.fsum(layer_k) / LAYERS
    mean_v = math.fsum(layer_v) / LAYERS
    joint_layers = sum(k > 0 and v > 0 for k, v in zip(layer_k, layer_v, strict=True))
    lower_value, upper_value = float(lower.item()), float(upper.item())
    criteria = {
        "mean_k_at_least_0_02": mean_k >= MEAN_GATE,
        "mean_v_at_least_0_02": mean_v >= MEAN_GATE,
        "bootstrap_lower_strictly_positive": lower_value > 0,
        "joint_layers_at_least_20_of_32": joint_layers >= JOINT_LAYER_GATE,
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
            "article_layer_delta_k": delta_k,
            "article_layer_delta_v": delta_v,
            "article_joint_delta": article_joint,
            "layer_mean_delta_k": layer_k,
            "layer_mean_delta_v": layer_v,
        },
        "mean_k_gain": mean_k,
        "mean_v_gain": mean_v,
        "joint_strictly_improved_layers": joint_layers,
        "paired_article_bootstrap": {
            "unit": "article",
            "shared_indices_across_layers_and_channels": True,
            "seed": seed,
            "samples": samples,
            "confidence": 0.95,
            "mean": math.fsum(article_joint) / documents,
            "lower": lower_value,
            "upper": upper_value,
        },
        "criteria": criteria,
        "passed": all(criteria.values()),
    }


def classify_signal(selection: Mapping[str, Any], outer: Mapping[str, Any]) -> dict[str, Any]:
    """Classify only when the independently replayable split summaries pass."""

    if selection.get("split") != "selection" or outer.get("split") != "outer":
        raise AlignmentStatisticsError("classification split order changed")
    supported = selection.get("passed") is True and outer.get("passed") is True
    return {
        "selection": dict(selection),
        "outer": dict(outer),
        "classification": (
            "TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL"
            if supported
            else "TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL_NOT_SUPPORTED"
        ),
        **FLAGS,
    }


__all__ = [
    "AlignmentStatisticsError",
    "BOOTSTRAP_SAMPLES",
    "BOOTSTRAP_SEED",
    "classify_signal",
    "summarize_split",
]
