"""Frozen article-paired gates for native pre-key-normalization information."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

BOOTSTRAP_SEED = 2026100214
BOOTSTRAP_SAMPLES = 10_000
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
ARMS = ("A", "C", "T", "R")


def _channel(score: Mapping[str, Any], documents: int) -> list[float]:
    if set(score) != {
        "documents",
        "samples_per_document",
        "sse",
        "total",
        "pooled_r2",
        "document_r2",
        "article_macro_r2",
    }:
        raise ValueError("score keys changed")
    values = score["document_r2"]
    scalars = [score[key] for key in ("sse", "total", "pooled_r2", "article_macro_r2")]
    if (
        score["documents"] != documents
        or score["samples_per_document"] != 8
        or not isinstance(values, list)
        or len(values) != documents
        or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            for x in [*scalars, *values]
        )
        or score["total"] <= 0
        or score["sse"] < 0
        or not math.isclose(
            1 - score["sse"] / score["total"],
            score["pooled_r2"],
            abs_tol=1e-12,
            rel_tol=0,
        )
        or not math.isclose(
            math.fsum(values) / documents,
            score["article_macro_r2"],
            abs_tol=1e-12,
            rel_tol=0,
        )
    ):
        raise ValueError("raw article scores do not replay")
    return [float(x) for x in values]


def summarize(
    layers: Sequence[Mapping[str, Any]],
    torch: Any,
    *,
    split: str,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    if split not in {"selection", "outer"} or len(layers) != 32:
        raise ValueError("split/layer inventory changed")
    if bootstrap_seed != BOOTSTRAP_SEED or bootstrap_samples != BOOTSTRAP_SAMPLES:
        raise ValueError("bootstrap contract changed")
    documents = 32 if split == "selection" else 64
    raw = {
        arm: {
            channel: [
                _channel(layer[arm]["eval"][channel], documents) for layer in layers
            ]
            for channel in ("k", "v")
        }
        for arm in ARMS
    }
    generator = torch.Generator(device="cpu").manual_seed(BOOTSTRAP_SEED)
    indices = torch.randint(
        0, documents, (BOOTSTRAP_SAMPLES, documents), generator=generator, device="cpu"
    )
    indices_sha = hashlib.sha256(indices.contiguous().numpy().tobytes()).hexdigest()
    comparisons: dict[str, Any] = {}
    criteria: dict[str, bool] = {}
    for lhs, rhs in (("T", "A"), ("T", "C"), ("T", "R"), ("C", "A")):
        name = f"{lhs}_minus_{rhs}"
        by_channel = {}
        for channel in ("k", "v"):
            delta = [
                [
                    raw[lhs][channel][layer][d] - raw[rhs][channel][layer][d]
                    for d in range(documents)
                ]
                for layer in range(32)
            ]
            layer_means = [math.fsum(row) / documents for row in delta]
            article_means = [
                math.fsum(delta[layer][d] for layer in range(32)) / 32
                for d in range(documents)
            ]
            values = torch.tensor(article_means, dtype=torch.float64, device="cpu")
            samples = values[indices].mean(dim=1)
            lower, upper = torch.quantile(
                samples, torch.tensor([0.025, 0.975], dtype=torch.float64)
            )
            by_channel[channel] = {
                "mean": math.fsum(article_means) / documents,
                "positive_layers": sum(x > 0 for x in layer_means),
                "article_deltas": article_means,
                "layer_deltas": layer_means,
                "lower": float(lower),
                "upper": float(upper),
            }
        comparisons[name] = by_channel
        k, v = by_channel["k"], by_channel["v"]
        if rhs in {"A", "C"} and lhs == "T":
            criteria.update(
                {
                    name + "_k_mean_ge_0_02": k["mean"] >= 0.02,
                    name + "_k_lower_positive": k["lower"] > 0,
                    name + "_k_positive_layers_ge_20": k["positive_layers"] >= 20,
                    name + "_v_mean_ge_negative_0_01": v["mean"] >= -0.01,
                    name + "_v_lower_ge_negative_0_01": v["lower"] >= -0.01,
                }
            )
        if rhs == "R":
            criteria.update(
                {
                    name + "_k_mean_ge_0_01": k["mean"] >= 0.01,
                    name + "_k_lower_positive": k["lower"] > 0,
                }
            )
    return {
        "split": split,
        "documents": documents,
        "layers": 32,
        "raw_article_r2": raw,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "samples": BOOTSTRAP_SAMPLES,
            "unit": "article",
            "shared_indices": True,
            "indices_sha256": indices_sha,
            "confidence": 0.95,
        },
        "comparisons": comparisons,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }


def classify_signal(
    selection: Mapping[str, Any], outer: Mapping[str, Any]
) -> dict[str, Any]:
    if selection.get("split") != "selection" or outer.get("split") != "outer":
        raise ValueError("classification split order changed")
    passed = selection.get("passed") is True and outer.get("passed") is True
    return {
        "selection": dict(selection),
        "outer": dict(outer),
        "classification": "NATIVE_PRE_KEYNORM_INFORMATION_LINEAR_SIGNAL"
        if passed
        else "NOT_SUPPORTED",
        **FLAGS,
    }
