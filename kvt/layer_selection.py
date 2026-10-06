"""Layer scoring and deterministic top-k selection for KV-transfer candidates."""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, TypeAlias, cast

from .ridge import RidgeMap, fit_centered_ridge

Tensor: TypeAlias = Any


@dataclass(frozen=True, slots=True)
class LayerScore:
    """R-squared fit quality for same-head K and V transfer in one layer."""

    layer: int
    key_r2: float
    value_r2: float
    mean_r2: float
    key_map: RidgeMap | None = None
    value_map: RidgeMap | None = None


@dataclass(frozen=True, slots=True)
class LayerPairScore:
    """Head-averaged OLS score for one source and target layer pair."""

    source_layer: int
    target_layer: int
    key_r2: float
    value_r2: float
    mean_r2: float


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
        raise RuntimeError("PyTorch is required for real KV-transfer layer selection") from exc
    return cast(Any, module)


def _validate_cache_pair(source: Tensor, target: Tensor, *, name: str) -> None:
    torch = _require_torch()
    if source.shape != target.shape:
        raise ValueError(f"{name} source and target tensors must have the same shape")
    if source.ndim != 5:
        raise ValueError(f"{name} tensors must be shaped [layers, batch, heads, seq, dim]")
    if min(source.shape) < 1:
        raise ValueError(f"{name} tensor dimensions must be positive")
    if not torch.is_floating_point(source) or not torch.is_floating_point(target):
        raise TypeError(f"{name} tensors must be floating-point")
    if not torch.isfinite(source).all() or not torch.isfinite(target).all():
        raise ValueError(f"{name} tensors must contain only finite values")


def _r_squared(target: Tensor, prediction: Tensor) -> Tensor:
    torch = _require_torch()
    residual = target - prediction
    sse = (residual * residual).sum(dim=-2)
    centered = target - target.mean(dim=-2, keepdim=True)
    sst = (centered * centered).sum(dim=-2)
    score = torch.where(sst > 0, 1.0 - (sse / sst), torch.where(sse == 0, 1.0, 0.0))
    if not torch.isfinite(score).all():
        raise ValueError("computed non-finite R-squared score")
    return score.mean()


def _flatten_same_head(cache: Tensor) -> Tensor:
    """Convert [layers, batch, heads, seq, dim] to [layers, heads, samples, dim]."""
    return cache.permute(0, 2, 1, 3, 4).reshape(
        cache.shape[0],
        cache.shape[2],
        cache.shape[1] * cache.shape[3],
        cache.shape[4],
    )


def score_layers_same_head(
    source_keys: Tensor,
    source_values: Tensor,
    target_keys: Tensor,
    target_values: Tensor,
    *,
    regularization: float = 0.0,
    return_maps: bool = False,
) -> tuple[LayerScore, ...]:
    """Score each layer by same-head source-to-target K and V ridge R-squared.

    All cache tensors must be shaped ``[layers, batch, heads, seq, dim]``. For
    each layer and head, samples are ``batch * seq`` and only the matching source
    head is used to predict the matching target head.
    """
    _validate_cache_pair(source_keys, target_keys, name="key")
    _validate_cache_pair(source_values, target_values, name="value")
    if source_keys.shape != source_values.shape:
        raise ValueError("key and value cache tensors must share the same shape")

    source_k = _flatten_same_head(source_keys)
    target_k = _flatten_same_head(target_keys)
    source_v = _flatten_same_head(source_values)
    target_v = _flatten_same_head(target_values)

    key_map = fit_centered_ridge(source_k, target_k, regularization=regularization)
    value_map = fit_centered_ridge(source_v, target_v, regularization=regularization)
    key_prediction = key_map.predict(source_k)
    value_prediction = value_map.predict(source_v)

    layer_count = source_keys.shape[0]
    scores: list[LayerScore] = []
    for layer in range(layer_count):
        key_r2 = float(_r_squared(target_k[layer], key_prediction[layer]).item())
        value_r2 = float(_r_squared(target_v[layer], value_prediction[layer]).item())
        key_layer_map = None
        value_layer_map = None
        if return_maps:
            key_layer_map = RidgeMap(
                x_mean=key_map.x_mean[layer].detach().clone(),
                y_mean=key_map.y_mean[layer].detach().clone(),
                coef=key_map.coef[layer].detach().clone(),
                regularization=key_map.regularization,
            )
            value_layer_map = RidgeMap(
                x_mean=value_map.x_mean[layer].detach().clone(),
                y_mean=value_map.y_mean[layer].detach().clone(),
                coef=value_map.coef[layer].detach().clone(),
                regularization=value_map.regularization,
            )
        scores.append(
            LayerScore(
                layer=layer,
                key_r2=key_r2,
                value_r2=value_r2,
                mean_r2=(key_r2 + value_r2) / 2.0,
                key_map=key_layer_map,
                value_map=value_layer_map,
            ),
        )
    return tuple(scores)


def select_top_k_layers(
    scores: tuple[LayerScore, ...] | list[LayerScore],
    k: int,
) -> tuple[int, ...]:
    """Select top-k layer indices by descending mean R², breaking ties by lower layer."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if k > len(scores):
        raise ValueError("k cannot exceed the number of scores")
    for score in scores:
        if not math.isfinite(score.mean_r2):
            raise ValueError("LayerScore.mean_r2 must be finite")
    ordered = sorted(scores, key=lambda score: (-score.mean_r2, score.layer))
    return tuple(score.layer for score in ordered[:k])


def score_source_target_layer_matrix(
    source_keys: Tensor,
    source_values: Tensor,
    target_keys: Tensor,
    target_values: Tensor,
    *,
    regularization: float = 1e-6,
) -> tuple[LayerPairScore, ...]:
    """Score every source layer against every target layer with same-head probes.

    Inputs use ``[layers, batch, heads, sequence, head_dim]``. Source and target
    may have different layer counts and head dimensions, but batch, KV-head, and
    token axes must match. Each pair fits independent same-head K and V linear
    probes and averages R² over output dimensions and KV heads.
    """

    torch = _require_torch()
    for name, tensor in (
        ("source_keys", source_keys),
        ("source_values", source_values),
        ("target_keys", target_keys),
        ("target_values", target_values),
    ):
        if tensor.ndim != 5:
            raise ValueError(f"{name} must be shaped [layers, batch, heads, seq, dim]")
        if not torch.is_floating_point(tensor) or not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must contain finite floating-point values")
    if source_keys.shape != source_values.shape:
        raise ValueError("source key and value shapes must match")
    if target_keys.shape != target_values.shape:
        raise ValueError("target key and value shapes must match")
    if source_keys.shape[1:4] != target_keys.shape[1:4]:
        raise ValueError("source and target batch, KV-head, and sequence axes must match")

    source_k = _flatten_same_head(source_keys)
    source_v = _flatten_same_head(source_values)
    target_k = _flatten_same_head(target_keys)
    target_v = _flatten_same_head(target_values)
    scores: list[LayerPairScore] = []
    for target_layer in range(target_keys.shape[0]):
        for source_layer in range(source_keys.shape[0]):
            key_map = fit_centered_ridge(
                source_k[source_layer],
                target_k[target_layer],
                regularization=regularization,
            )
            value_map = fit_centered_ridge(
                source_v[source_layer],
                target_v[target_layer],
                regularization=regularization,
            )
            key_r2 = float(
                _r_squared(target_k[target_layer], key_map.predict(source_k[source_layer])).item()
            )
            value_r2 = float(
                _r_squared(target_v[target_layer], value_map.predict(source_v[source_layer])).item()
            )
            scores.append(
                LayerPairScore(
                    source_layer=source_layer,
                    target_layer=target_layer,
                    key_r2=key_r2,
                    value_r2=value_r2,
                    mean_r2=(key_r2 + value_r2) / 2.0,
                )
            )
    return tuple(scores)


def relative_depth_scores(source_layers: int, target_layers: int) -> tuple[LayerPairScore, ...]:
    """Synthetic layer-pair scores encoding the paper's RELATIVE-DEPTH assignment (KV-Lingo §3.1 /
    App. H), reusing the generic :func:`select_top_k_source_layers` machinery.

    Each target layer ``t`` is matched to the source depth ``c(t) = t * (S-1)/(T-1)`` (linear depth
    alignment; ``c(t)=0`` when ``T==1``), where ``S``/``T`` are the source/target layer counts. We
    set ``mean_r2 = -|s - c(t)|`` so that ranking source layers by descending score (as
    ``select_top_k_source_layers`` does, ties -> lower index) yields, for a given ``k=nu``, the
    ``nu`` source layers nearest ``c(t)`` -- i.e. a contiguous band of ``nu`` layers centered on the
    depth-matched source layer. For shape-preserving pairs (S==T) ``c(t)=t`` so ``nu=1`` is identity.

    No activations or R² probes are involved: the assignment is purely a function of layer indices
    (the only hyperparameter is the band width ``nu``, supplied later as ``k``)."""

    if source_layers < 1 or target_layers < 1:
        raise ValueError("source_layers and target_layers must be positive")
    scores: list[LayerPairScore] = []
    for target_layer in range(target_layers):
        center = 0.0 if target_layers == 1 else target_layer * (source_layers - 1) / (target_layers - 1)
        for source_layer in range(source_layers):
            distance = -abs(source_layer - center)
            scores.append(LayerPairScore(
                source_layer=source_layer, target_layer=target_layer,
                key_r2=distance, value_r2=distance, mean_r2=distance,
            ))
    return tuple(scores)


def select_top_k_source_layers(
    scores: Sequence[LayerPairScore], *, target_layer: int, k: int
) -> tuple[int, ...]:
    """Select deterministic top-k source layers for one target layer."""

    if k <= 0:
        raise ValueError("k must be positive")
    candidates = [score for score in scores if score.target_layer == target_layer]
    if len(candidates) < k:
        raise ValueError(f"target layer {target_layer} has fewer than {k} source scores")
    for score in candidates:
        if not math.isfinite(score.mean_r2):
            raise ValueError("LayerPairScore.mean_r2 must be finite")
    ordered = sorted(candidates, key=lambda score: (-score.mean_r2, score.source_layer))
    return tuple(score.source_layer for score in ordered[:k])


score_layers = score_layers_same_head
top_k_layers = select_top_k_layers
