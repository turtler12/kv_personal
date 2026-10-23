# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportUnnecessaryIsInstance=false
"""Runtime cache mapping artifacts for the real Qwen3 KV-transfer POC."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from .layer_selection import LayerPairScore, select_top_k_source_layers
from .ridge import fit_centered_ridge

CacheKind = Literal["key", "value"]
NegativeControl = Literal["none", "layer", "head", "position"]


@dataclass(frozen=True, slots=True)
class CacheLayer:
    """Keys and values for one layer, shaped batch x heads x seq x dim."""

    keys: Any
    values: Any


@dataclass(frozen=True, slots=True)
class LinearHeadMap:
    """Centered ridge map for one target KV head and one K/V kind."""

    weights: Any
    x_mean: Any
    y_mean: Any
    source_layers: tuple[int, ...]
    target_layer: int
    target_head: int
    kind: CacheKind
    ridge_lambda: float = 0.01

    def apply(self, features: Any) -> Any:
        """Apply ``(features - x_mean) @ weights + y_mean`` on the last axis."""

        if _is_torch_tensor(features):
            import torch  # type: ignore

            weights = torch.as_tensor(
                self.weights, dtype=features.dtype, device=features.device
            )
            x_mean = torch.as_tensor(
                self.x_mean, dtype=features.dtype, device=features.device
            )
            y_mean = torch.as_tensor(
                self.y_mean, dtype=features.dtype, device=features.device
            )
            return (features - x_mean) @ weights + y_mean
        return (np.asarray(features) - np.asarray(self.x_mean)) @ np.asarray(
            self.weights
        ) + np.asarray(self.y_mean)


@dataclass(frozen=True, slots=True)
class MlpResidual:
    """Non-linear per-token residual of one target layer + kind (KVLingo ``adapter="mlp"``, kvt/distill.py):
    ``gelu(x_c @ up + bias) @ down`` (exact erf GELU), ``x_c`` = the source features minus the head maps' shared
    ``x_mean`` (zeros for the uncentered KVLingo base). ``up`` [in, hidden], ``bias`` [hidden], ``down`` [hidden,
    n_kv * head_dim] with head-major columns (head h = columns [h * head_dim, (h + 1) * head_dim)). It cannot be folded
    into the linear weights, so the artifact carries it and every apply path adds it."""

    up: Any
    bias: Any
    down: Any

    @property
    def hidden(self) -> int:
        return int(self.up.shape[-1])

    def apply(self, centered: Any) -> Any:
        """``[..., in]`` centered features -> ``[..., n_kv * head_dim]`` residual (torch, in the features' dtype)."""
        if not _is_torch_tensor(centered):
            raise TypeError("MlpResidual.apply needs torch tensors")
        import torch

        up = torch.as_tensor(self.up, dtype=centered.dtype, device=centered.device)
        bias = torch.as_tensor(self.bias, dtype=centered.dtype, device=centered.device)
        down = torch.as_tensor(self.down, dtype=centered.dtype, device=centered.device)
        return torch.nn.functional.gelu(centered @ up + bias) @ down


@dataclass(frozen=True, slots=True)
class EmbeddingResidual:
    """Low-rank linear residual conditioned jointly on cache features and source token embeddings.

    ``((cache_centered @ cache_up) + (source_embeddings @ embed_up)) @ down``.
    Kept separate from the folded affine map because the embedding input is only available at runtime.
    """

    cache_up: Any
    embed_up: Any
    down: Any

    @property
    def rank(self) -> int:
        return int(self.down.shape[0])

    def apply(self, centered: Any, source_embeddings: Any) -> Any:
        if not _is_torch_tensor(centered) or not _is_torch_tensor(source_embeddings):
            raise TypeError("EmbeddingResidual.apply needs torch tensors")
        import torch

        cache_up = torch.as_tensor(self.cache_up, dtype=centered.dtype, device=centered.device)
        embed_up = torch.as_tensor(self.embed_up, dtype=centered.dtype, device=centered.device)
        down = torch.as_tensor(self.down, dtype=centered.dtype, device=centered.device)
        embeddings = source_embeddings.to(device=centered.device, dtype=centered.dtype)
        if embeddings.shape[:-1] != centered.shape[:-1]:
            raise ValueError("source embeddings must match cache batch and sequence axes")
        return ((centered @ cache_up) + (embeddings @ embed_up)) @ down


@dataclass(frozen=True, slots=True)
class TargetLayerMap:
    """All K and V head maps for one target layer (+ optional non-linear residuals, None = the linear map)."""

    target_layer: int
    source_layers: tuple[int, ...]
    key_maps: tuple[LinearHeadMap, ...]
    value_maps: tuple[LinearHeadMap, ...]
    key_mlp: MlpResidual | None = None
    value_mlp: MlpResidual | None = None
    key_embedding: EmbeddingResidual | None = None
    value_embedding: EmbeddingResidual | None = None

    def __post_init__(self) -> None:
        if not self.source_layers:
            raise ValueError("source_layers must not be empty")
        if len(self.key_maps) != len(self.value_maps):
            raise ValueError("key_maps and value_maps must have the same head count")
        if any(layer < 0 for layer in self.source_layers):
            raise ValueError("source layer indices must be non-negative")

    @property
    def kv_heads(self) -> int:
        return len(self.key_maps)


@dataclass(frozen=True, slots=True)
class TransferMapArtifact:
    """Paper-faithful source-to-target cache mapper artifact."""

    source_model_id: str
    source_revision: str
    target_model_id: str
    target_revision: str
    layer_maps: tuple[TargetLayerMap, ...]
    source_kv_heads: int
    head_dim: int
    metadata: dict[str, str] = field(default_factory=dict)
    format_version: str = "real-kv-transfer-map-v1"

    def __post_init__(self) -> None:
        if self.source_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("source_kv_heads and head_dim must be positive")
        targets = [layer.target_layer for layer in self.layer_maps]
        if len(targets) != len(set(targets)):
            raise ValueError("target_layer entries must be unique")

    def layer_by_target(self, target_layer: int) -> TargetLayerMap:
        for layer_map in self.layer_maps:
            if layer_map.target_layer == target_layer:
                return layer_map
        raise KeyError(f"no map for target layer {target_layer}")

    def digest(self) -> str:
        """Deterministic SHA-256 over metadata and mapper tensors."""

        h = hashlib.sha256()
        h.update(
            json.dumps(
                _artifact_json(self), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        for layer_map in self.layer_maps:
            for head_map in (*layer_map.key_maps, *layer_map.value_maps):
                _update_tensor_hash(h, head_map.weights)
                _update_tensor_hash(h, head_map.x_mean)
                _update_tensor_hash(h, head_map.y_mean)
        for layer_map in self.layer_maps:  # non-linear residuals (none for a linear map: its digest is unchanged)
            for mlp in (layer_map.key_mlp, layer_map.value_mlp):
                if mlp is not None:
                    for tensor in (mlp.up, mlp.bias, mlp.down):
                        _update_tensor_hash(h, tensor)
            for residual in (layer_map.key_embedding, layer_map.value_embedding):
                if residual is not None:
                    for tensor in (residual.cache_up, residual.embed_up, residual.down):
                        _update_tensor_hash(h, tensor)
        return h.hexdigest()

    @property
    def has_mlp(self) -> bool:
        return any(lm.key_mlp is not None or lm.value_mlp is not None for lm in self.layer_maps)

    @property
    def has_embedding_residual(self) -> bool:
        return any(lm.key_embedding is not None or lm.value_embedding is not None for lm in self.layer_maps)


@dataclass(frozen=True, slots=True)
class PackedTargetLayerMap:
    """Device-resident K/V maps for one target layer.

    The affine weights and fused biases are precomputed for callers that can
    certify the algebraic rewrite in their execution dtype.  The contiguous
    head weights and means preserve the original centered BF16 operation, which
    avoids catastrophic cancellation for production mapper artifacts.
    """

    target_layer: int
    source_layers: tuple[int, ...]
    key_weights: Any
    key_bias: Any
    key_head_weights: Any
    key_x_means: Any
    key_y_means: Any
    value_weights: Any
    value_bias: Any
    value_head_weights: Any
    value_x_means: Any
    value_y_means: Any
    target_kv_heads: int
    head_dim: int
    key_x_shared: bool = False
    value_x_shared: bool = False

    @property
    def resident_bytes(self) -> int:
        tensors = (
            self.key_weights,
            self.key_bias,
            self.key_head_weights,
            self.key_x_means,
            self.key_y_means,
            self.value_weights,
            self.value_bias,
            self.value_head_weights,
            self.value_x_means,
            self.value_y_means,
        )
        return sum(int(tensor.numel() * tensor.element_size()) for tensor in tensors)


@dataclass(frozen=True, slots=True)
class PackedLinearMapperRuntime:
    """Prepacked linear mapper whose parameters stay on the execution device."""

    layer_maps: tuple[PackedTargetLayerMap, ...]
    source_kv_heads: int
    head_dim: int

    @property
    def resident_bytes(self) -> int:
        return sum(layer_map.resident_bytes for layer_map in self.layer_maps)

    @property
    def device(self) -> Any:
        if not self.layer_maps:
            raise ValueError("packed mapper must contain at least one target layer")
        return self.layer_maps[0].key_weights.device

    @property
    def dtype(self) -> Any:
        if not self.layer_maps:
            raise ValueError("packed mapper must contain at least one target layer")
        return self.layer_maps[0].key_weights.dtype

    def map(
        self,
        source_cache: Any,
        *,
        positions: Any | None = None,
        source_rope: Any | None = None,
        target_rope: Any | None = None,
        negative_control: NegativeControl = "none",
        layer_devices: Any | None = None,
    ) -> tuple[CacheLayer, ...]:
        return map_source_cache_to_target_cache_packed(
            source_cache,
            self,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
            negative_control=negative_control,
            layer_devices=layer_devices,
        )


def map_source_cache_to_target_cache(
    source_cache: Any,
    artifact: TransferMapArtifact,
    *,
    positions: Any | None = None,
    source_rope: Any | None = None,
    target_rope: Any | None = None,
    negative_control: NegativeControl = "none",
    layer_devices: Any | None = None,
    source_embeddings: Any | None = None,
) -> tuple[CacheLayer, ...]:
    """Map a source cache into a target cache using the artifact's layer maps.

    Source keys are assumed to be post-RoPE unless ``source_rope`` is ``None``. If a
    source RoPE adapter is supplied, keys are stripped before feature construction.
    Target RoPE is applied to mapped keys when ``target_rope`` is supplied.
    """

    layers = normalise_cache_layers(source_cache)
    if not layers:
        raise ValueError("source_cache must contain at least one layer")
    positions = (
        positions if positions is not None else _default_positions(layers[0].keys)
    )
    if artifact.has_embedding_residual and source_embeddings is None:
        raise ValueError("embedding-conditioned mapper requires source_embeddings for the mapped prefix")

    mapped_layers: list[CacheLayer] = []
    for layer_map in sorted(artifact.layer_maps, key=lambda item: item.target_layer):
        features = _concat_source_features(
            layers,
            layer_map.source_layers,
            source_kv_heads=artifact.source_kv_heads,
            head_dim=artifact.head_dim,
            positions=positions,
            source_rope=source_rope,
            kind="key",
        )
        value_features = _concat_source_features(
            layers,
            layer_map.source_layers,
            source_kv_heads=artifact.source_kv_heads,
            head_dim=artifact.head_dim,
            positions=positions,
            source_rope=None,
            kind="value",
        )
        keys = _apply_head_maps(features, layer_map.key_maps)
        values = _apply_head_maps(value_features, layer_map.value_maps)
        if layer_map.key_mlp is not None:
            keys = keys + _apply_mlp_residual(features, layer_map.key_maps, layer_map.key_mlp)
        if layer_map.value_mlp is not None:
            values = values + _apply_mlp_residual(value_features, layer_map.value_maps, layer_map.value_mlp)
        if layer_map.key_embedding is not None:
            keys = keys + _apply_embedding_residual(features, layer_map.key_maps, layer_map.key_embedding,
                                                     source_embeddings)
        if layer_map.value_embedding is not None:
            values = values + _apply_embedding_residual(value_features, layer_map.value_maps,
                                                         layer_map.value_embedding, source_embeddings)
        if target_rope is not None:
            keys = _call_rope(
                target_rope, "apply", keys, positions, layer_map.target_layer
            )
        if layer_devices is not None:
            device = layer_devices[layer_map.target_layer]
            keys, values = keys.to(device), values.to(device)
        mapped_layers.append(CacheLayer(keys=keys, values=values))

    result = tuple(mapped_layers)
    if negative_control != "none":
        return apply_negative_control(result, negative_control)
    return result


def pack_linear_mapper(
    artifact: TransferMapArtifact,
    *,
    device: Any,
    dtype: Any | None = None,
) -> PackedLinearMapperRuntime:
    """Move and prepack a linear mapper once for allocation-free parameter reuse.

    Packing materializes both fused affine parameters and the original centered
    parameters on the execution device. Mapping uses the centered form because
    the algebraically equivalent fused form can suffer catastrophic cancellation
    in BF16. This still eliminates request-time parameter transfers and stacking.
    Source-feature gathering and mapped-cache outputs remain request allocations.
    """
    if artifact.has_mlp or artifact.has_embedding_residual:
        raise ValueError("packed linear mapper does not support residual artifacts")

    import torch

    if not artifact.layer_maps:
        raise ValueError("artifact must contain at least one target layer")
    if artifact.has_mlp:
        raise ValueError("pack_linear_mapper: the artifact has non-linear (mlp) residuals; use "
                         "map_source_cache_to_target_cache")
    target_device = torch.device(device)
    packed_layers: list[PackedTargetLayerMap] = []
    with torch.inference_mode():
        for layer_map in sorted(
            artifact.layer_maps, key=lambda item: item.target_layer
        ):
            key_weights, key_bias, key_head_weights, key_x_means, key_y_means = (
                _pack_head_maps(layer_map.key_maps, device=target_device, dtype=dtype)
            )
            (
                value_weights,
                value_bias,
                value_head_weights,
                value_x_means,
                value_y_means,
            ) = _pack_head_maps(layer_map.value_maps, device=target_device, dtype=dtype)
            packed_layers.append(
                PackedTargetLayerMap(
                    target_layer=layer_map.target_layer,
                    source_layers=layer_map.source_layers,
                    key_weights=key_weights,
                    key_bias=key_bias,
                    key_head_weights=key_head_weights,
                    key_x_means=key_x_means,
                    key_y_means=key_y_means,
                    value_weights=value_weights,
                    value_bias=value_bias,
                    value_head_weights=value_head_weights,
                    value_x_means=value_x_means,
                    value_y_means=value_y_means,
                    target_kv_heads=layer_map.kv_heads,
                    head_dim=artifact.head_dim,
                    key_x_shared=_rows_identical(key_x_means),
                    value_x_shared=_rows_identical(value_x_means),
                )
            )
    return PackedLinearMapperRuntime(
        layer_maps=tuple(packed_layers),
        source_kv_heads=artifact.source_kv_heads,
        head_dim=artifact.head_dim,
    )


def map_source_cache_to_target_cache_packed(
    source_cache: Any,
    runtime: PackedLinearMapperRuntime,
    *,
    positions: Any | None = None,
    source_rope: Any | None = None,
    target_rope: Any | None = None,
    negative_control: NegativeControl = "none",
    layer_devices: Any | None = None,
) -> tuple[CacheLayer, ...]:
    """Map a torch cache with device-resident, prepacked affine transforms."""

    layers = normalise_cache_layers(source_cache)
    if not layers:
        raise ValueError("source_cache must contain at least one layer")
    if not _is_torch_tensor(layers[0].keys):
        raise TypeError("packed mapper requires torch cache tensors")
    positions = (
        positions if positions is not None else _default_positions(layers[0].keys)
    )

    # Flatten each needed source layer ONCE per kind (the permute+reshape is the
    # memory-bound part of feature construction; repeating it for every target layer
    # that selects the same source layer re-reads the whole cache from HBM).
    needed = sorted({s for lm in runtime.layer_maps for s in lm.source_layers})
    flat: dict[tuple[str, int], Any] = {}
    for source_layer in needed:
        if source_layer >= len(layers):
            raise ValueError(f"source layer {source_layer} is not present in cache")
        for kind in ("key", "value"):
            tensor = layers[source_layer].keys if kind == "key" else layers[source_layer].values
            if kind == "key" and source_rope is not None:
                tensor = _call_rope(source_rope, "strip", tensor, positions, source_layer)
            _validate_cache_tensor(
                tensor, source_kv_heads=runtime.source_kv_heads, head_dim=runtime.head_dim
            )
            flat[(kind, source_layer)] = _flatten_heads(tensor).contiguous()

    mapped_layers: list[CacheLayer] = []
    for layer_map in runtime.layer_maps:
        features = _concat(
            [flat[("key", s)] for s in layer_map.source_layers], axis=-1
        )
        value_features = _concat(
            [flat[("value", s)] for s in layer_map.source_layers], axis=-1
        )
        keys = _apply_packed_map(
            features,
            layer_map.key_head_weights,
            layer_map.key_x_means,
            layer_map.key_y_means,
            target_kv_heads=layer_map.target_kv_heads,
            head_dim=layer_map.head_dim,
            x_shared=layer_map.key_x_shared,
        )
        values = _apply_packed_map(
            value_features,
            layer_map.value_head_weights,
            layer_map.value_x_means,
            layer_map.value_y_means,
            target_kv_heads=layer_map.target_kv_heads,
            head_dim=layer_map.head_dim,
            x_shared=layer_map.value_x_shared,
        )
        if target_rope is not None:
            keys = _call_rope(
                target_rope, "apply", keys, positions, layer_map.target_layer
            )
        if layer_devices is not None:
            device = layer_devices[layer_map.target_layer]
            keys, values = keys.to(device), values.to(device)
        mapped_layers.append(CacheLayer(keys=keys, values=values))

    result = tuple(mapped_layers)
    if negative_control != "none":
        return apply_negative_control(result, negative_control)
    return result


def normalise_cache_layers(cache: Any) -> tuple[CacheLayer, ...]:
    """Accept HF DynamicCache, legacy tuple caches, or CacheLayer objects."""

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return tuple(
            CacheLayer(keys=key, values=value)
            for key, value in zip(cache.key_cache, cache.value_cache, strict=True)
        )
    if hasattr(cache, "to_legacy_cache"):
        return normalise_cache_layers(cache.to_legacy_cache())
    layers: list[CacheLayer] = []
    for layer in cache:
        if isinstance(layer, CacheLayer):
            layers.append(layer)
        elif isinstance(layer, tuple) and len(layer) >= 2:
            layers.append(CacheLayer(keys=layer[0], values=layer[1]))
        elif hasattr(layer, "keys") and hasattr(layer, "values"):
            layers.append(CacheLayer(keys=layer.keys, values=layer.values))
        else:
            raise TypeError(f"unsupported cache layer type: {type(layer)!r}")
    return tuple(layers)


def nearest_layer_copy(
    source_cache: Any, target_layer_count: int
) -> tuple[CacheLayer, ...]:
    """Copy a cache into a different decoder depth by normalized layer position.

    This is the deterministic no-fit baseline for unequal-depth siblings. It does
    not transform head features. When depths match it is exactly the ordinary
    direct cache copy. When they differ, each target layer receives the nearest
    source layer at the same normalized depth, with endpoints preserved.
    """

    layers = normalise_cache_layers(source_cache)
    if not layers:
        raise ValueError("source_cache must contain at least one layer")
    if target_layer_count <= 0:
        raise ValueError("target_layer_count must be positive")
    if len(layers) == target_layer_count:
        return layers
    if target_layer_count == 1:
        return (layers[0],)
    scale = (len(layers) - 1) / (target_layer_count - 1)
    return tuple(layers[round(index * scale)] for index in range(target_layer_count))


def apply_negative_control(
    cache: Sequence[CacheLayer], control: NegativeControl
) -> tuple[CacheLayer, ...]:
    """Apply a deterministic layer/head/position corruption for control tests."""

    if control == "none":
        return tuple(cache)
    if not cache:
        raise ValueError("cache must not be empty")
    mutated = [CacheLayer(keys=layer.keys, values=layer.values) for layer in cache]
    if control == "layer":
        if len(mutated) < 2:
            raise ValueError("layer negative control requires at least two layers")
        first = mutated[0]
        mutated[0] = mutated[-1]
        mutated[-1] = first
        return tuple(mutated)
    if control == "head":
        return tuple(
            CacheLayer(
                keys=_roll_axis(layer.keys, axis=1),
                values=_roll_axis(layer.values, axis=1),
            )
            for layer in mutated
        )
    if control == "position":
        # Moving key/value pairs together is only a permutation of the attention
        # summation axis and is therefore mathematically invisible. Shift keys
        # while retaining value positions to model a real cache-position mismatch.
        return tuple(
            CacheLayer(keys=_roll_axis(layer.keys, axis=2), values=layer.values)
            for layer in mutated
        )
    raise ValueError(f"unknown negative control: {control}")


def save_mapper_artifact(artifact: TransferMapArtifact, path: str | Path) -> None:
    """Save mapper tensors to safetensors with JSON metadata."""

    from safetensors.torch import save_file  # type: ignore

    tensors: dict[str, Any] = {}
    for layer_map in artifact.layer_maps:
        for prefix, maps in (
            ("key", layer_map.key_maps),
            ("value", layer_map.value_maps),
        ):
            for head_map in maps:
                base = f"layer.{layer_map.target_layer}.{prefix}.{head_map.target_head}"
                tensors[f"{base}.weights"] = _to_torch_tensor(head_map.weights)
                tensors[f"{base}.x_mean"] = _to_torch_tensor(head_map.x_mean)
                tensors[f"{base}.y_mean"] = _to_torch_tensor(head_map.y_mean)
        for prefix, mlp in (("key", layer_map.key_mlp), ("value", layer_map.value_mlp)):
            if mlp is not None:
                base = f"layer.{layer_map.target_layer}.{prefix}.mlp"
                tensors[f"{base}.up"] = _to_torch_tensor(mlp.up)
                tensors[f"{base}.bias"] = _to_torch_tensor(mlp.bias)
                tensors[f"{base}.down"] = _to_torch_tensor(mlp.down)
        for prefix, residual in (("key", layer_map.key_embedding), ("value", layer_map.value_embedding)):
            if residual is not None:
                base = f"layer.{layer_map.target_layer}.{prefix}.embedding"
                tensors[f"{base}.cache_up"] = _to_torch_tensor(residual.cache_up)
                tensors[f"{base}.embed_up"] = _to_torch_tensor(residual.embed_up)
                tensors[f"{base}.down"] = _to_torch_tensor(residual.down)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep exactly one safetensors metadata entry. ``_artifact_json`` already
    # contains ``artifact.metadata``; duplicating those fields as separate entries
    # lets the Rust HashMap serializer emit a different header order across writes.
    metadata = {"artifact_json": json.dumps(_artifact_json(artifact), sort_keys=True)}
    save_file(tensors, destination, metadata=metadata)


def fit_transfer_map(
    source_keys: Any,
    source_values: Any,
    target_keys: Any,
    target_values: Any,
    *,
    layer_scores: Sequence[LayerPairScore],
    k: int,
    ridge_lambda: float,
    solve_dtype: str = "float32",
    standardize: bool = False,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
) -> TransferMapArtifact:
    """Fit all per-target-layer, per-head K/V maps in the configured solve dtype.

    Cache tensors are shaped ``[layers, batch, heads, sequence, dim]`` and must
    already be in content space. For a target layer the selected source layers
    and all source KV heads are flattened into one design matrix. A single solve
    with all target heads as outputs shares ``X.T @ X`` while remaining exactly
    equivalent to independent per-head ridge fits.
    """

    for name, tensor in (
        ("source_keys", source_keys),
        ("source_values", source_values),
        ("target_keys", target_keys),
        ("target_values", target_values),
    ):
        if tensor.ndim != 5:
            raise ValueError(f"{name} must be [layers, batch, heads, sequence, dim]")
        if not _all_finite_chunked(tensor):
            raise ValueError(f"{name} contains non-finite values")
    if source_keys.shape != source_values.shape:
        raise ValueError("source key and value cache shapes differ")
    if target_keys.shape != target_values.shape:
        raise ValueError("target key and value cache shapes differ")
    if (source_keys.shape[1] != target_keys.shape[1]
            or source_keys.shape[3] != target_keys.shape[3]):
        # KV-head counts may differ (e.g. 2-KV-head Qwen2.5 source -> 8-KV-head target):
        # the design flattens ALL source heads, so only batch and token axes must align.
        raise ValueError("source and target batch and token axes must match")
    if k <= 0 or k > source_keys.shape[0]:
        raise ValueError("k must be between one and the source layer count")

    target_heads = int(target_keys.shape[2])
    target_dim = int(target_keys.shape[4])
    layer_maps: list[TargetLayerMap] = []
    for target_layer in range(target_keys.shape[0]):
        selected = select_top_k_source_layers(
            layer_scores, target_layer=target_layer, k=k
        )
        key_maps = _fit_kind(
            source_keys,
            target_keys[target_layer],
            selected,
            target_layer=target_layer,
            kind="key",
            ridge_lambda=ridge_lambda,
            solve_dtype=solve_dtype,
            standardize=standardize,
        )
        value_maps = _fit_kind(
            source_values,
            target_values[target_layer],
            selected,
            target_layer=target_layer,
            kind="value",
            ridge_lambda=ridge_lambda,
            solve_dtype=solve_dtype,
            standardize=standardize,
        )
        if len(key_maps) != target_heads or key_maps[0].weights.shape[-1] != target_dim:
            raise RuntimeError("fitted mapper geometry does not match target cache")
        layer_maps.append(
            TargetLayerMap(
                target_layer=target_layer,
                source_layers=selected,
                key_maps=key_maps,
                value_maps=value_maps,
            )
        )
    return TransferMapArtifact(
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        layer_maps=tuple(layer_maps),
        source_kv_heads=int(source_keys.shape[2]),
        head_dim=int(source_keys.shape[4]),
        metadata={
            "k": str(k),
            "ridge_lambda": str(ridge_lambda),
            "solve_dtype": solve_dtype,
            "standardize": str(standardize).lower(),
        },
    )


def layer_alignment_neighborhood(
    target_layer: int, n_source: int, n_target: int, *, radius: int = 4
) -> tuple[int, ...]:
    """HeteroFold layer alignment (paper Eq. 1-2): source layers for a target layer.

    1-indexed, ``pi(t) = 1 + round((t-1)(L_S-1)/(L_R-1))`` and the neighborhood is
    ``clip_[1,L_S]{pi-radius, pi, pi+radius}``. Returned 0-indexed and de-duplicated (the clip
    can collapse the set to fewer than three layers near the first/last layer).
    """

    if n_target <= 1:
        center = 0
    else:
        center = round(target_layer * (n_source - 1) / (n_target - 1))
    offsets = (-radius, 0, radius)
    return tuple(sorted({min(max(center + off, 0), n_source - 1) for off in offsets}))


def fit_heterofold_map(
    source_keys: Any,
    source_values: Any,
    target_keys: Any,
    target_values: Any,
    *,
    radius: int = 4,
    jitter: float = 1e-6,
    solve_dtype: str = "float32",
    stats_device: Any = None,
    chunk_rows: int = 32768,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
) -> TransferMapArtifact:
    """Fit the HeteroFold *Recolor* base map: per target layer+head, the closed-form
    moment-matching affine (:func:`kvt.moment_match.fit_recolor_map`) in place of the ridge,
    over the paper's fixed 3-layer alignment neighborhood (:func:`layer_alignment_neighborhood`).

    There is no k sweep -- the source layers are the fixed ``{pi-radius, pi, pi+radius}`` set for
    each target layer. The on-disk shape is identical to :func:`fit_transfer_map`; only the
    source-layer rule and the per-layer solve differ. The rank-16 attention-output calibration is
    applied afterwards (see :mod:`kvt.attn_calib`), folding into these same ``LinearHeadMap``
    weights. The ``metadata["fit"]`` tag keeps the record from colliding with a ridge mapper.

    ``stats_device=None`` (default) is the original full-tensor fit on the captures' device
    (bit-identical to before). With a ``stats_device`` (e.g. ``"cuda:0"``) the captures stay
    where they are (host RAM) and the Recolor sufficient statistics -- means, covariances and
    cross-covariance, which are ALL Recolor depends on -- are accumulated in float64 from
    ``chunk_rows``-row blocks moved to ``stats_device``
    (:func:`kvt.moment_match.fit_recolor_map_streamed`): no full float32 design is ever
    materialized, so memory is independent of the calibration size; equal to the default fit
    to floating-point tolerance.
    """

    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    for name, tensor in (
        ("source_keys", source_keys),
        ("source_values", source_values),
        ("target_keys", target_keys),
        ("target_values", target_values),
    ):
        if tensor.ndim != 5:
            raise ValueError(f"{name} must be [layers, batch, heads, sequence, dim]")
        if not _all_finite_chunked(tensor):
            raise ValueError(f"{name} contains non-finite values")
    if (source_keys.shape[1] != target_keys.shape[1]
            or source_keys.shape[3] != target_keys.shape[3]):
        # KV-head counts may differ (e.g. 2-KV-head Qwen2.5 source -> 8-KV-head target):
        # the design flattens ALL source heads, so only batch and token axes must align.
        raise ValueError("source and target batch and token axes must match")

    n_source = int(source_keys.shape[0])
    n_target = int(target_keys.shape[0])
    target_heads = int(target_keys.shape[2])
    target_dim = int(target_keys.shape[4])
    layer_maps: list[TargetLayerMap] = []
    for target_layer in range(n_target):
        selected = layer_alignment_neighborhood(target_layer, n_source, n_target, radius=radius)
        if stats_device is None:
            key_maps = _fit_kind_recolor(
                source_keys, target_keys[target_layer], selected,
                target_layer=target_layer, kind="key", jitter=jitter, solve_dtype=solve_dtype,
            )
            value_maps = _fit_kind_recolor(
                source_values, target_values[target_layer], selected,
                target_layer=target_layer, kind="value", jitter=jitter, solve_dtype=solve_dtype,
            )
        else:
            key_maps = _fit_kind_recolor_streamed(
                source_keys, target_keys[target_layer], selected, target_layer=target_layer,
                kind="key", jitter=jitter, solve_dtype=solve_dtype, device=stats_device,
                chunk_rows=chunk_rows,
            )
            value_maps = _fit_kind_recolor_streamed(
                source_values, target_values[target_layer], selected, target_layer=target_layer,
                kind="value", jitter=jitter, solve_dtype=solve_dtype, device=stats_device,
                chunk_rows=chunk_rows,
            )
        if len(key_maps) != target_heads or key_maps[0].weights.shape[-1] != target_dim:
            raise RuntimeError("fitted mapper geometry does not match target cache")
        layer_maps.append(
            TargetLayerMap(
                target_layer=target_layer,
                source_layers=selected,
                key_maps=key_maps,
                value_maps=value_maps,
            )
        )
    return TransferMapArtifact(
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        layer_maps=tuple(layer_maps),
        source_kv_heads=int(source_keys.shape[2]),
        head_dim=int(source_keys.shape[4]),
        metadata={
            "fit": "heterofold",
            "stage": "recolor",
            "jitter": str(jitter),
            "neighborhood_radius": str(radius),
            "solve_dtype": solve_dtype,
            # provenance only for the opt-in streamed path (default metadata/digest unchanged)
            **({"recolor_moments": "streamed-float64"} if stats_device is not None else {}),
        },
    )


def _head_maps_from_ridge(fitted: Any, *, target_heads: int, target_dim: int, selected_layers: tuple[int, ...],
                          target_layer: int, kind: CacheKind, ridge_lambda: float) -> tuple[LinearHeadMap, ...]:
    """Split one shared all-head solve into per-head ``LinearHeadMap``s (the slicing of :func:`_fit_kind`)."""
    result: list[LinearHeadMap] = []
    for head in range(target_heads):
        output_slice = slice(head * target_dim, (head + 1) * target_dim)
        result.append(
            LinearHeadMap(
                weights=fitted.coef[:, output_slice].detach().cpu().contiguous(),
                x_mean=fitted.x_mean.detach().cpu().contiguous(),
                y_mean=fitted.y_mean[output_slice].detach().cpu().contiguous(),
                source_layers=selected_layers,
                target_layer=target_layer,
                target_head=head,
                kind=kind,
                ridge_lambda=ridge_lambda,
            )
        )
    return tuple(result)


def _ridge_layer_maps_from_moments(
    key_moments: Any, value_moments: Any, *, layer_scores: Sequence[LayerPairScore], k: int, ridge_lambda: float,
    solve_dtype: str, standardize: bool, center: bool,
) -> list[TargetLayerMap]:
    from .ridge import ridge_from_moments

    if k <= 0 or k > key_moments.source_layers:
        raise ValueError("k must be between one and the source layer count")
    layer_maps: list[TargetLayerMap] = []
    for target_layer in range(key_moments.target_layers):
        selected = select_top_k_source_layers(layer_scores, target_layer=target_layer, k=k)
        maps = {}
        for kind, acc in (("key", key_moments), ("value", value_moments)):
            m = acc.blocks(selected, target_layer, center=center)
            fitted = ridge_from_moments(m.xx, m.xy, m.x_mean, m.y_mean, m.n, regularization=ridge_lambda,
                                        solve_dtype=solve_dtype, standardize=standardize, center=center)
            maps[kind] = _head_maps_from_ridge(fitted, target_heads=getattr(acc, "target_kv_heads", acc.kv_heads),
                                               target_dim=acc.target_dim,
                                               selected_layers=selected, target_layer=target_layer,
                                               kind=cast(CacheKind, kind), ridge_lambda=ridge_lambda)
            del m, fitted
        layer_maps.append(TargetLayerMap(target_layer=target_layer, source_layers=selected,
                                         key_maps=maps["key"], value_maps=maps["value"]))
    return layer_maps


def fit_transfer_map_from_moments(
    key_moments: Any,
    value_moments: Any,
    *,
    layer_scores: Sequence[LayerPairScore],
    k: int,
    ridge_lambda: float,
    solve_dtype: str = "float32",
    standardize: bool = False,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
) -> TransferMapArtifact:
    """:func:`fit_transfer_map` read off streamed sufficient statistics (``kvt.suffstats.MomentAccumulator`` per
    kind): per target layer the top-``k`` source layers (same ``select_top_k_source_layers`` order), their Gram /
    cross sub-blocks indexed in that order (= the design columns of the full-tensor fit), the same λ and solve dtype.
    Equal to :func:`fit_transfer_map` to float tolerance; metadata records the moment scheme."""
    from .suffstats import SCHEME

    layer_maps = _ridge_layer_maps_from_moments(
        key_moments, value_moments, layer_scores=layer_scores, k=k, ridge_lambda=ridge_lambda,
        solve_dtype=solve_dtype, standardize=standardize, center=True)
    return TransferMapArtifact(
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        layer_maps=tuple(layer_maps),
        source_kv_heads=int(key_moments.kv_heads),
        head_dim=int(key_moments.source_dim),
        metadata={
            "k": str(k),
            "ridge_lambda": str(ridge_lambda),
            "solve_dtype": solve_dtype,
            "standardize": str(standardize).lower(),
            "stage1_stats": SCHEME,
        },
    )


def fit_heterofold_map_from_moments(
    key_moments: Any,
    value_moments: Any,
    *,
    radius: int = 4,
    jitter: float = 1e-6,
    solve_dtype: str = "float32",
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
) -> TransferMapArtifact:
    """:func:`fit_heterofold_map` (Recolor over the fixed neighbourhood) read off streamed sufficient statistics:
    population covariances (/N) of the neighbourhood design, the target layer and their cross term, cast to
    ``solve_dtype`` and passed to the same :func:`kvt.moment_match.recolor_from_moments` -- exactly what the existing
    streamed GPU path (``stats_device=...``) computes per layer, from one accumulation instead of one pass over the
    captures per target layer. Same metadata as that path."""
    import torch

    from .moment_match import recolor_from_moments

    if not (isinstance(jitter, int | float) and jitter > 0):
        raise ValueError("jitter must be a positive float")
    solve_dtypes = {"float32": torch.float32, "float64": torch.float64}
    if solve_dtype not in solve_dtypes:
        raise ValueError("solve_dtype must be 'float32' or 'float64'")
    work = solve_dtypes[solve_dtype]
    n_source, n_target = int(key_moments.source_layers), int(key_moments.target_layers)
    layer_maps: list[TargetLayerMap] = []
    for target_layer in range(n_target):
        selected = layer_alignment_neighborhood(target_layer, n_source, n_target, radius=radius)
        maps = {}
        for kind, acc in (("key", key_moments), ("value", value_moments)):
            m = acc.blocks(selected, target_layer, center=True)
            n = float(m.n)
            if m.xx.shape[0] < m.yy.shape[0]:
                raise ValueError(f"source feature dim {m.xx.shape[0]} must be >= target feature dim {m.yy.shape[0]}")
            fitted = recolor_from_moments(m.x_mean.to(work), m.y_mean.to(work), (m.xx / n).to(work),
                                          (m.yy / n).to(work), (m.xy / n).to(work), jitter=jitter)
            maps[kind] = _head_maps_from_ridge(fitted, target_heads=getattr(acc, "target_kv_heads", acc.kv_heads),
                                               target_dim=acc.target_dim,
                                               selected_layers=selected, target_layer=target_layer,
                                               kind=cast(CacheKind, kind), ridge_lambda=jitter)
            del m, fitted
        layer_maps.append(TargetLayerMap(target_layer=target_layer, source_layers=selected,
                                         key_maps=maps["key"], value_maps=maps["value"]))
    return TransferMapArtifact(
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        layer_maps=tuple(layer_maps),
        source_kv_heads=int(key_moments.kv_heads),
        head_dim=int(key_moments.source_dim),
        metadata={
            "fit": "heterofold",
            "stage": "recolor",
            "jitter": str(jitter),
            "neighborhood_radius": str(radius),
            "solve_dtype": solve_dtype,
            "recolor_moments": "streamed-float64",
        },
    )


def load_mapper_artifact(
    path: str | Path, *, device: str = "cpu", dtype: Any | None = None
) -> TransferMapArtifact:
    """Load a mapper safetensor and reconstruct its typed metadata."""

    import torch

    from .artifacts import load_safetensors_robust

    # Read fully into host memory (no mmap: mapper files live on the geesefs network volume, where an mmap under load
    # can SIGBUS) with transient-error retries; bit-identical tensors to safetensors' load_file(path, device).
    tensors, metadata = load_safetensors_robust(path, device=device)
    if "artifact_json" not in metadata:
        raise ValueError("mapper artifact is missing artifact_json metadata")
    description = json.loads(metadata.pop("artifact_json"))
    layer_maps: list[TargetLayerMap] = []
    for layer_description in description["layer_maps"]:
        target_layer = int(layer_description["target_layer"])
        source_layers = tuple(
            int(index) for index in layer_description["source_layers"]
        )
        maps_by_kind: dict[str, tuple[LinearHeadMap, ...]] = {}
        for kind, metadata_key in (("key", "key_heads"), ("value", "value_heads")):
            head_maps: list[LinearHeadMap] = []
            for head_description in layer_description[metadata_key]:
                head = int(head_description["target_head"])
                base = f"layer.{target_layer}.{kind}.{head}"
                weights = tensors[f"{base}.weights"]
                x_mean = tensors[f"{base}.x_mean"]
                y_mean = tensors[f"{base}.y_mean"]
                if dtype is not None:
                    weights = weights.to(dtype=dtype)
                    x_mean = x_mean.to(dtype=dtype)
                    y_mean = y_mean.to(dtype=dtype)
                head_maps.append(
                    LinearHeadMap(
                        weights=weights,
                        x_mean=x_mean,
                        y_mean=y_mean,
                        source_layers=source_layers,
                        target_layer=target_layer,
                        target_head=head,
                        kind=cast(CacheKind, kind),
                        ridge_lambda=float(head_description["ridge_lambda"]),
                    )
                )
            maps_by_kind[kind] = tuple(head_maps)
        mlps: dict[str, MlpResidual | None] = {}
        embeddings: dict[str, EmbeddingResidual | None] = {}
        for kind in ("key", "value"):
            mlps[kind] = None
            if f"{kind}_mlp" in layer_description:  # non-linear residual (absent for linear maps)
                base = f"layer.{target_layer}.{kind}.mlp"
                up, bias, down = (tensors[f"{base}.{n}"] for n in ("up", "bias", "down"))
                if dtype is not None:
                    up, bias, down = up.to(dtype=dtype), bias.to(dtype=dtype), down.to(dtype=dtype)
                mlps[kind] = MlpResidual(up=up, bias=bias, down=down)
                desc = layer_description[f"{kind}_mlp"]
                if mlps[kind].hidden != int(desc["hidden"]) or desc.get("activation") != "gelu":
                    raise ValueError(f"mapper artifact: layer {target_layer} {kind} mlp {desc} does not match its "
                                     f"tensors / is not the gelu residual this loader applies")
            embeddings[kind] = None
            if f"{kind}_embedding" in layer_description:
                base = f"layer.{target_layer}.{kind}.embedding"
                cache_up, embed_up, down = (tensors[f"{base}.{n}"] for n in ("cache_up", "embed_up", "down"))
                if dtype is not None:
                    cache_up, embed_up, down = (x.to(dtype=dtype) for x in (cache_up, embed_up, down))
                embeddings[kind] = EmbeddingResidual(cache_up=cache_up, embed_up=embed_up, down=down)
                desc = layer_description[f"{kind}_embedding"]
                if embeddings[kind].rank != int(desc["rank"]):
                    raise ValueError(f"mapper artifact: layer {target_layer} {kind} embedding residual rank mismatch")
        layer_maps.append(
            TargetLayerMap(
                target_layer=target_layer,
                source_layers=source_layers,
                key_maps=maps_by_kind["key"],
                value_maps=maps_by_kind["value"],
                key_mlp=mlps["key"],
                value_mlp=mlps["value"],
                key_embedding=embeddings["key"],
                value_embedding=embeddings["value"],
            )
        )
    if not isinstance(tensors[next(iter(tensors))], torch.Tensor):
        raise TypeError("safetensors loader did not return torch tensors")
    return TransferMapArtifact(
        source_model_id=str(description["source_model_id"]),
        source_revision=str(description["source_revision"]),
        target_model_id=str(description["target_model_id"]),
        target_revision=str(description["target_revision"]),
        layer_maps=tuple(layer_maps),
        source_kv_heads=int(description["source_kv_heads"]),
        head_dim=int(description["head_dim"]),
        metadata={
            str(key): str(value)
            for key, value in description.get("metadata", {}).items()
        },
        format_version=str(description["format_version"]),
    )


def _fit_kind(
    source: Any,
    target_layer_cache: Any,
    selected_layers: tuple[int, ...],
    *,
    target_layer: int,
    kind: CacheKind,
    ridge_lambda: float,
    solve_dtype: str,
    standardize: bool,
) -> tuple[LinearHeadMap, ...]:
    """Fit one target layer and K/V kind with a shared covariance solve."""

    import torch

    design = _build_float32_design(source, selected_layers)
    target_heads = int(target_layer_cache.shape[1])
    target_dim = int(target_layer_cache.shape[3])
    response = target_layer_cache.permute(0, 2, 1, 3).reshape(
        design.shape[0], target_heads * target_dim
    )
    fitted = fit_centered_ridge(
        design,
        response.to(dtype=torch.float32),
        regularization=ridge_lambda,
        solve_dtype=solve_dtype,
        standardize=standardize,
    )
    result: list[LinearHeadMap] = []
    for head in range(target_heads):
        output_slice = slice(head * target_dim, (head + 1) * target_dim)
        result.append(
            LinearHeadMap(
                weights=fitted.coef[:, output_slice].detach().cpu().contiguous(),
                x_mean=fitted.x_mean.detach().cpu().contiguous(),
                y_mean=fitted.y_mean[output_slice].detach().cpu().contiguous(),
                source_layers=selected_layers,
                target_layer=target_layer,
                target_head=head,
                kind=kind,
                ridge_lambda=ridge_lambda,
            )
        )
    return tuple(result)


def _fit_kind_recolor(
    source: Any,
    target_layer_cache: Any,
    selected_layers: tuple[int, ...],
    *,
    target_layer: int,
    kind: CacheKind,
    jitter: float,
    solve_dtype: str,
) -> tuple[LinearHeadMap, ...]:
    """Fit one target layer and K/V kind with a single shared Recolor (moment-match) solve.

    Mirrors :func:`_fit_kind` exactly — same design, same per-head column slicing of the shared
    solve — but matches the target layer's joint (all-head) mean+covariance instead of minimizing
    reconstruction MSE.
    """

    import torch

    from .moment_match import fit_recolor_map

    design = _build_float32_design(source, selected_layers)
    target_heads = int(target_layer_cache.shape[1])
    target_dim = int(target_layer_cache.shape[3])
    response = target_layer_cache.permute(0, 2, 1, 3).reshape(
        design.shape[0], target_heads * target_dim
    )
    fitted = fit_recolor_map(
        design,
        response.to(dtype=torch.float32),
        solve_dtype=solve_dtype,
        jitter=jitter,
    )
    result: list[LinearHeadMap] = []
    for head in range(target_heads):
        output_slice = slice(head * target_dim, (head + 1) * target_dim)
        result.append(
            LinearHeadMap(
                weights=fitted.coef[:, output_slice].detach().cpu().contiguous(),
                x_mean=fitted.x_mean.detach().cpu().contiguous(),
                y_mean=fitted.y_mean[output_slice].detach().cpu().contiguous(),
                source_layers=selected_layers,
                target_layer=target_layer,
                target_head=head,
                kind=kind,
                ridge_lambda=jitter,
            )
        )
    return tuple(result)


def _recolor_row_chunks(
    source: Any,
    target_layer_cache: Any,
    selected_layers: tuple[int, ...],
    *,
    device: Any,
    chunk_rows: int,
) -> Any:
    """Yield ``(design_chunk, response_chunk)`` row blocks on ``device``.

    Same per-row features as :func:`_build_float32_design` (selected layers concatenated, each
    ``heads*dim`` in head-major order) and the same response layout as :func:`_fit_kind_recolor`,
    but only ``chunk_rows`` sequence positions at a time; the source/target tensors are only
    sliced (and copied to ``device`` block by block), never duplicated in full.
    """

    import torch

    _layers, batch, heads, sequence, dim = source.shape
    t_batch, t_heads, t_sequence, t_dim = target_layer_cache.shape
    if (t_batch, t_sequence) != (batch, sequence):
        raise ValueError("source and target batch/token axes must match")
    for b in range(int(batch)):
        for start in range(0, int(sequence), chunk_rows):
            stop = min(start + chunk_rows, int(sequence))
            rows = stop - start
            design = torch.cat(
                [
                    source[layer, b, :, start:stop, :]
                    .to(device=device)
                    .permute(1, 0, 2)
                    .reshape(rows, heads * dim)
                    for layer in selected_layers
                ],
                dim=1,
            )
            response = (
                target_layer_cache[b, :, start:stop, :]
                .to(device=device)
                .permute(1, 0, 2)
                .reshape(rows, t_heads * t_dim)
            )
            yield design, response


def _fit_kind_recolor_streamed(
    source: Any,
    target_layer_cache: Any,
    selected_layers: tuple[int, ...],
    *,
    target_layer: int,
    kind: CacheKind,
    jitter: float,
    solve_dtype: str,
    device: Any,
    chunk_rows: int,
) -> tuple[LinearHeadMap, ...]:
    """:func:`_fit_kind_recolor` from chunk-streamed sufficient statistics on ``device``."""

    from .moment_match import fit_recolor_map_streamed

    target_heads = int(target_layer_cache.shape[1])
    target_dim = int(target_layer_cache.shape[3])
    fitted = fit_recolor_map_streamed(
        _recolor_row_chunks(
            source, target_layer_cache, selected_layers, device=device, chunk_rows=chunk_rows
        ),
        solve_dtype=solve_dtype,
        jitter=jitter,
    )
    result: list[LinearHeadMap] = []
    for head in range(target_heads):
        output_slice = slice(head * target_dim, (head + 1) * target_dim)
        result.append(
            LinearHeadMap(
                weights=fitted.coef[:, output_slice].detach().cpu().contiguous(),
                x_mean=fitted.x_mean.detach().cpu().contiguous(),
                y_mean=fitted.y_mean[output_slice].detach().cpu().contiguous(),
                source_layers=selected_layers,
                target_layer=target_layer,
                target_head=head,
                kind=kind,
                ridge_lambda=jitter,
            )
        )
    return tuple(result)


def _all_finite_chunked(tensor: Any, *, chunk_elements: int = 64 * 1024 * 1024) -> bool:
    """Check a tensor without allocating a full-size boolean temporary.

    A single ``torch.isfinite`` over a paper-scale BF16 cache can allocate several
    GiB.  Chunking bounds the temporary to 64 MiB while preserving exact validation.
    """

    import torch

    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    flat = tensor.reshape(-1)
    for start in range(0, int(flat.numel()), chunk_elements):
        if not bool(torch.isfinite(flat[start : start + chunk_elements]).all().item()):
            return False
    return True


def _build_float32_design(source: Any, selected_layers: Sequence[int]) -> Any:
    """Build the ridge design without materializing a selected BF16 cache copy.

    Advanced indexing all selected layers first retains a large low-precision
    tensor beside the FP32 design. At paper scale that duplicate pushed k=24
    beyond an 80 GiB H100. Copying one layer at a time into a preallocated FP32
    design preserves the exact feature order while bounding transient memory.
    """

    import torch

    if not selected_layers:
        raise ValueError("selected_layers must not be empty")
    _layers, batch, heads, sequence, dim = source.shape
    samples = int(batch * sequence)
    features_per_layer = int(heads * dim)
    design = torch.empty(
        (samples, len(selected_layers) * features_per_layer),
        dtype=torch.float32,
        device=source.device,
    )
    for offset, layer_index in enumerate(selected_layers):
        layer = (
            source[layer_index].permute(0, 2, 1, 3).reshape(samples, features_per_layer)
        )
        start = offset * features_per_layer
        design[:, start : start + features_per_layer].copy_(layer)
    return design


def _apply_head_maps(features: Any, maps: Sequence[LinearHeadMap]) -> Any:
    if not maps:
        raise ValueError("at least one head map is required")
    if _is_torch_tensor(features):
        import torch

        weights = torch.stack(
            [
                torch.as_tensor(
                    item.weights, device=features.device, dtype=features.dtype
                )
                for item in maps
            ]
        )
        x_means = torch.stack(
            [
                torch.as_tensor(
                    item.x_mean, device=features.device, dtype=features.dtype
                )
                for item in maps
            ]
        )
        y_means = torch.stack(
            [
                torch.as_tensor(
                    item.y_mean, device=features.device, dtype=features.dtype
                )
                for item in maps
            ]
        )
        centered = features.unsqueeze(1) - x_means[None, :, None, :]
        return (
            torch.einsum("bhsf,hfd->bhsd", centered, weights)
            + y_means[None, :, None, :]
        )
    return _stack_heads([head_map.apply(features) for head_map in maps])


def _apply_mlp_residual(features: Any, maps: Sequence[LinearHeadMap], mlp: MlpResidual) -> Any:
    """The non-linear residual of one target layer + kind as [batch, n_kv, seq, head_dim] (added to the linear head
    outputs). Its input is centered by the head maps' shared x_mean (as in training, kvt/distill.py map_layer)."""
    if not _is_torch_tensor(features):
        raise TypeError("mlp residual maps need torch cache tensors")
    import torch

    x_mean = torch.as_tensor(maps[0].x_mean, device=features.device, dtype=features.dtype)
    flat = mlp.apply(features - x_mean)  # [batch, seq, n_kv * head_dim]
    batch, seq = int(flat.shape[0]), int(flat.shape[1])
    head_dim = int(flat.shape[-1]) // len(maps)
    return flat.view(batch, seq, len(maps), head_dim).permute(0, 2, 1, 3)


def _apply_embedding_residual(features: Any, maps: Sequence[LinearHeadMap], residual: EmbeddingResidual,
                              source_embeddings: Any) -> Any:
    """Embedding-conditioned residual as [batch, n_kv, seq, head_dim]."""
    if source_embeddings is None:
        raise ValueError("embedding-conditioned mapper requires source_embeddings for the mapped prefix")
    import torch

    x_mean = torch.as_tensor(maps[0].x_mean, device=features.device, dtype=features.dtype)
    flat = residual.apply(features - x_mean, source_embeddings)
    batch, seq = int(flat.shape[0]), int(flat.shape[1])
    head_dim = int(flat.shape[-1]) // len(maps)
    return flat.view(batch, seq, len(maps), head_dim).permute(0, 2, 1, 3)


def _pack_head_maps(
    maps: Sequence[LinearHeadMap], *, device: Any, dtype: Any | None
) -> tuple[Any, Any, Any, Any, Any]:
    if not maps:
        raise ValueError("at least one head map is required")

    import torch

    weights = torch.stack(
        [torch.as_tensor(item.weights, device=device, dtype=dtype) for item in maps]
    )
    x_means = torch.stack(
        [torch.as_tensor(item.x_mean, device=device, dtype=dtype) for item in maps]
    )
    y_means = torch.stack(
        [torch.as_tensor(item.y_mean, device=device, dtype=dtype) for item in maps]
    )
    if weights.ndim != 3 or x_means.ndim != 2 or y_means.ndim != 2:
        raise ValueError("head map tensors have incompatible ranks")
    if weights.shape[:2] != x_means.shape or weights.shape[::2] != y_means.shape:
        raise ValueError("head map weights and means have incompatible shapes")
    fused_bias = y_means - torch.bmm(x_means.unsqueeze(1), weights).squeeze(1)
    feature_count = int(weights.shape[1])
    packed_weights = weights.permute(1, 0, 2).reshape(feature_count, -1).contiguous()
    return (
        packed_weights,
        fused_bias.reshape(-1).contiguous(),
        weights,
        x_means,
        y_means,
    )


def _rows_identical(matrix: Any) -> bool:
    """True when every row of a [heads, features] tensor is bitwise identical.

    Ridge/distill fits share one design matrix across a layer's heads, so x_mean is the
    same row repeated; per-head-fit methods (e.g. Recolor) genuinely differ. Detected at
    pack time so `_apply_packed_map` can center ONCE instead of materializing the
    [batch, heads, seq, features] broadcast (8x the memory traffic at 32k).
    """

    import torch

    if matrix.ndim != 2 or matrix.shape[0] <= 1:
        return True
    return bool(torch.equal(matrix, matrix[0].expand_as(matrix)))


def _apply_packed_map(
    features: Any,
    head_weights: Any,
    x_means: Any,
    y_means: Any,
    *,
    target_kv_heads: int,
    head_dim: int,
    x_shared: bool = False,
) -> Any:
    import torch

    if features.device != head_weights.device or features.dtype != head_weights.dtype:
        raise ValueError(
            "source cache must match packed mapper device and dtype: "
            f"cache={features.device}/{features.dtype}, "
            f"mapper={head_weights.device}/{head_weights.dtype}"
        )
    batch, sequence, feature_count = (int(value) for value in features.shape)
    if tuple(head_weights.shape) != (target_kv_heads, feature_count, head_dim):
        raise ValueError("packed mapper weight shape does not match source features")
    if tuple(x_means.shape) != (target_kv_heads, feature_count) or tuple(
        y_means.shape
    ) != (target_kv_heads, head_dim):
        raise ValueError("packed mapper mean shape does not match source features")
    if x_shared:
        # one shared x_mean row (ridge/distill fits): center once [b, s, f] and batch the
        # per-head GEMMs over the SAME centered tensor. Identical arithmetic to the
        # broadcast form (the subtrahend rows are bitwise equal), ~8x less memory traffic.
        centered = features - x_means[0]
        return (
            torch.einsum("bsf,hfd->bhsd", centered, head_weights)
            + y_means[None, :, None, :]
        )
    centered = features.unsqueeze(1) - x_means[None, :, None, :]
    return (
        torch.einsum("bhsf,hfd->bhsd", centered, head_weights)
        + y_means[None, :, None, :]
    )


def _concat_source_features(
    layers: Sequence[CacheLayer],
    source_layers: Sequence[int],
    *,
    source_kv_heads: int,
    head_dim: int,
    positions: Any,
    source_rope: Any | None,
    kind: CacheKind,
) -> Any:
    pieces: list[Any] = []
    for source_layer in source_layers:
        if source_layer >= len(layers):
            raise ValueError(f"source layer {source_layer} is not present in cache")
        tensor = (
            layers[source_layer].keys if kind == "key" else layers[source_layer].values
        )
        if kind == "key" and source_rope is not None:
            tensor = _call_rope(source_rope, "strip", tensor, positions, source_layer)
        _validate_cache_tensor(
            tensor, source_kv_heads=source_kv_heads, head_dim=head_dim
        )
        pieces.append(_flatten_heads(tensor))
    return _concat(pieces, axis=-1)


def _validate_cache_tensor(tensor: Any, *, source_kv_heads: int, head_dim: int) -> None:
    shape = tuple(int(dim) for dim in tensor.shape)
    if len(shape) != 4:
        raise ValueError(
            f"cache tensors must be rank 4 batch x heads x seq x dim, got {shape}"
        )
    if shape[1] != source_kv_heads or shape[3] != head_dim:
        raise ValueError(
            "cache tensor shape mismatch: "
            f"expected heads={source_kv_heads}, dim={head_dim}, got {shape}"
        )


def _flatten_heads(tensor: Any) -> Any:
    batch, heads, seq, dim = (int(value) for value in tensor.shape)
    if _is_torch_tensor(tensor):
        return tensor.permute(0, 2, 1, 3).reshape(batch, seq, heads * dim)
    return np.asarray(tensor).transpose(0, 2, 1, 3).reshape(batch, seq, heads * dim)


def _stack_heads(head_tensors: Sequence[Any]) -> Any:
    if not head_tensors:
        raise ValueError("at least one head tensor is required")
    if _is_torch_tensor(head_tensors[0]):
        import torch  # type: ignore

        return torch.stack(tuple(head_tensors), dim=1)
    return np.stack(tuple(np.asarray(tensor) for tensor in head_tensors), axis=1)


def _concat(tensors: Sequence[Any], *, axis: int) -> Any:
    if not tensors:
        raise ValueError("at least one tensor is required")
    if _is_torch_tensor(tensors[0]):
        import torch  # type: ignore

        return torch.cat(tuple(tensors), dim=axis)
    return np.concatenate(tuple(np.asarray(tensor) for tensor in tensors), axis=axis)


def _roll_axis(tensor: Any, *, axis: int) -> Any:
    if int(tensor.shape[axis]) < 2:
        raise ValueError(
            f"axis {axis} must have length at least two for negative control"
        )
    if _is_torch_tensor(tensor):
        import torch  # type: ignore

        return torch.roll(tensor, shifts=1, dims=axis)
    return np.roll(np.asarray(tensor), shift=1, axis=axis)


def _default_positions(keys: Any) -> Any:
    seq = int(keys.shape[2])
    if _is_torch_tensor(keys):
        import torch  # type: ignore

        return torch.arange(seq, device=keys.device)
    return np.arange(seq)


def _call_rope(
    rope: Any, action: str, keys: Any, positions: Any, layer_index: int
) -> Any:
    names = {
        "strip": ("strip_keys", "strip_rope", "strip"),
        "apply": ("apply_keys", "apply_rope", "apply"),
    }[action]
    for name in names:
        method = getattr(rope, name, None)
        if method is None:
            continue
        try:
            return method(keys, positions=positions, layer_index=layer_index)
        except TypeError:
            try:
                return method(keys, positions)
            except TypeError:
                return method(keys)
    raise TypeError(f"rope adapter does not implement {action} for keys")


def _artifact_json(artifact: TransferMapArtifact) -> dict[str, Any]:
    def head_metadata(head_map: LinearHeadMap) -> dict[str, Any]:
        return {
            "source_layers": list(head_map.source_layers),
            "target_layer": head_map.target_layer,
            "target_head": head_map.target_head,
            "kind": head_map.kind,
            "ridge_lambda": head_map.ridge_lambda,
        }

    def layer_json(layer_map: TargetLayerMap) -> dict[str, Any]:
        out = {
            "target_layer": layer_map.target_layer,
            "source_layers": list(layer_map.source_layers),
            "key_heads": [head_metadata(head_map) for head_map in layer_map.key_maps],
            "value_heads": [head_metadata(head_map) for head_map in layer_map.value_maps],
        }
        for kind, mlp in (("key", layer_map.key_mlp), ("value", layer_map.value_mlp)):
            if mlp is not None:  # only when present: a linear map's JSON (and digest) is unchanged
                out[f"{kind}_mlp"] = {"hidden": mlp.hidden, "activation": "gelu"}
        for kind, residual in (("key", layer_map.key_embedding), ("value", layer_map.value_embedding)):
            if residual is not None:  # absent by default, preserving legacy JSON and digests
                out[f"{kind}_embedding"] = {"rank": residual.rank}
        return out

    return {
        "format_version": artifact.format_version,
        "source_model_id": artifact.source_model_id,
        "source_revision": artifact.source_revision,
        "target_model_id": artifact.target_model_id,
        "target_revision": artifact.target_revision,
        "source_kv_heads": artifact.source_kv_heads,
        "head_dim": artifact.head_dim,
        "metadata": artifact.metadata,
        "layer_maps": [layer_json(layer_map) for layer_map in artifact.layer_maps],
    }


def _update_tensor_hash(h: Any, tensor: Any) -> None:
    array = _to_numpy(tensor)
    h.update(str(array.dtype).encode("utf-8"))
    h.update(json.dumps(list(array.shape)).encode("utf-8"))
    h.update(np.ascontiguousarray(array).tobytes())


def _to_numpy(value: Any) -> np.ndarray[Any, Any]:
    if _is_torch_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _to_torch_tensor(value: Any) -> Any:
    if _is_torch_tensor(value):
        return value.detach().cpu().contiguous().clone()
    import torch  # type: ignore

    return torch.as_tensor(value).cpu().contiguous()


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch")
