"""Stage-1 ridge fitting for Qwen3.5/Qwen3.8 hybrid cache maps.

The fitter consumes paired :class:`kvt.qwen35.Qwen35Cache` objects produced from
identical receiver-tokenized IDs.  It keeps only float64 sufficient statistics:

* full-attention K and V use independent feature maps, head-preserving by default;
* DeltaNet convolution Q, K, and V use separate structured head mixers; and
* the recurrent state uses one head mixer shared over both cell coordinates.

The resulting tensors are directly consumable by :mod:`kvt.qwen35_map`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache
from .qwen35_map import (
    ATTENTION,
    LINEAR,
    Qwen35Map,
    canonical_layer_type,
    rotate_attention_keys,
    weight_name,
)

FIT_FORMAT = "qwen35-stage1-ridge-v1"
RIDGE_SCHEME = "fp64-raw-suffstats-trace-scaled-v1"
CACHE_SNAPSHOT_FORMAT = "qwen35-cache-snapshots-v1"
ATTENTION_FIT_MODES = ("head_preserving", "joint")
ATTENTION_KEY_SPACES = ("cache", "content")


@dataclass(frozen=True, slots=True)
class HybridGeometry:
    """Cache geometry needed by the stage-1 fitter."""

    attention_heads: int
    attention_head_dim: int
    linear_qk_heads: int
    linear_value_heads: int
    linear_head_dim: int
    conv_kernel_size: int
    rope_theta: float | None = None
    rotary_dim: int | None = None


class RidgeAccumulator:
    """Uncentered float64 sufficient statistics for a bias-free ridge map."""

    def __init__(self, input_features: int, output_features: int, *, device: Any = "cpu") -> None:
        import torch

        self.input_features = int(input_features)
        self.output_features = int(output_features)
        if self.input_features <= 0 or self.output_features <= 0:
            raise ValueError("ridge feature counts must be positive")
        self.device = torch.device(device)
        options = {"device": self.device, "dtype": torch.float64}
        self.xx = torch.zeros((self.input_features, self.input_features), **options)
        self.xy = torch.zeros((self.input_features, self.output_features), **options)
        self.yy = torch.zeros((), **options)
        self.rows = 0

    def update(self, x: Any, y: Any) -> None:
        import torch

        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("ridge observations must be rank-2 matrices")
        if x.shape[0] != y.shape[0]:
            raise ValueError("ridge design and response row counts differ")
        if x.shape[1] != self.input_features or y.shape[1] != self.output_features:
            raise ValueError(
                f"ridge observation shape mismatch: got {tuple(x.shape)} -> {tuple(y.shape)}, "
                f"expected (*, {self.input_features}) -> (*, {self.output_features})"
            )
        if x.shape[0] == 0:
            return
        x64 = x.detach().to(device=self.device, dtype=torch.float64)
        y64 = y.detach().to(device=self.device, dtype=torch.float64)
        if not bool(torch.isfinite(x64).all()) or not bool(torch.isfinite(y64).all()):
            raise ValueError("ridge observations contain non-finite values")
        self.xx.add_(x64.T @ x64)
        self.xy.add_(x64.T @ y64)
        self.yy.add_((y64 * y64).sum())
        self.rows += int(x64.shape[0])

    def solve(self, alpha: float, *, output_dtype: Any | None = None) -> tuple[Any, dict[str, Any]]:
        import torch

        if self.rows == 0:
            raise ValueError("cannot solve ridge fit without observations")
        alpha = float(alpha)
        if alpha < 0:
            raise ValueError("ridge alpha must be non-negative")
        scale = float(torch.trace(self.xx).item()) / self.input_features
        penalty = alpha * max(scale, torch.finfo(torch.float64).tiny)
        system = self.xx.clone()
        system.diagonal().add_(penalty)
        try:
            weight = torch.linalg.solve(system, self.xy)
            solver = "solve"
        except RuntimeError:
            weight = torch.linalg.pinv(system) @ self.xy
            solver = "pinv"
        sse = self.yy - 2.0 * (weight * self.xy).sum() + (weight * (self.xx @ weight)).sum()
        sse_value = max(0.0, float(sse.item()))
        yy_value = max(float(self.yy.item()), torch.finfo(torch.float64).tiny)
        diagnostics = {
            "rows": self.rows,
            "input_features": self.input_features,
            "output_features": self.output_features,
            "alpha": alpha,
            "penalty": penalty,
            "train_nrmse": (sse_value / yy_value) ** 0.5,
            "solver": solver,
            "statistics_dtype": "float64",
        }
        if output_dtype is None:
            output_dtype = torch.float32
        return weight.to(device="cpu", dtype=output_dtype).contiguous(), diagnostics


class Qwen35Stage1Fitter:
    """Accumulate and solve every tensor in a :class:`Qwen35Map`.

    Legacy defaults fit each KV head independently on post-RoPE cache keys.  Opt-in
    ``joint`` attention fitting removes the same-index head assumption, while
    ``content`` key space strips source RoPE before fitting and records enough pinned
    geometry for :func:`kvt.qwen35_map.map_state` to apply receiver RoPE afterward.
    """

    def __init__(
        self,
        *,
        source_layer_types: Sequence[str],
        target_layer_types: Sequence[str],
        source_layers: Sequence[Sequence[int]],
        source_geometry: HybridGeometry,
        target_geometry: HybridGeometry,
        stats_device: Any = "cpu",
        attention_fit_mode: str = "head_preserving",
        attention_key_space: str = "cache",
    ) -> None:
        self.source_layer_types = tuple(canonical_layer_type(value) for value in source_layer_types)
        self.target_layer_types = tuple(canonical_layer_type(value) for value in target_layer_types)
        self.source_layers = tuple(tuple(int(index) for index in band) for band in source_layers)
        self.source_geometry = source_geometry
        self.target_geometry = target_geometry
        self.attention_fit_mode = str(attention_fit_mode)
        self.attention_key_space = str(attention_key_space)
        if len(self.source_layers) != len(self.target_layer_types):
            raise ValueError("source_layers must have one band per target layer")
        if source_geometry.attention_head_dim != target_geometry.attention_head_dim:
            raise ValueError("attention fit requires equal source/target head dimensions")
        if self.attention_fit_mode not in ATTENTION_FIT_MODES:
            raise ValueError(f"unsupported attention fit mode: {self.attention_fit_mode!r}")
        if (
            self.attention_fit_mode == "head_preserving"
            and source_geometry.attention_heads != target_geometry.attention_heads
        ):
            raise ValueError("head-preserving attention fit requires equal source/target KV head counts")
        if self.attention_key_space not in ATTENTION_KEY_SPACES:
            raise ValueError(f"unsupported attention key space: {self.attention_key_space!r}")
        if self.attention_key_space == "content":
            for side, geometry in (("source", source_geometry), ("target", target_geometry)):
                if geometry.rope_theta is None or float(geometry.rope_theta) <= 0:
                    raise ValueError(f"content-space attention fit requires positive {side} rope_theta")
                if (
                    geometry.rotary_dim is None
                    or int(geometry.rotary_dim) <= 0
                    or int(geometry.rotary_dim) > geometry.attention_head_dim
                    or int(geometry.rotary_dim) % 2
                ):
                    raise ValueError(
                        f"content-space attention fit requires valid {side} rotary_dim"
                    )
        if source_geometry.linear_head_dim != target_geometry.linear_head_dim:
            raise ValueError("structured DeltaNet fit requires equal source/target head dimensions")
        if source_geometry.conv_kernel_size != target_geometry.conv_kernel_size:
            raise ValueError("structured DeltaNet fit requires equal convolution kernel sizes")

        self.accumulators: dict[str, RidgeAccumulator] = {}
        for target_layer, (kind, band) in enumerate(
            zip(self.target_layer_types, self.source_layers, strict=True)
        ):
            if not band:
                raise ValueError(f"target layer {target_layer} has an empty source band")
            if any(
                not 0 <= source_layer < len(self.source_layer_types)
                or self.source_layer_types[source_layer] != kind
                for source_layer in band
            ):
                raise ValueError(f"target layer {target_layer} has an incompatible source band")
            width = len(band)
            if kind == ATTENTION:
                if self.attention_fit_mode == "head_preserving":
                    p = width * source_geometry.attention_head_dim
                    q = target_geometry.attention_head_dim
                else:
                    p = (
                        width
                        * source_geometry.attention_heads
                        * source_geometry.attention_head_dim
                    )
                    q = target_geometry.attention_heads * target_geometry.attention_head_dim
                slots = ("attn_key", "attn_value")
                shapes = ((p, q), (p, q))
            else:
                slots = ("linear_conv_q", "linear_conv_k", "linear_conv_v", "linear_recurrent")
                shapes = (
                    (width * source_geometry.linear_qk_heads, target_geometry.linear_qk_heads),
                    (width * source_geometry.linear_qk_heads, target_geometry.linear_qk_heads),
                    (width * source_geometry.linear_value_heads, target_geometry.linear_value_heads),
                    (width * source_geometry.linear_value_heads, target_geometry.linear_value_heads),
                )
            for slot, (p, q) in zip(slots, shapes, strict=True):
                self.accumulators[weight_name(target_layer, slot)] = RidgeAccumulator(
                    p, q, device=stats_device
                )
        self.documents = 0

    def update(self, source: Qwen35Cache, target: Qwen35Cache) -> None:
        """Accumulate one final source/target cache pair."""

        self.update_snapshot(source, target, final=True)

    def update_snapshot(
        self, source: Qwen35Cache, target: Qwen35Cache, *, final: bool = False
    ) -> None:
        """Accumulate one linear boundary, plus attention and a document on the final one."""

        self._update_pair(source, target, attention=final, linear=True)
        if final:
            self.documents += 1

    def update_snapshots(
        self,
        source_snapshots: Sequence[Qwen35Cache],
        target_snapshots: Sequence[Qwen35Cache],
    ) -> None:
        """Accumulate linear states at every boundary and attention at the final boundary."""

        sources = tuple(source_snapshots)
        targets = tuple(target_snapshots)
        if not sources or len(sources) != len(targets):
            raise ValueError("paired cache snapshots must have the same non-zero count")
        sequence_lengths = [cache.sequence_length for cache in sources]
        if any(right <= left for left, right in zip(sequence_lengths, sequence_lengths[1:])):
            raise ValueError("cache snapshot sequence lengths must be strictly increasing")
        for index, (source, target) in enumerate(zip(sources, targets, strict=True)):
            self.update_snapshot(source, target, final=index == len(sources) - 1)

    def _update_pair(
        self,
        source: Qwen35Cache,
        target: Qwen35Cache,
        *,
        attention: bool,
        linear: bool,
    ) -> None:
        if len(source.layers) != len(self.source_layer_types):
            raise ValueError("source cache layer count does not match fitter")
        if len(target.layers) != len(self.target_layer_types):
            raise ValueError("target cache layer count does not match fitter")
        if source.sequence_length != target.sequence_length:
            raise ValueError("paired source and target caches must use identical token lengths")

        for target_layer, (kind, band) in enumerate(
            zip(self.target_layer_types, self.source_layers, strict=True)
        ):
            target_state = target.layers[target_layer]
            source_states = [source.layers[index] for index in band]
            if kind == ATTENTION:
                if not attention:
                    continue
                if not isinstance(target_state, FullAttentionState) or any(
                    not isinstance(state, FullAttentionState) for state in source_states
                ):
                    raise TypeError(f"target layer {target_layer} expected full-attention cache states")
                self._update_attention(target_layer, source_states, target_state)
            else:
                if not linear:
                    continue
                if not isinstance(target_state, LinearAttentionState) or any(
                    not isinstance(state, LinearAttentionState) for state in source_states
                ):
                    raise TypeError(f"target layer {target_layer} expected linear-attention cache states")
                self._update_linear(target_layer, source_states, target_state)

    def _update_attention(
        self,
        target_layer: int,
        source_states: Sequence[FullAttentionState],
        target_state: FullAttentionState,
    ) -> None:
        for slot, attribute in (("attn_key", "keys"), ("attn_value", "values")):
            sources = [getattr(state, attribute) for state in source_states]
            target = getattr(target_state, attribute)
            if target is None or any(tensor is None for tensor in sources):
                raise ValueError(f"target layer {target_layer} {slot} is uninitialized")
            expected_source = (
                self.source_geometry.attention_heads,
                self.source_geometry.attention_head_dim,
            )
            expected_target = (
                self.target_geometry.attention_heads,
                self.target_geometry.attention_head_dim,
            )
            if any(
                tensor.ndim != 4
                or (int(tensor.shape[1]), int(tensor.shape[3])) != expected_source
                for tensor in sources
            ):
                raise ValueError(f"target layer {target_layer} {slot} source geometry mismatch")
            if target.ndim != 4 or (int(target.shape[1]), int(target.shape[3])) != expected_target:
                raise ValueError(f"target layer {target_layer} {slot} target geometry mismatch")
            source_prefix = tuple(sources[0].shape[:3])
            if any(tuple(tensor.shape[:3]) != source_prefix for tensor in sources) or (
                int(target.shape[0]), int(target.shape[2])
            ) != (int(sources[0].shape[0]), int(sources[0].shape[2])):
                raise ValueError(f"target layer {target_layer} {slot} paired axes differ")
            if slot == "attn_key" and self.attention_key_space == "content":
                sources = [
                    rotate_attention_keys(
                        tensor,
                        theta=float(self.source_geometry.rope_theta),
                        rotary_dim=int(self.source_geometry.rotary_dim),
                        inverse=True,
                    )
                    for tensor in sources
                ]
                target = rotate_attention_keys(
                    target,
                    theta=float(self.target_geometry.rope_theta),
                    rotary_dim=int(self.target_geometry.rotary_dim),
                    inverse=True,
                )
            x, y = _attention_rows(sources, target, mode=self.attention_fit_mode)
            self.accumulators[weight_name(target_layer, slot)].update(x, y)

    def _update_linear(
        self,
        target_layer: int,
        source_states: Sequence[LinearAttentionState],
        target_state: LinearAttentionState,
    ) -> None:
        source_conv = [state.conv_state for state in source_states]
        target_conv = target_state.conv_state
        if target_conv is None or any(tensor is None for tensor in source_conv):
            raise ValueError(f"target layer {target_layer} convolution state is uninitialized")
        source_parts = [self._split_conv(tensor, self.source_geometry) for tensor in source_conv]
        target_parts = self._split_conv(target_conv, self.target_geometry)
        for part_index, (slot, source_heads) in enumerate(
            (
                ("linear_conv_q", self.source_geometry.linear_qk_heads),
                ("linear_conv_k", self.source_geometry.linear_qk_heads),
                ("linear_conv_v", self.source_geometry.linear_value_heads),
            )
        ):
            sources = [parts[part_index] for parts in source_parts]
            target = target_parts[part_index]
            if any(int(tensor.shape[1]) != source_heads for tensor in sources):
                raise ValueError(f"target layer {target_layer} {slot} source head mismatch")
            x, y = _structured_mixer_rows(sources, target)
            self.accumulators[weight_name(target_layer, slot)].update(x, y)

        source_recurrent = [state.recurrent_state for state in source_states]
        target_recurrent = target_state.recurrent_state
        if target_recurrent is None or any(tensor is None for tensor in source_recurrent):
            raise ValueError(f"target layer {target_layer} recurrent state is uninitialized")
        x, y = _structured_mixer_rows(source_recurrent, target_recurrent)
        self.accumulators[weight_name(target_layer, "linear_recurrent")].update(x, y)

    @staticmethod
    def _split_conv(tensor: Any, geometry: HybridGeometry) -> tuple[Any, Any, Any]:
        expected_channels = (
            2 * geometry.linear_qk_heads + geometry.linear_value_heads
        ) * geometry.linear_head_dim
        if tensor.ndim != 3 or tuple(tensor.shape[1:]) != (
            expected_channels,
            geometry.conv_kernel_size,
        ):
            raise ValueError(
                f"convolution cache shape {tuple(tensor.shape)} does not match "
                f"(*, {expected_channels}, {geometry.conv_kernel_size})"
            )
        qk_width = geometry.linear_qk_heads * geometry.linear_head_dim
        q, k, v = tensor.split((qk_width, qk_width, tensor.shape[1] - 2 * qk_width), dim=1)
        return tuple(
            part.reshape(part.shape[0], heads, geometry.linear_head_dim, part.shape[-1])
            for part, heads in (
                (q, geometry.linear_qk_heads),
                (k, geometry.linear_qk_heads),
                (v, geometry.linear_value_heads),
            )
        )

    def solve(
        self,
        *,
        alpha: float,
        source_model_id: str,
        source_revision: str,
        target_model_id: str,
        target_revision: str,
        metadata: Mapping[str, Any] | None = None,
        output_dtype: Any | None = None,
    ) -> Qwen35Map:
        weights: dict[str, Any] = {}
        diagnostics: dict[str, Any] = {}
        for name in sorted(self.accumulators):
            weights[name], diagnostics[name] = self.accumulators[name].solve(
                alpha, output_dtype=output_dtype
            )
        artifact_metadata = dict(metadata or {})
        artifact_metadata.update(
            {
                "fit_format": FIT_FORMAT,
                "ridge_scheme": RIDGE_SCHEME,
                "documents": self.documents,
                "fit_diagnostics": diagnostics,
            }
        )
        if self.attention_fit_mode != "head_preserving":
            artifact_metadata["attention_fit_mode"] = self.attention_fit_mode
        if self.attention_key_space == "content":
            artifact_metadata.update(
                {
                    "attention_key_space": self.attention_key_space,
                    "source_attention_rope": {
                        "theta": float(self.source_geometry.rope_theta),
                        "rotary_dim": int(self.source_geometry.rotary_dim),
                    },
                    "target_attention_rope": {
                        "theta": float(self.target_geometry.rope_theta),
                        "rotary_dim": int(self.target_geometry.rotary_dim),
                    },
                }
            )
        return Qwen35Map(
            source_model_id=source_model_id,
            source_revision=source_revision,
            target_model_id=target_model_id,
            target_revision=target_revision,
            source_layer_types=self.source_layer_types,
            target_layer_types=self.target_layer_types,
            source_layers=self.source_layers,
            weights=weights,
            source_attention_heads=self.source_geometry.attention_heads,
            target_attention_heads=self.target_geometry.attention_heads,
            attention_head_dim=self.source_geometry.attention_head_dim,
            source_linear_qk_heads=self.source_geometry.linear_qk_heads,
            target_linear_qk_heads=self.target_geometry.linear_qk_heads,
            source_linear_value_heads=self.source_geometry.linear_value_heads,
            target_linear_value_heads=self.target_geometry.linear_value_heads,
            linear_head_dim=self.source_geometry.linear_head_dim,
            conv_kernel_size=self.source_geometry.conv_kernel_size,
            metadata=artifact_metadata,
        )


def _attention_rows(
    tensors: Sequence[Any], target: Any, *, mode: str = "head_preserving"
) -> tuple[Any, Any]:
    """Rows matching qwen35_map's head-preserving or joint-head ordering."""

    import torch

    if mode == "head_preserving":
        x = torch.cat([tensor.detach() for tensor in tensors], dim=-1).reshape(
            -1, len(tensors) * tensors[0].shape[-1]
        )
        y = target.detach().reshape(-1, target.shape[-1])
        return x, y
    if mode != "joint":
        raise ValueError(f"unsupported attention fit mode: {mode!r}")
    stacked = torch.stack([tensor.detach() for tensor in tensors], dim=2)
    x = stacked.permute(0, 3, 2, 1, 4).reshape(
        -1, len(tensors) * tensors[0].shape[1] * tensors[0].shape[-1]
    )
    y = target.detach().permute(0, 2, 1, 3).reshape(
        -1, target.shape[1] * target.shape[-1]
    )
    return x, y


def _structured_mixer_rows(sources: Sequence[Any], target: Any) -> tuple[Any, Any]:
    """Flatten shared trailing coordinates while preserving band-major head order."""

    import torch

    if not sources:
        raise ValueError("structured mixer needs at least one source tensor")
    shape = tuple(sources[0].shape)
    if len(shape) < 3 or any(tuple(tensor.shape) != shape for tensor in sources):
        raise ValueError("structured mixer source shapes differ")
    if target.ndim != len(shape) or tuple(target.shape[0:1] + target.shape[2:]) != tuple(
        sources[0].shape[0:1] + sources[0].shape[2:]
    ):
        raise ValueError("structured mixer source/target shared axes differ")
    stacked = torch.stack([tensor.detach() for tensor in sources], dim=1)
    # [batch, band, heads, ...] -> [batch, ..., band, heads]
    trailing = list(range(3, stacked.ndim))
    x = stacked.permute(0, *trailing, 1, 2).reshape(-1, len(sources) * shape[1])
    target_trailing = list(range(2, target.ndim))
    y = target.detach().permute(0, *target_trailing, 1).reshape(-1, target.shape[1])
    return x, y


def cache_to(cache: Qwen35Cache, device: Any, *, include_attention: bool = True) -> Qwen35Cache:
    """Detach a hybrid cache and copy populated tensors to ``device``.

    ``include_attention=False`` produces a compact boundary snapshot containing
    only the fixed-size convolution and recurrent states.
    """

    layers: list[FullAttentionState | LinearAttentionState] = []
    for layer in cache.layers:
        if isinstance(layer, FullAttentionState):
            if include_attention:
                layers.append(
                    FullAttentionState(
                        None if layer.keys is None else layer.keys.detach().to(device),
                        None if layer.values is None else layer.values.detach().to(device),
                        layer.is_initialized,
                    )
                )
            else:
                layers.append(FullAttentionState(None, None, False))
        else:
            layers.append(
                LinearAttentionState(
                    None if layer.conv_state is None else layer.conv_state.detach().to(device),
                    None if layer.recurrent_state is None else layer.recurrent_state.detach().to(device),
                    layer.is_conv_state_initialized,
                    layer.is_recurrent_state_initialized,
                    layer.has_previous_state,
                )
            )
    return Qwen35Cache(layers, cache.sequence_length)


def cache_to_cpu(cache: Qwen35Cache) -> Qwen35Cache:
    """Detach a hybrid cache and copy every populated tensor to CPU."""

    return cache_to(cache, "cpu")


def cache_payload(cache: Qwen35Cache) -> dict[str, Any]:
    """Return a tensor-only serialization payload for resumable source captures."""

    layers: list[dict[str, Any]] = []
    for state in cache_to_cpu(cache).layers:
        if isinstance(state, FullAttentionState):
            layers.append(
                {
                    "type": ATTENTION,
                    "keys": state.keys,
                    "values": state.values,
                    "is_initialized": state.is_initialized,
                }
            )
        else:
            layers.append(
                {
                    "type": LINEAR,
                    "conv_state": state.conv_state,
                    "recurrent_state": state.recurrent_state,
                    "is_conv_state_initialized": state.is_conv_state_initialized,
                    "is_recurrent_state_initialized": state.is_recurrent_state_initialized,
                    "has_previous_state": state.has_previous_state,
                }
            )
    return {"sequence_length": cache.sequence_length, "layers": layers}


def cache_from_payload(payload: Mapping[str, Any]) -> Qwen35Cache:
    """Rebuild a typed cache from :func:`cache_payload`."""

    layers: list[FullAttentionState | LinearAttentionState] = []
    for row in payload["layers"]:
        kind = canonical_layer_type(row["type"])
        if kind == ATTENTION:
            layers.append(
                FullAttentionState(row["keys"], row["values"], bool(row["is_initialized"]))
            )
        else:
            layers.append(
                LinearAttentionState(
                    row["conv_state"],
                    row["recurrent_state"],
                    bool(row["is_conv_state_initialized"]),
                    bool(row["is_recurrent_state_initialized"]),
                    bool(row["has_previous_state"]),
                )
            )
    return Qwen35Cache(layers, int(payload["sequence_length"]))


def cache_snapshots_payload(caches: Sequence[Qwen35Cache]) -> dict[str, Any]:
    """Serialize boundary snapshots while retaining the legacy singleton payload."""

    snapshots = tuple(caches)
    if not snapshots:
        raise ValueError("at least one cache snapshot is required")
    if len(snapshots) == 1:
        return cache_payload(snapshots[0])
    sequence_lengths = [cache.sequence_length for cache in snapshots]
    if any(right <= left for left, right in zip(sequence_lengths, sequence_lengths[1:])):
        raise ValueError("cache snapshot sequence lengths must be strictly increasing")
    return {
        "format": CACHE_SNAPSHOT_FORMAT,
        "sequence_lengths": sequence_lengths,
        "snapshots": [cache_payload(cache) for cache in snapshots],
    }


def cache_snapshots_from_payload(payload: Mapping[str, Any]) -> tuple[Qwen35Cache, ...]:
    """Load a snapshot sequence or one legacy final-cache payload."""

    if "snapshots" not in payload:
        return (cache_from_payload(payload),)
    if payload.get("format") != CACHE_SNAPSHOT_FORMAT:
        raise ValueError(f"unsupported cache snapshot format: {payload.get('format')!r}")
    snapshots = tuple(cache_from_payload(row) for row in payload["snapshots"])
    sequence_lengths = [cache.sequence_length for cache in snapshots]
    if sequence_lengths != [int(value) for value in payload.get("sequence_lengths", ())]:
        raise ValueError("cache snapshot sequence-length metadata does not match payload")
    if not snapshots or any(
        right <= left for left, right in zip(sequence_lengths, sequence_lengths[1:])
    ):
        raise ValueError("cache snapshot sequence lengths must be strictly increasing")
    return snapshots


def token_ids_digest(documents: Iterable[Sequence[int]]) -> str:
    """Hash exact document boundaries and receiver-tokenized IDs deterministically."""

    canonical = [[int(token) for token in document] for document in documents]
    return hashlib.sha256(
        json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()


def write_json_atomic(path: str | Path, value: Mapping[str, Any]) -> None:
    """Write sorted deterministic JSON with an atomic rename."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)


__all__ = [
    "FIT_FORMAT",
    "RIDGE_SCHEME",
    "CACHE_SNAPSHOT_FORMAT",
    "HybridGeometry",
    "Qwen35Stage1Fitter",
    "RidgeAccumulator",
    "cache_from_payload",
    "cache_payload",
    "cache_snapshots_from_payload",
    "cache_snapshots_payload",
    "cache_to",
    "cache_to_cpu",
    "token_ids_digest",
    "write_json_atomic",
]
