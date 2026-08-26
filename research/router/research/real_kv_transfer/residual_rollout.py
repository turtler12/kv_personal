# pyright: reportMissingImports=false
"""Rollout-aware low-rank residual training for real KV transfer.

This module is intentionally self-contained around the experiment-specific
training loop, while reusing pinned config/model/dataset helpers from the
existing package.  The tensor helpers are small and unit-testable without CUDA or
Transformers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from .artifacts import write_json_atomic
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .config import load_config
from .mapper import (
    CacheLayer,
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
    normalise_cache_layers,
)
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint


class RopeAdapter(Protocol):
    def strip_keys(
        self, keys: Any, positions: Any, layer_index: int | None = None
    ) -> Any: ...
    def apply_keys(
        self, keys: Any, positions: Any, layer_index: int | None = None
    ) -> Any: ...


ResidualFeatureMode = Literal[
    "base",
    "source",
    "source_minus_base",
    "source_base",
    "aligned_source_base",
    "mapper_source_base",
    "oracle_residual",
]
ResidualKind = Literal["linear", "quadratic", "mlp", "gated"]
RolloutObjective = Literal["native_8b_kl", "source_32b_teacher_kl"]


@dataclass(frozen=True, slots=True)
class RolloutResidualConfig:
    config: Path
    mapper: Path
    output_dir: Path
    base_mode: Literal["direct", "ridge"] = "direct"
    feature_mode: ResidualFeatureMode = "base"
    residual_kind: ResidualKind = "linear"
    rank: int = 8
    key_rank: int | None = None
    value_rank: int | None = None
    sample_offset: int = 0
    train_samples: int = 64
    val_samples: int = 16
    final_samples: int = 28
    final_chunk_offset: int = 100
    steps: int = 200
    rollout_steps: int = 32
    lr: float = 1e-3
    lr_schedule: Literal["constant", "cosine"] = "constant"
    min_lr: float = 0.0
    warmup_steps: int = 0
    kv_warmup_steps: int = 0
    weight_decay: float = 0.0
    batch_size: int = 1
    residual_scale: float = 1.0
    residual_scales: tuple[float, ...] | None = None
    objective: RolloutObjective = "native_8b_kl"
    native_8b_anchor_weight: float = 0.0
    max_seq_len: int = 256
    eval_every: int = 25
    save_every: int = 25
    seed: int = 20260815
    resume: bool = True
    device: str | None = None
    source_device: str | None = None
    target_device: str | None = None
    dtype: str | None = None
    local_files_only: bool | None = None
    eval_only: bool = False
    checkpoint: Path | None = None

    def __post_init__(self) -> None:
        if self.base_mode not in {"direct", "ridge"}:
            raise ValueError("base_mode must be 'direct' or 'ridge'")
        if self.base_mode == "ridge" and self.mapper is None:
            raise ValueError("--mapper is required when --base-mode=ridge")
        if self.residual_kind not in {"linear", "quadratic", "mlp", "gated"}:
            raise ValueError(
                "residual_kind must be 'linear', 'quadratic', 'mlp', or 'gated'"
            )
        if self.feature_mode not in {
            "base",
            "source",
            "source_minus_base",
            "source_base",
            "aligned_source_base",
            "mapper_source_base",
            "oracle_residual",
        }:
            raise ValueError("unknown feature_mode")
        if self.base_mode != "ridge" and self.feature_mode != "base":
            raise ValueError("non-base feature modes require --base-mode=ridge")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.key_rank is not None and self.key_rank <= 0:
            raise ValueError("key_rank must be positive")
        if self.value_rank is not None and self.value_rank <= 0:
            raise ValueError("value_rank must be positive")
        if self.sample_offset < 0:
            raise ValueError("sample_offset must be non-negative")
        if self.train_samples <= 0 or self.val_samples <= 0:
            raise ValueError("train_samples and val_samples must be positive")
        if self.final_samples < 0:
            raise ValueError("final_samples must be non-negative")
        if self.final_chunk_offset < 0:
            raise ValueError("final_chunk_offset must be non-negative")
        if self.steps <= 0 or self.rollout_steps <= 0:
            raise ValueError("steps and rollout_steps must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.lr <= 0 or self.min_lr < 0 or self.min_lr > self.lr:
            raise ValueError("learning rates must satisfy 0 <= min_lr <= lr and lr > 0")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")
        if self.warmup_steps < 0 or self.kv_warmup_steps < 0:
            raise ValueError("warmup_steps and kv_warmup_steps must be non-negative")
        if self.residual_scale < 0:
            raise ValueError("residual_scale must be non-negative")
        if self.residual_scales is not None and (
            not self.residual_scales or any(scale < 0 for scale in self.residual_scales)
        ):
            raise ValueError("residual_scales must contain non-negative values")
        if self.objective not in {"native_8b_kl", "source_32b_teacher_kl"}:
            raise ValueError("objective must be 'native_8b_kl' or 'source_32b_teacher_kl'")
        if self.native_8b_anchor_weight < 0:
            raise ValueError("native_8b_anchor_weight must be non-negative")
        if self.eval_only and self.checkpoint is None:
            raise ValueError("--checkpoint is required with --eval-only")


@dataclass(frozen=True, slots=True)
class EvalSummary:
    base_mode: str
    feature_mode: str
    mapper_path: str
    mapper_digest: str
    residual_kind: str
    rank: int
    direct_kl32: float
    ridge_kl32: float
    residual_kl32: float
    direct_top1: float
    ridge_top1: float
    residual_top1: float
    direct_kl32_se: float = 0.0
    ridge_kl32_se: float = 0.0
    residual_kl32_se: float = 0.0
    ridge_gap_recovery: float | None = None
    residual_gap_recovery: float | None = None
    source_device: str | None = None
    target_device: str | None = None
    residual_scale: float = 1.0
    rollout_objective: str = "native_8b_kl"
    native_8b_anchor_weight: float = 0.0
    direct_source_teacher_kl: float | None = None
    ridge_source_teacher_kl: float | None = None
    residual_source_teacher_kl: float | None = None
    direct_native_8b_anchor_kl: float | None = None
    ridge_native_8b_anchor_kl: float | None = None
    residual_native_8b_anchor_kl: float | None = None


@dataclass(frozen=True, slots=True)
class SelectionSummary:
    base_mode: str
    feature_mode: str
    mapper_path: str
    mapper_digest: str
    residual_kind: str
    rank: int
    step: int
    validation_kl32: float
    validation_top1: float
    source_device: str | None = None
    target_device: str | None = None
    residual_scale: float = 1.0
    validation_kl32_se: float = 0.0
    validation_ridge_kl32: float | None = None
    validation_delta_kl32: float | None = None
    validation_delta_kl32_se: float | None = None
    residual_better_samples: int | None = None
    ridge_better_samples: int | None = None
    ties: int | None = None
    rollout_objective: str = "native_8b_kl"
    native_8b_anchor_weight: float = 0.0
    validation_source_teacher_kl: float | None = None
    validation_native_8b_anchor_kl: float | None = None
    validation_source_teacher_delta_kl: float | None = None
    validation_source_teacher_delta_kl_se: float | None = None


class SameLayerLowRankKVResidual:
    """Per-layer linear, factorized-quadratic, or MLP delta with zero-init identity.

    The module returns ``original + delta``.  For keys, ``delta`` is computed in
    content space and added to original post-RoPE keys by :func:`apply_residual_to_layer`,
    so zero output factors reproduce direct injection exactly.  ``quadratic`` uses
    the low-rank factorization ``((x @ A) * (x @ B)) @ C`` and therefore tests
    pairwise feature interactions without materializing all quadratic features.
    ``mlp`` RMS-normalizes per layer/head feature vectors, applies a low-rank
    projection, SiLU nonlinearity, and a zero-initialized output projection.
    ``gated`` uses the same source-conditioned trunk for a correction branch and
    a bounded ``tanh`` gate. Its gate projection is exactly zero-initialized while
    the correction branch is live, so the initial cache is exactly the ridge base
    and the gate still has a first-step gradient path.
    """

    def __init__(
        self,
        *,
        torch: Any,
        layers: int,
        heads: int,
        head_dim: int,
        rank: int,
        key_rank: int | None = None,
        value_rank: int | None = None,
        input_dim: int | None = None,
        kind: ResidualKind = "linear",
        scale: float = 1.0,
    ) -> None:
        if rank <= 0:
            raise ValueError("rank must be positive")
        if kind not in {"linear", "quadratic", "mlp", "gated"}:
            raise ValueError("kind must be 'linear', 'quadratic', 'mlp', or 'gated'")
        if scale < 0:
            raise ValueError("scale must be non-negative")
        self.torch = torch
        self.layers = layers
        self.heads = heads
        self.head_dim = head_dim
        self.input_dim = head_dim if input_dim is None else input_dim
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        self.rank = rank
        self.key_rank = rank if key_rank is None else key_rank
        self.value_rank = rank if value_rank is None else value_rank
        if self.key_rank <= 0 or self.value_rank <= 0:
            raise ValueError("key_rank and value_rank must be positive")
        self.kind = kind
        self.scale = float(scale)
        # Keep projected-feature variance comparable when concatenation doubles the
        # input width. Existing one-cache arms are unchanged because input_dim=head_dim.
        scale = 1.0 / max(1, self.input_dim) ** 0.5
        self.key_a = torch.nn.Parameter(
            torch.randn(layers, heads, self.input_dim, self.key_rank) * scale
        )
        self.value_a = torch.nn.Parameter(
            torch.randn(layers, heads, self.input_dim, self.value_rank) * scale
        )
        if kind == "linear":
            self.key_b = torch.nn.Parameter(
                torch.zeros(layers, heads, self.key_rank, head_dim)
            )
            self.value_b = torch.nn.Parameter(
                torch.zeros(layers, heads, self.value_rank, head_dim)
            )
            self._parameter_names = ("key_a", "key_b", "value_a", "value_b")
        elif kind == "quadratic":
            self.key_b = torch.nn.Parameter(
                torch.randn(layers, heads, self.input_dim, self.key_rank) * scale
            )
            self.value_b = torch.nn.Parameter(
                torch.randn(layers, heads, self.input_dim, self.value_rank) * scale
            )
            self.key_out = torch.nn.Parameter(
                torch.zeros(layers, heads, self.key_rank, head_dim)
            )
            self.value_out = torch.nn.Parameter(
                torch.zeros(layers, heads, self.value_rank, head_dim)
            )
            self._parameter_names = (
                "key_a",
                "key_b",
                "key_out",
                "value_a",
                "value_b",
                "value_out",
            )
        elif kind == "mlp":
            self.key_b = torch.nn.Parameter(
                torch.zeros(layers, heads, self.key_rank, head_dim)
            )
            self.value_b = torch.nn.Parameter(
                torch.zeros(layers, heads, self.value_rank, head_dim)
            )
            self._parameter_names = ("key_a", "key_b", "value_a", "value_b")
        else:
            self.key_b = torch.nn.Parameter(
                torch.randn(layers, heads, self.key_rank, head_dim)
                / max(1, self.key_rank) ** 0.5
            )
            self.value_b = torch.nn.Parameter(
                torch.randn(layers, heads, self.value_rank, head_dim)
                / max(1, self.value_rank) ** 0.5
            )
            self.key_gate = torch.nn.Parameter(
                torch.zeros(layers, heads, self.key_rank, head_dim)
            )
            self.value_gate = torch.nn.Parameter(
                torch.zeros(layers, heads, self.value_rank, head_dim)
            )
            self._parameter_names = (
                "key_a",
                "key_b",
                "key_gate",
                "value_a",
                "value_b",
                "value_gate",
            )

    def parameters(self) -> Iterable[Any]:
        return tuple(getattr(self, name) for name in self._parameter_names)

    def state_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._parameter_names}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if set(state) != set(self._parameter_names):
            raise ValueError(
                "checkpoint residual parameters do not match configured architecture"
            )
        for name, value in state.items():
            getattr(self, name).data.copy_(value)

    def to(self, device: Any = None, dtype: Any = None) -> "SameLayerLowRankKVResidual":
        for parameter in self.parameters():
            parameter.data = parameter.data.to(device=device, dtype=dtype)
        return self

    def _projected_features(
        self, values: Any, *, layer_index: int, cache_kind: str
    ) -> Any:
        if cache_kind not in {"key", "value"}:
            raise ValueError("cache_kind must be 'key' or 'value'")
        if values.shape[-1] != self.input_dim:
            raise ValueError(
                f"feature width {values.shape[-1]} does not match input_dim {self.input_dim}"
            )
        features = values.float()
        if self.kind in {"mlp", "gated"}:
            rms = self.torch.sqrt(features.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            features = features / rms
        a = getattr(self, f"{cache_kind}_a")[layer_index].float()
        return self.torch.matmul(features, a)

    def gate(self, values: Any, *, layer_index: int, cache_kind: str) -> Any:
        """Return the elementwise bounded gate for a gated residual."""

        if self.kind != "gated":
            raise ValueError("gate is only defined for kind='gated'")
        projected = self._projected_features(
            values, layer_index=layer_index, cache_kind=cache_kind
        )
        gate_out = getattr(self, f"{cache_kind}_gate")[layer_index].float()
        return self.torch.tanh(self.torch.matmul(projected, gate_out))

    def delta(self, values: Any, *, layer_index: int, cache_kind: str) -> Any:
        """Return a low-rank linear or genuinely quadratic feature correction."""

        first = self._projected_features(
            values, layer_index=layer_index, cache_kind=cache_kind
        )
        if self.kind == "linear":
            out = getattr(self, f"{cache_kind}_b")[layer_index].float()
            return self.scale * self.torch.matmul(first, out)
        if self.kind == "mlp":
            out = getattr(self, f"{cache_kind}_b")[layer_index].float()
            return self.scale * self.torch.matmul(
                self.torch.nn.functional.silu(first), out
            )
        if self.kind == "gated":
            out = getattr(self, f"{cache_kind}_b")[layer_index].float()
            branch = self.torch.matmul(self.torch.nn.functional.silu(first), out)
            gate_out = getattr(self, f"{cache_kind}_gate")[layer_index].float()
            gate = self.torch.tanh(self.torch.matmul(first, gate_out))
            return self.scale * gate * branch
        b = getattr(self, f"{cache_kind}_b")[layer_index].float()
        out = getattr(self, f"{cache_kind}_out")[layer_index].float()
        second = self.torch.matmul(values.float(), b)
        return self.scale * self.torch.matmul(first * second, out)


def _residual_architecture(residual: SameLayerLowRankKVResidual) -> dict[str, Any]:
    return {
        "kind": residual.kind,
        "layers": residual.layers,
        "heads": residual.heads,
        "head_dim": residual.head_dim,
        "input_dim": residual.input_dim,
        "rank": residual.rank,
        "key_rank": residual.key_rank,
        "value_rank": residual.value_rank,
    }


def _normalized_residual_architecture(architecture: Any) -> dict[str, Any]:
    if not isinstance(architecture, dict):
        raise ValueError("residual checkpoint is missing architecture metadata")
    required = {"kind", "layers", "heads", "head_dim", "rank"}
    optional = {"input_dim", "key_rank", "value_rank"}
    if not required.issubset(architecture) or not set(architecture).issubset(
        required | optional
    ):
        raise ValueError("residual checkpoint architecture metadata is incomplete")
    normalized = dict(architecture)
    normalized.setdefault("input_dim", normalized["head_dim"])
    normalized.setdefault("key_rank", normalized["rank"])
    normalized.setdefault("value_rank", normalized["rank"])
    return normalized


def load_residual_for_inference(
    path: Path,
    *,
    torch: Any,
    device: Any,
    dtype: Any,
    base_mode: Literal["direct", "ridge"] | None = None,
    feature_mode: ResidualFeatureMode | None = None,
    mapper_digest: str | None = None,
    residual_scale: float | None = None,
) -> tuple[SameLayerLowRankKVResidual, dict[str, Any]]:
    """Load and validate a trained residual without constructing an optimizer."""

    payload = torch.load(path, map_location="cpu")
    if payload.get("format_version") not in {
        "real-kv-residual-rollout-checkpoint-v1",
        "real-kv-residual-rollout-checkpoint-v2",
        "real-kv-residual-rollout-checkpoint-v3",
        "real-kv-residual-rollout-checkpoint-v4",
        "real-kv-residual-rollout-checkpoint-v5",
    }:
        raise ValueError(
            f"unsupported checkpoint format: {payload.get('format_version')}"
        )
    architecture = payload.get("architecture")
    normalized_architecture = _normalized_residual_architecture(architecture)
    checkpoint_base = payload.get("base_mode", "direct")
    if base_mode is not None and checkpoint_base != base_mode:
        raise ValueError(
            f"checkpoint base_mode {checkpoint_base!r} does not match {base_mode!r}"
        )
    checkpoint_feature = payload.get("feature_mode", "base")
    if feature_mode is not None and checkpoint_feature != feature_mode:
        raise ValueError(
            f"checkpoint feature_mode {checkpoint_feature!r} does not match {feature_mode!r}"
        )
    checkpoint_mapper = payload.get("mapper_digest")
    if (
        mapper_digest is not None
        and checkpoint_mapper is not None
        and checkpoint_mapper != mapper_digest
    ):
        raise ValueError("checkpoint mapper_digest does not match configured mapper")
    effective_scale = (
        float(payload.get("residual_scale", 1.0))
        if residual_scale is None
        else residual_scale
    )
    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=int(architecture["layers"]),
        heads=int(architecture["heads"]),
        head_dim=int(architecture["head_dim"]),
        rank=int(architecture["rank"]),
        key_rank=int(normalized_architecture["key_rank"]),
        value_rank=int(normalized_architecture["value_rank"]),
        input_dim=int(normalized_architecture["input_dim"]),
        kind=architecture["kind"],
        scale=effective_scale,
    )
    residual.load_state_dict(payload["model"])
    residual.to(device=device, dtype=dtype)
    metadata = {
        "format_version": payload["format_version"],
        "step": int(payload["step"]),
        "base_mode": checkpoint_base,
        "feature_mode": checkpoint_feature,
        "mapper_digest": checkpoint_mapper,
        "architecture": dict(architecture),
        "residual_scale": effective_scale,
        "objective": payload.get("objective"),
        "source_teacher_pin": payload.get("source_teacher_pin"),
        "target_decoder_pin": payload.get("target_decoder_pin"),
        "native_8b_anchor_weight": payload.get("native_8b_anchor_weight"),
        "training_config": payload.get("training_config"),
    }
    return residual, metadata


def apply_residual_to_layer(
    layer: CacheLayer,
    residual: SameLayerLowRankKVResidual,
    *,
    layer_index: int,
    positions: Any,
    source_rope: RopeAdapter | None,
    target_rope: RopeAdapter | None,
    feature_layer: CacheLayer | None = None,
) -> CacheLayer:
    """Apply a same-layer residual while preserving exact zero-init identity."""

    keys = layer.keys
    values = layer.values
    key_content = keys.float() if feature_layer is None else feature_layer.keys.float()
    value_features = values if feature_layer is None else feature_layer.values
    if feature_layer is None and source_rope is not None:
        key_content = source_rope.strip_keys(key_content, positions, layer_index)
    key_delta_content = residual.delta(
        key_content, layer_index=layer_index, cache_kind="key"
    )
    if target_rope is not None:
        # Rotate only the learned delta, then add to the original post-RoPE cache.
        key_delta = target_rope.apply_keys(key_delta_content, positions, layer_index)
    else:
        key_delta = key_delta_content
    value_delta = residual.delta(
        value_features, layer_index=layer_index, cache_kind="value"
    )
    return CacheLayer(
        keys=keys + key_delta.to(keys.dtype),
        values=values + value_delta.to(values.dtype),
    )


def apply_residual(
    cache: Sequence[CacheLayer],
    residual: SameLayerLowRankKVResidual,
    *,
    positions: Any,
    source_rope: RopeAdapter | None,
    target_rope: RopeAdapter | None,
    feature_cache: Sequence[CacheLayer] | None = None,
) -> tuple[CacheLayer, ...]:
    if feature_cache is not None and len(feature_cache) != len(cache):
        raise ValueError("feature and base cache layer counts differ")
    return tuple(
        apply_residual_to_layer(
            layer,
            residual,
            layer_index=index,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
            feature_layer=(None if feature_cache is None else feature_cache[index]),
        )
        for index, layer in enumerate(cache)
    )


def oracle_forced_kl32(student_logits: Any, teacher_logits: Any) -> Any:
    """Mean oracle-forced KL for logits shaped ``[batch, steps, vocab]``."""

    import torch

    log_q = torch.log_softmax(student_logits, dim=-1)
    log_p = torch.log_softmax(teacher_logits, dim=-1)
    p = log_p.exp()
    return (
        torch.nn.functional.kl_div(log_q, p, reduction="batchmean", log_target=False)
        / student_logits.shape[1]
    )


def top1_agreement(student_logits: Any, teacher_logits: Any) -> float:
    return float(
        (student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1))
        .float()
        .mean()
        .item()
    )


def append_jsonl_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def mapper_provenance(path: Path) -> dict[str, str]:
    """Record the exact mapper file without materializing BF16 tensors as NumPy."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"mapper_path": str(path), "mapper_digest": digest.hexdigest()}


def _direct_cache(source_cache: Any, layer_count: int) -> tuple[CacheLayer, ...]:
    # Split-device execution normalizes the moved cache into CacheLayer objects.
    # Use the mapper's common adapter here rather than narrowing back to legacy
    # tuple/DynamicCache types.
    return nearest_layer_copy(source_cache, layer_count)


def _cache_to_device(cache: Any, device: Any) -> tuple[CacheLayer, ...]:
    """Move a complete KV cache to ``device`` without detaching gradients."""

    return tuple(
        CacheLayer(keys=layer.keys.to(device), values=layer.values.to(device))
        for layer in normalise_cache_layers(cache)
    )


def _device_payload(source_device: str, target_device: str) -> dict[str, str]:
    return {"source_device": source_device, "target_device": target_device}


def _residual_input_dim(
    artifact: TransferMapArtifact, feature_mode: ResidualFeatureMode
) -> int:
    if feature_mode == "mapper_source_base":
        source_counts = {len(layer.source_layers) for layer in artifact.layer_maps}
        if len(source_counts) != 1:
            raise ValueError(
                "mapper_source_base requires equal source-layer counts for all targets"
            )
        return artifact.head_dim * (source_counts.pop() + 1)
    if feature_mode in {"source_base", "aligned_source_base"}:
        return 2 * artifact.head_dim
    return artifact.head_dim


def _config_value(config: Any, name: str) -> Any:
    return getattr(config, name, None) if config is not None else None


def _assert_exact_sibling_rope_compatible(source_model: Any, target_model: Any) -> None:
    """Fail fast before using target RoPE as a safe stand-in for source RoPE."""

    source_config = getattr(source_model, "config", None)
    target_config = getattr(target_model, "config", None)
    fields = (
        "rope_theta",
        "rope_scaling",
        "max_position_embeddings",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    )
    mismatches = [
        name
        for name in fields
        if _config_value(source_config, name) != _config_value(target_config, name)
    ]
    if mismatches:
        raise ValueError(
            "source and target RoPE configs differ; refusing cross-device cache "
            f"normalization with target RoPE stand-in: {', '.join(mismatches)}"
        )


@dataclass(frozen=True, slots=True)
class _DeviceBridgedRopeAdapter:
    """Evaluate a RoPE adapter on its model device and return to the cache device.

    Width-pruned siblings can have different head dimensions, so the target model's
    RoPE is not a valid stand-in for the source RoPE.  Cache mapping still happens on
    the target device; bridge only the key rotation when the models live on separate
    devices.
    """

    rope: RopeAdapter
    rope_device: str

    def strip_keys(
        self, keys: Any, positions: Any, layer_index: int | None = None
    ) -> Any:
        return self._call("strip_keys", keys, positions, layer_index)

    def apply_keys(
        self, keys: Any, positions: Any, layer_index: int | None = None
    ) -> Any:
        return self._call("apply_keys", keys, positions, layer_index)

    def _call(
        self, method: str, keys: Any, positions: Any, layer_index: int | None
    ) -> Any:
        cache_device = keys.device
        rope_keys = keys.to(self.rope_device)
        rope_positions = positions.to(self.rope_device)
        transformed = getattr(self.rope, method)(
            rope_keys, rope_positions, layer_index=layer_index
        )
        return transformed.to(cache_device)


def _source_cache_rope_for_device(
    *,
    source_model: Any,
    target_model: Any,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    source_device: str,
    target_device: str,
) -> RopeAdapter:
    if source_device == target_device:
        return source_rope
    try:
        _assert_exact_sibling_rope_compatible(source_model, target_model)
    except ValueError:
        return _DeviceBridgedRopeAdapter(source_rope, source_device)
    return target_rope


def _base_cache(
    source_cache: Any,
    artifact: TransferMapArtifact,
    *,
    positions: Any,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    base_mode: Literal["direct", "ridge"],
) -> tuple[CacheLayer, ...]:
    if base_mode == "direct":
        return _direct_cache(source_cache, len(artifact.layer_maps))
    if base_mode == "ridge":
        return map_source_cache_to_target_cache(
            source_cache,
            artifact,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
        )
    raise ValueError(f"unknown base_mode: {base_mode}")


def _content_cache(
    cache: Sequence[CacheLayer],
    *,
    positions: Any,
    rope: RopeAdapter | None,
) -> tuple[CacheLayer, ...]:
    """Represent cache keys before RoPE and values unchanged, in float32."""

    result = []
    for layer_index, layer in enumerate(cache):
        keys = layer.keys.float()
        if rope is not None:
            keys = rope.strip_keys(keys, positions, layer_index)
        result.append(CacheLayer(keys=keys, values=layer.values.float()))
    return tuple(result)


def _normalized_depth_source_content(
    source_cache: Sequence[CacheLayer],
    target_layer_count: int,
    *,
    positions: Any,
    source_rope: RopeAdapter | None,
) -> tuple[CacheLayer, ...]:
    """Select full-depth source layers and represent keys before RoPE.

    Qwen3-32B has 64 decoder layers while Qwen3-8B has 36. Each target layer
    receives the nearest source layer at the same normalized depth, including
    both endpoints. Values are copied directly; only keys are stripped of RoPE.
    """

    layers = normalise_cache_layers(source_cache)
    if not layers:
        raise ValueError("source_cache must contain at least one layer")
    if target_layer_count <= 0:
        raise ValueError("target_layer_count must be positive")
    if target_layer_count == 1:
        source_indices = (0,)
    else:
        scale = (len(layers) - 1) / (target_layer_count - 1)
        source_indices = tuple(round(index * scale) for index in range(target_layer_count))

    result = []
    for source_index in source_indices:
        layer = layers[source_index]
        keys = layer.keys.float()
        if source_rope is not None:
            keys = source_rope.strip_keys(keys, positions, source_index)
        result.append(CacheLayer(keys=keys, values=layer.values.float()))
    return tuple(result)


def _prefix_cache(cache: Any, length: int) -> tuple[CacheLayer, ...]:
    """Take the causally unchanged prefix from a cache that may include a boundary token."""

    return tuple(
        CacheLayer(
            keys=layer.keys[:, :, :length, :],
            values=layer.values[:, :, :length, :],
        )
        for layer in normalise_cache_layers(cache)
    )


def _residual_feature_cache(
    base_cache: Sequence[CacheLayer],
    *,
    source_cache: Sequence[CacheLayer],
    target_cache: Sequence[CacheLayer] | None,
    positions: Any,
    base_mode: Literal["direct", "ridge"],
    feature_mode: ResidualFeatureMode,
    source_rope: RopeAdapter | None,
    target_rope: RopeAdapter | None,
    artifact: TransferMapArtifact | None = None,
) -> tuple[CacheLayer, ...]:
    """Build inference-time features without conflating the residual label and input.

    ``oracle_residual`` is deliberately non-deployable: it consumes the exact target
    cache and exists only as an upper-bound diagnostic. All other modes use values
    available at handoff time.
    """

    base_rope = target_rope if base_mode == "ridge" else source_rope
    base_content = _content_cache(base_cache, positions=positions, rope=base_rope)
    if feature_mode == "base":
        return base_content

    if feature_mode == "mapper_source_base":
        if artifact is None:
            raise ValueError("mapper_source_base features require the mapper artifact")
        source_layers = normalise_cache_layers(source_cache)
        layer_maps = tuple(
            sorted(artifact.layer_maps, key=lambda layer: layer.target_layer)
        )
        if len(layer_maps) != len(base_content):
            raise ValueError("mapper and base cache layer counts differ")
        mapped_features = []
        for layer_map, base in zip(layer_maps, base_content, strict=True):
            selected_keys = []
            selected_values = []
            for source_index in layer_map.source_layers:
                if source_index >= len(source_layers):
                    raise ValueError("mapper source layer index exceeds source cache depth")
                source = source_layers[source_index]
                keys = source.keys.float()
                if source_rope is not None:
                    keys = source_rope.strip_keys(keys, positions, source_index)
                selected_keys.append(keys)
                selected_values.append(source.values.float())
            mapped_features.append(
                CacheLayer(
                    keys=__import__("torch").cat((*selected_keys, base.keys), dim=-1),
                    values=__import__("torch").cat(
                        (*selected_values, base.values), dim=-1
                    ),
                )
            )
        return tuple(mapped_features)

    if feature_mode == "aligned_source_base":
        source_content = _normalized_depth_source_content(
            source_cache,
            len(base_cache),
            positions=positions,
            source_rope=source_rope,
        )
    else:
        # Preserve v1-v4 checkpoint behavior: legacy source feature modes consume
        # the first target-depth source layers rather than silently realigning them.
        source_content = _content_cache(
            source_cache[: len(base_cache)], positions=positions, rope=source_rope
        )
    if len(source_content) != len(base_content):
        raise ValueError("source and base cache layer counts differ")
    if feature_mode == "source":
        return source_content

    if feature_mode == "oracle_residual":
        if target_cache is None:
            raise ValueError("oracle_residual features require the exact target cache")
        target_content = _content_cache(
            target_cache[: len(base_cache)], positions=positions, rope=target_rope
        )
        if len(target_content) != len(base_content):
            raise ValueError("target and base cache layer counts differ")
        return tuple(
            CacheLayer(
                keys=target.keys - base.keys,
                values=target.values - base.values,
            )
            for target, base in zip(target_content, base_content, strict=True)
        )

    if feature_mode == "source_minus_base":
        return tuple(
            CacheLayer(
                keys=source.keys - base.keys,
                values=source.values - base.values,
            )
            for source, base in zip(source_content, base_content, strict=True)
        )
    if feature_mode in {"source_base", "aligned_source_base"}:
        return tuple(
            CacheLayer(
                keys=residual_cat(source.keys, base.keys),
                values=residual_cat(source.values, base.values),
            )
            for source, base in zip(source_content, base_content, strict=True)
        )
    raise ValueError(f"unknown feature_mode: {feature_mode}")


def residual_cat(left: Any, right: Any) -> Any:
    """Concatenate feature channels without importing torch at module import time."""

    return __import__("torch").cat((left, right), dim=-1)


def _apply_residual_to_base(
    cache: Sequence[CacheLayer],
    residual: SameLayerLowRankKVResidual,
    *,
    positions: Any,
    base_mode: Literal["direct", "ridge"],
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    source_cache: Sequence[CacheLayer] | None = None,
    target_cache: Sequence[CacheLayer] | None = None,
    feature_mode: ResidualFeatureMode = "base",
    artifact: TransferMapArtifact | None = None,
) -> tuple[CacheLayer, ...]:
    # Direct keys are source-model post-RoPE, so strip with source RoPE and rotate
    # the learned content-space delta into target RoPE. Ridge keys are already
    # target-model post-RoPE, so strip and reapply target RoPE. This avoids
    # double-applying target RoPE to ridge-mapped keys.
    if feature_mode == "base":
        # The generic feature builder materializes float32 content tensors for
        # every layer at once.  At 64K that transient alone is several GiB.
        # Base features are layer-local, so preserve the exact computation
        # while releasing each float32 feature as soon as its output is built.
        base_rope = target_rope if base_mode == "ridge" else source_rope
        outputs: list[CacheLayer] = []
        for layer_index, layer in enumerate(cache):
            feature_keys = layer.keys.float()
            if base_rope is not None:
                feature_keys = base_rope.strip_keys(
                    feature_keys, positions, layer_index
                )
            feature_layer = CacheLayer(
                keys=feature_keys,
                values=layer.values.float(),
            )
            outputs.append(
                apply_residual_to_layer(
                    layer,
                    residual,
                    layer_index=layer_index,
                    positions=positions,
                    source_rope=None,
                    target_rope=target_rope,
                    feature_layer=feature_layer,
                )
            )
        return tuple(outputs)

    normalized_source = cache if source_cache is None else source_cache
    features = _residual_feature_cache(
        cache,
        source_cache=normalized_source,
        target_cache=target_cache,
        positions=positions,
        base_mode=base_mode,
        feature_mode=feature_mode,
        source_rope=source_rope,
        target_rope=target_rope,
        artifact=artifact,
    )
    return apply_residual(
        cache,
        residual,
        positions=positions,
        source_rope=None,
        target_rope=target_rope,
        feature_cache=features,
    )


def save_checkpoint(
    path: Path,
    *,
    torch: Any,
    residual: SameLayerLowRankKVResidual,
    optimizer: Any,
    step: int,
    base_mode: Literal["direct", "ridge"] = "direct",
    feature_mode: ResidualFeatureMode = "base",
    mapper_path: str | None = None,
    mapper_digest: str | None = None,
    source_device: str | None = None,
    target_device: str | None = None,
    training_config: dict[str, Any] | None = None,
    objective: str | None = None,
    source_teacher_pin: str | None = None,
    target_decoder_pin: str | None = None,
    native_8b_anchor_weight: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": "real-kv-residual-rollout-checkpoint-v5",
            "step": step,
            "base_mode": base_mode,
            "feature_mode": feature_mode,
            "mapper_path": mapper_path,
            "mapper_digest": mapper_digest,
            "source_device": source_device,
            "target_device": target_device,
            "objective": objective,
            "source_teacher_pin": source_teacher_pin,
            "target_decoder_pin": target_decoder_pin,
            "native_8b_anchor_weight": native_8b_anchor_weight,
            "architecture": _residual_architecture(residual),
            "residual_scale": residual.scale,
            "training_config": training_config,
            "model": residual.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)


def load_checkpoint(
    path: Path,
    *,
    torch: Any,
    residual: SameLayerLowRankKVResidual,
    optimizer: Any,
    base_mode: Literal["direct", "ridge"] | None = None,
    feature_mode: ResidualFeatureMode | None = None,
    mapper_digest: str | None = None,
) -> int:
    payload = torch.load(path, map_location="cpu")
    if payload.get("format_version") not in {
        None,
        "real-kv-residual-rollout-checkpoint-v1",
        "real-kv-residual-rollout-checkpoint-v2",
        "real-kv-residual-rollout-checkpoint-v3",
        "real-kv-residual-rollout-checkpoint-v4",
        "real-kv-residual-rollout-checkpoint-v5",
    }:
        raise ValueError(
            f"unsupported checkpoint format: {payload.get('format_version')}"
        )
    architecture = payload.get("architecture")
    if architecture is not None:
        expected = _residual_architecture(residual)
        normalized_architecture = _normalized_residual_architecture(architecture)
        if normalized_architecture != expected:
            raise ValueError(
                f"checkpoint architecture {architecture!r} does not match {expected!r}"
            )
    if base_mode is not None and payload.get("base_mode", "direct") != base_mode:
        raise ValueError(
            f"checkpoint base_mode {payload.get('base_mode', 'direct')!r} "
            f"does not match {base_mode!r}"
        )
    if feature_mode is not None and payload.get("feature_mode", "base") != feature_mode:
        raise ValueError(
            f"checkpoint feature_mode {payload.get('feature_mode', 'base')!r} "
            f"does not match {feature_mode!r}"
        )
    if (
        mapper_digest is not None
        and payload.get("mapper_digest") is not None
        and payload.get("mapper_digest") != mapper_digest
    ):
        raise ValueError("checkpoint mapper_digest does not match configured mapper")
    residual.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    return int(payload["step"])


def average_checkpoints(
    paths: Sequence[Path], output: Path, *, torch: Any
) -> dict[str, Any]:
    """Average compatible checkpoints from one trajectory for evaluation.

    The optimizer state from the latest checkpoint is retained only so the existing
    evaluation loader can consume the artifact. Averaged checkpoints are intended for
    selection or inference, not for resuming optimization.
    """

    if not paths:
        raise ValueError("at least one checkpoint is required")
    payloads = [torch.load(path, map_location="cpu") for path in paths]
    reference = payloads[0]
    compatibility_fields = (
        "architecture",
        "base_mode",
        "feature_mode",
        "mapper_digest",
    )
    for payload in payloads[1:]:
        for field in compatibility_fields:
            if payload.get(field) != reference.get(field):
                raise ValueError(f"checkpoint {field} values do not match")
        if set(payload["model"]) != set(reference["model"]):
            raise ValueError("checkpoint model parameter names do not match")
    averaged_model = {}
    for name, value in reference["model"].items():
        values = [payload["model"][name] for payload in payloads]
        if any(candidate.shape != value.shape for candidate in values[1:]):
            raise ValueError(f"checkpoint tensor shapes do not match for {name}")
        averaged_model[name] = (
            torch.stack([candidate.float() for candidate in values])
            .mean(dim=0)
            .to(value.dtype)
        )
    result = dict(payloads[-1])
    result["model"] = averaged_model
    result["averaged_checkpoints"] = [str(path) for path in paths]
    result["resume_supported"] = False
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(result, temporary)
    os.replace(temporary, output)
    return {
        "output": str(output),
        "steps": [int(payload["step"]) for payload in payloads],
        "count": len(payloads),
        "architecture": reference.get("architecture"),
        "base_mode": reference.get("base_mode", "direct"),
        "mapper_digest": reference.get("mapper_digest"),
    }


def checkpoint_with_residual_scale(
    path: Path, output: Path, *, scale: float, torch: Any
) -> dict[str, Any]:
    """Copy a checkpoint while packaging a validation-selected residual scale."""

    if scale < 0:
        raise ValueError("scale must be non-negative")
    payload = torch.load(path, map_location="cpu")
    if "model" not in payload or "architecture" not in payload:
        raise ValueError("invalid residual checkpoint")
    payload["residual_scale"] = float(scale)
    payload["resume_supported"] = False
    payload["scaled_from"] = str(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output)
    return {
        "output": str(output),
        "source": str(path),
        "residual_scale": float(scale),
        "step": int(payload["step"]),
    }


def packaged_checkpoint_step(path: Path, *, torch: Any) -> int | None:
    """Return the step for an evaluation-only packaged checkpoint, if present.

    Final campaigns copy validation-selected checkpoints into a fresh output
    directory.  Treating that directory as a fresh training run silently discards
    the selected weights, so packaged checkpoints must be loaded even when the
    caller did not request an optimizer resume.
    """

    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu")
    if payload.get("resume_supported") is not False:
        return None
    if "step" not in payload:
        raise ValueError("packaged evaluation checkpoint is missing step metadata")
    return int(payload["step"])


def deterministic_plot(output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_path = output_dir / "metrics.jsonl"
    rows = (
        [
            json.loads(line)
            for line in metrics_path.read_text().splitlines()
            if line.strip()
        ]
        if metrics_path.is_file()
        else []
    )
    train = [
        row
        for row in rows
        if row.get("split") == "train" and isinstance(row.get("kl32"), (int, float))
    ]
    val = [row for row in rows if row.get("split") == "val"]
    if train or val:
        plt.figure(figsize=(7, 4), dpi=120)
        if train:
            plt.plot(
                [r["step"] for r in train],
                [r["kl32"] for r in train],
                label="train KL32",
            )
        if val:
            plt.plot(
                [r["step"] for r in val],
                [r["kl32"] for r in val],
                label="validation KL32",
            )
        plt.xlabel("step")
        plt.ylabel("oracle-forced KL32")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "curves.png")
        plt.close()

    summary_path = output_dir / "final_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        labels = ["Direct", "Ridge", "Rollout residual"]
        values = [
            summary["direct_kl32"],
            summary["ridge_kl32"],
            summary["residual_kl32"],
        ]
        errors = [
            summary.get("direct_kl32_se", 0.0),
            summary.get("ridge_kl32_se", 0.0),
            summary.get("residual_kl32_se", 0.0),
        ]
        plt.figure(figsize=(7, 4), dpi=120)
        bars = plt.bar(labels, values, yerr=errors, capsize=4)
        plt.axhline(
            0.05, color="black", linestyle="--", linewidth=1, label="KL32 guard"
        )
        for bar, value in zip(bars, values, strict=True):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom",
            )
        plt.ylabel("Mean oracle-forced KL32")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "final-kl32.png")
        plt.close()


def set_determinism(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def learning_rate_for_step(
    *,
    step: int,
    total_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    schedule: Literal["constant", "cosine"],
) -> float:
    """Return the deterministic learning rate for a one-based optimizer step."""

    if step <= 0 or total_steps <= 0:
        raise ValueError("step and total_steps must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if lr <= 0 or min_lr < 0 or min_lr > lr:
        raise ValueError("learning rates must satisfy 0 <= min_lr <= lr and lr > 0")
    if schedule not in {"constant", "cosine"}:
        raise ValueError("schedule must be 'constant' or 'cosine'")
    if warmup_steps and step <= warmup_steps:
        return lr * step / warmup_steps
    if schedule == "constant":
        return lr
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def _rollout_logits(
    model: Any, input_ids: Any, past_key_values: Any, rollout_steps: int
) -> Any:
    import torch

    logits: list[Any] = []
    tokens = input_ids[:, -1:]
    past = past_key_values
    for _ in range(rollout_steps):
        out = model(input_ids=tokens, past_key_values=past, use_cache=True)
        step_logits = out.logits[:, -1, :]
        logits.append(step_logits)
        tokens = step_logits.argmax(dim=-1, keepdim=True).detach()
        past = out.past_key_values
    return torch.stack(logits, dim=1)


def _assert_token_id_identity(source_tokenizer: Any, target_tokenizer: Any) -> None:
    source_vocab = source_tokenizer.get_vocab()
    target_vocab = target_tokenizer.get_vocab()
    if source_vocab != target_vocab:
        raise ValueError("source and target tokenizers must have identical token IDs")


def _validate_identical_token_ids(source_token_ids: Any, target_token_ids: Any) -> None:
    if source_token_ids.shape != target_token_ids.shape or not source_token_ids.equal(
        target_token_ids.to(source_token_ids.device)
    ):
        raise ValueError("source and target token IDs must be identical")


def source_teacher_objective_loss(
    *,
    candidate_logits: Any,
    source_teacher_logits: Any,
    native_8b_logits: Any,
    native_8b_anchor_weight: float,
) -> tuple[Any, dict[str, float]]:
    if native_8b_anchor_weight < 0:
        raise ValueError("native_8b_anchor_weight must be non-negative")
    source_kl = oracle_forced_kl32(candidate_logits, source_teacher_logits.detach())
    native_anchor_kl = oracle_forced_kl32(candidate_logits, native_8b_logits.detach())
    loss = source_kl + native_8b_anchor_weight * native_anchor_kl
    return loss, {
        "source_teacher_kl": float(source_kl.detach().cpu()),
        "native_8b_anchor_kl": float(native_anchor_kl.detach().cpu()),
        "loss": float(loss.detach().cpu()),
    }


def _default_output_dir() -> Path:
    return Path("results") / "real-kv-residual-rollout"


def run(args: RolloutResidualConfig) -> EvalSummary | SelectionSummary:
    """Run the real experiment. Heavy dependencies are imported only here."""

    import torch

    set_determinism(args.seed)
    cfg = load_config(args.config)
    runtime = cfg.runtime
    if runtime is None:
        raise ValueError("config must include runtime for real rollout training")
    device = args.device or runtime.device
    source_device = args.source_device or device
    target_device = args.target_device or device
    devices = _device_payload(source_device, target_device)
    dtype_name = args.dtype or runtime.dtype
    local_files_only = (
        runtime.local_files_only
        if args.local_files_only is None
        else args.local_files_only
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        output_dir / "progress.json",
        {"status": "loading", "config": asdict(args), **devices},
    )

    source = load_pinned_checkpoint(
        _model_pin(cfg.source),
        torch_dtype=dtype_name,
        device_map={"": source_device},
        local_files_only=local_files_only,
    )
    target = load_pinned_checkpoint(
        _model_pin(cfg.target),
        torch_dtype=dtype_name,
        device_map={"": target_device},
        local_files_only=local_files_only,
    )
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    _assert_token_id_identity(source.tokenizer, target.tokenizer)
    artifact_dtype = (
        torch.bfloat16 if dtype_name in {"bfloat16", "bf16"} else torch.float32
    )
    artifact = load_mapper_artifact(
        args.mapper, device=target_device, dtype=artifact_dtype
    )
    provenance = mapper_provenance(args.mapper)
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    source_cache_rope = _source_cache_rope_for_device(
        source_model=source.model,
        target_model=target.model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=source_device,
        target_device=target_device,
    )

    samples = _load_token_samples(
        cfg,
        target.tokenizer,
        args.train_samples + args.val_samples,
        args.max_seq_len,
        sample_offset=args.sample_offset,
    )
    train_samples = samples[: args.train_samples]
    val_samples = samples[args.train_samples : args.train_samples + args.val_samples]
    final_samples = (
        _load_final_wikitext_samples(
            cfg,
            target.tokenizer,
            count=args.final_samples,
            chunk_offset=args.final_chunk_offset,
        )
        if args.final_samples
        else []
    )
    write_json_atomic(
        output_dir / "sample_manifest.json",
        {
            "schema_version": "kv-transfer-residual-samples/v1",
            "train": [_tensor_sha256(sample) for sample in train_samples],
            "validation": [_tensor_sha256(sample) for sample in val_samples],
            "sample_offset": args.sample_offset,
            "final": [
                {"sample_id": sample_id, "sha256": _tensor_sha256(sample)}
                for sample_id, sample in final_samples
            ],
            "final_chunk_offset": args.final_chunk_offset,
            "base_mode": args.base_mode,
            "feature_mode": args.feature_mode,
            **devices,
            **provenance,
        },
    )
    first_layer = artifact.layer_maps[0]
    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=len(artifact.layer_maps),
        heads=first_layer.kv_heads,
        head_dim=artifact.head_dim,
        rank=args.rank,
        key_rank=args.key_rank,
        value_rank=args.value_rank,
        input_dim=_residual_input_dim(artifact, args.feature_mode),
        kind=args.residual_kind,
        scale=args.residual_scale,
    ).to(device=target_device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        residual.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    training_config = {
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_schedule": args.lr_schedule,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "kv_warmup_steps": args.kv_warmup_steps,
        "weight_decay": args.weight_decay,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "rollout_steps": args.rollout_steps,
        "feature_mode": args.feature_mode,
        "source_layer_selection": (
            "mapper"
            if args.feature_mode == "mapper_source_base"
            else "normalized_depth"
            if args.feature_mode == "aligned_source_base"
            else "legacy_first_n"
        ),
        "source_layers_per_target": (
            [list(layer.source_layers) for layer in artifact.layer_maps]
            if args.feature_mode == "mapper_source_base"
            else None
        ),
        "key_rank": residual.key_rank,
        "value_rank": residual.value_rank,
        "seed": args.seed,
        "objective": args.objective,
        "native_8b_anchor_weight": args.native_8b_anchor_weight,
    }
    checkpoint_path = args.checkpoint or (output_dir / "checkpoint.pt")
    start_step = 0
    if args.eval_only and not checkpoint_path.is_file():
        raise ValueError(f"evaluation checkpoint does not exist: {checkpoint_path}")
    packaged_step = (
        packaged_checkpoint_step(checkpoint_path, torch=torch)
        if args.final_samples and not args.resume and not args.eval_only
        else None
    )
    if packaged_step is not None and packaged_step != args.steps:
        raise ValueError(
            "packaged evaluation checkpoint step "
            f"{packaged_step} does not match --steps {args.steps}"
        )
    if (
        args.resume or args.eval_only or packaged_step is not None
    ) and checkpoint_path.exists():
        start_step = load_checkpoint(
            checkpoint_path,
            torch=torch,
            residual=residual,
            optimizer=optimizer,
            base_mode=args.base_mode,
            feature_mode=args.feature_mode,
            mapper_digest=provenance["mapper_digest"],
        )
        # CLI values intentionally override checkpoint hyperparameters so a selected
        # candidate can be resumed with a lower learning rate for refinement.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = args.lr
            parameter_group["weight_decay"] = args.weight_decay

    if args.eval_only:
        residual.scale = 0.0
        ridge_rows = _evaluate_residual_rows(
            source.model,
            target.model,
            artifact,
            residual,
            source_cache_rope,
            target_rope,
            val_samples,
            args.rollout_steps,
            source_device=source_device,
            target_device=target_device,
            base_mode=args.base_mode,
            feature_mode=args.feature_mode,
            objective=args.objective,
            native_8b_anchor_weight=args.native_8b_anchor_weight,
        )
        scales = args.residual_scales or (args.residual_scale,)
        scale_results = []
        for scale in scales:
            residual.scale = float(scale)
            validation_rows = (
                ridge_rows
                if scale == 0.0
                else _evaluate_residual_rows(
                    source.model,
                    target.model,
                    artifact,
                    residual,
                    source_cache_rope,
                    target_rope,
                    val_samples,
                    args.rollout_steps,
                    source_device=source_device,
                    target_device=target_device,
                    base_mode=args.base_mode,
                    feature_mode=args.feature_mode,
                    objective=args.objective,
                    native_8b_anchor_weight=args.native_8b_anchor_weight,
                )
            )
            deltas = [
                residual_row[0] - ridge_row[0]
                for residual_row, ridge_row in zip(
                    validation_rows, ridge_rows, strict=True
                )
            ]
            source_teacher_deltas = [
                residual_row[2]["source_teacher_kl"]
                - ridge_row[2]["source_teacher_kl"]
                for residual_row, ridge_row in zip(
                    validation_rows, ridge_rows, strict=True
                )
                if "source_teacher_kl" in residual_row[2]
                and "source_teacher_kl" in ridge_row[2]
            ]
            selection_deltas = source_teacher_deltas or deltas
            sample_rows = [
                {
                    "sample_sha256": _tensor_sha256(sample),
                    "ridge_kl32": ridge_row[0],
                    "residual_kl32": residual_row[0],
                    "delta_kl32": residual_row[0] - ridge_row[0],
                    "ridge_top1": ridge_row[1],
                    "residual_top1": residual_row[1],
                    "residual_scale": scale,
                    "rollout_objective": args.objective,
                    **{
                        f"ridge_{name}": value for name, value in ridge_row[2].items()
                    },
                    **residual_row[2],
                }
                for sample, residual_row, ridge_row in zip(
                    val_samples, validation_rows, ridge_rows, strict=True
                )
            ]
            losses = [row[0] for row in validation_rows]
            source_teacher_losses = [
                row[2]["source_teacher_kl"]
                for row in validation_rows
                if "source_teacher_kl" in row[2]
            ]
            native_anchor_losses = [
                row[2]["native_8b_anchor_kl"]
                for row in validation_rows
                if "native_8b_anchor_kl" in row[2]
            ]
            scale_results.append(
                {
                    "residual_scale": float(scale),
                    "validation_kl32": sum(losses) / len(losses),
                    "validation_kl32_se": _standard_error(losses),
                    "validation_ridge_kl32": sum(row[0] for row in ridge_rows)
                    / len(ridge_rows),
                    "validation_delta_kl32": sum(deltas) / len(deltas),
                    "validation_delta_kl32_se": _standard_error(deltas),
                    "validation_top1": sum(row[1] for row in validation_rows)
                    / len(validation_rows),
                    "rollout_objective": args.objective,
                    "native_8b_anchor_weight": args.native_8b_anchor_weight,
                    "validation_source_teacher_kl": (
                        sum(source_teacher_losses) / len(source_teacher_losses)
                        if source_teacher_losses
                        else None
                    ),
                    "validation_native_8b_anchor_kl": (
                        sum(native_anchor_losses) / len(native_anchor_losses)
                        if native_anchor_losses
                        else None
                    ),
                    "validation_source_teacher_delta_kl": (
                        sum(source_teacher_deltas) / len(source_teacher_deltas)
                        if source_teacher_deltas
                        else None
                    ),
                    "validation_source_teacher_delta_kl_se": (
                        _standard_error(source_teacher_deltas)
                        if source_teacher_deltas
                        else None
                    ),
                    "residual_better_samples": sum(
                        delta < 0 for delta in selection_deltas
                    ),
                    "ridge_better_samples": sum(delta > 0 for delta in selection_deltas),
                    "ties": sum(delta == 0 for delta in selection_deltas),
                    "samples": sample_rows,
                }
            )
        selection_metric = (
            "validation_source_teacher_kl"
            if args.objective == "source_32b_teacher_kl"
            else "validation_kl32"
        )
        scale_results.sort(key=lambda row: (row[selection_metric], row["residual_scale"]))
        selected = scale_results[0]
        write_json_atomic(output_dir / "validation_scale_sweep.json", scale_results)
        write_json_atomic(output_dir / "validation_samples.json", selected["samples"])
        selection = SelectionSummary(
            base_mode=args.base_mode,
            feature_mode=args.feature_mode,
            mapper_path=provenance["mapper_path"],
            mapper_digest=provenance["mapper_digest"],
            residual_kind=args.residual_kind,
            rank=args.rank,
            step=start_step,
            **devices,
            **{key: value for key, value in selected.items() if key != "samples"},
        )
        write_json_atomic(output_dir / "selection_summary.json", asdict(selection))
        write_json_atomic(
            output_dir / "progress.json",
            {
                "status": "complete",
                "step": start_step,
                **devices,
                "summary": asdict(selection),
            },
        )
        return selection

    last_validation: tuple[int, float, float, dict[str, float]] | None = None
    for step in range(start_step, args.steps):
        if args.kv_warmup_steps and step == args.kv_warmup_steps:
            optimizer = torch.optim.AdamW(
                residual.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
        current_lr = learning_rate_for_step(
            step=step + 1,
            total_steps=args.steps,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            schedule=args.lr_schedule,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_lr
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        agreements: list[float] = []
        component_rows: list[dict[str, float]] = []
        objective = "kv_mse" if step < args.kv_warmup_steps else "rollout_kl32"
        for micro_step in range(args.batch_size):
            sample_index = (step * args.batch_size + micro_step) % len(train_samples)
            sample = train_samples[sample_index]
            if objective == "kv_mse":
                loss = _kv_reconstruction_loss_for_sample(
                    source.model,
                    target.model,
                    artifact,
                    residual,
                    source_cache_rope,
                    target_rope,
                    sample,
                    source_device=source_device,
                    target_device=target_device,
                    base_mode=args.base_mode,
                    feature_mode=args.feature_mode,
                )
                top1 = float("nan")
                components = {}
            else:
                loss, top1, components = _loss_for_sample(
                    source.model,
                    target.model,
                    artifact,
                    residual,
                    source_cache_rope,
                    target_rope,
                    sample,
                    args.rollout_steps,
                    source_device=source_device,
                    target_device=target_device,
                    base_mode=args.base_mode,
                    feature_mode=args.feature_mode,
                    objective=args.objective,
                    native_8b_anchor_weight=args.native_8b_anchor_weight,
                )
            (loss / args.batch_size).backward()
            losses.append(float(loss.item()))
            agreements.append(float(top1))
            component_rows.append(components)
        torch.nn.utils.clip_grad_norm_(list(residual.parameters()), 1.0)
        optimizer.step()
        append_jsonl_atomic(
            output_dir / "metrics.jsonl",
            {
                "split": "train",
                "step": step + 1,
                "kl32": (
                    sum(losses) / len(losses) if objective == "rollout_kl32" else None
                ),
                "kv_mse": (
                    sum(losses) / len(losses) if objective == "kv_mse" else None
                ),
                "top1": (
                    sum(agreements) / len(agreements)
                    if objective == "rollout_kl32"
                    else None
                ),
                "base_mode": args.base_mode,
                "feature_mode": args.feature_mode,
                "batch_size": args.batch_size,
                "lr": current_lr,
                "objective": objective,
                "rollout_objective": args.objective,
                "native_8b_anchor_weight": args.native_8b_anchor_weight,
                "source_teacher_kl": (
                    sum(row["source_teacher_kl"] for row in component_rows)
                    / len(component_rows)
                    if component_rows and all("source_teacher_kl" in row for row in component_rows)
                    else None
                ),
                "native_8b_anchor_kl": (
                    sum(row["native_8b_anchor_kl"] for row in component_rows)
                    / len(component_rows)
                    if component_rows
                    and all("native_8b_anchor_kl" in row for row in component_rows)
                    else None
                ),
            },
        )
        if (step + 1) % args.eval_every == 0:
            kl, acc, validation_components = _evaluate_residual(
                source.model,
                target.model,
                artifact,
                residual,
                source_cache_rope,
                target_rope,
                val_samples,
                args.rollout_steps,
                source_device=source_device,
                target_device=target_device,
                base_mode=args.base_mode,
                feature_mode=args.feature_mode,
                objective=args.objective,
                native_8b_anchor_weight=args.native_8b_anchor_weight,
            )
            append_jsonl_atomic(
                output_dir / "metrics.jsonl",
                {
                    "split": "val",
                    "step": step + 1,
                    "kl32": kl,
                    "top1": acc,
                    "base_mode": args.base_mode,
                    "feature_mode": args.feature_mode,
                    "residual_scale": args.residual_scale,
                    "objective": args.objective,
                    "native_8b_anchor_weight": args.native_8b_anchor_weight,
                    **validation_components,
                },
            )
            last_validation = (step + 1, kl, acc, validation_components)
        if (step + 1) % args.save_every == 0:
            save_checkpoint(
                checkpoint_path,
                torch=torch,
                residual=residual,
                optimizer=optimizer,
                step=step + 1,
                base_mode=args.base_mode,
                feature_mode=args.feature_mode,
                training_config=training_config,
                **devices,
                **provenance,
                objective=args.objective,
                source_teacher_pin=f"{cfg.source.model_id}@{cfg.source.revision}",
                target_decoder_pin=f"{cfg.target.model_id}@{cfg.target.revision}",
                native_8b_anchor_weight=args.native_8b_anchor_weight,
            )
            save_checkpoint(
                output_dir / f"checkpoint-step-{step + 1:05d}.pt",
                torch=torch,
                residual=residual,
                optimizer=optimizer,
                step=step + 1,
                base_mode=args.base_mode,
                feature_mode=args.feature_mode,
                training_config=training_config,
                **devices,
                **provenance,
                objective=args.objective,
                source_teacher_pin=f"{cfg.source.model_id}@{cfg.source.revision}",
                target_decoder_pin=f"{cfg.target.model_id}@{cfg.target.revision}",
                native_8b_anchor_weight=args.native_8b_anchor_weight,
            )
        write_json_atomic(
            output_dir / "progress.json",
            {
                "status": "running",
                "step": step + 1,
                "total_steps": args.steps,
                "base_mode": args.base_mode,
                "feature_mode": args.feature_mode,
                **devices,
                **provenance,
                "objective": args.objective,
                "native_8b_anchor_weight": args.native_8b_anchor_weight,
            },
        )

    save_checkpoint(
        checkpoint_path,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=args.steps,
        base_mode=args.base_mode,
        feature_mode=args.feature_mode,
        training_config=training_config,
        **devices,
        **provenance,
        objective=args.objective,
        source_teacher_pin=f"{cfg.source.model_id}@{cfg.source.revision}",
        target_decoder_pin=f"{cfg.target.model_id}@{cfg.target.revision}",
        native_8b_anchor_weight=args.native_8b_anchor_weight,
    )
    if not final_samples:
        if last_validation is not None and last_validation[0] == args.steps:
            _, validation_kl, validation_top1, validation_components = last_validation
        else:
            validation_kl, validation_top1, validation_components = _evaluate_residual(
                source.model,
                target.model,
                artifact,
                residual,
                source_cache_rope,
                target_rope,
                val_samples,
                args.rollout_steps,
                source_device=source_device,
                target_device=target_device,
                base_mode=args.base_mode,
                feature_mode=args.feature_mode,
                objective=args.objective,
                native_8b_anchor_weight=args.native_8b_anchor_weight,
            )
        selection = SelectionSummary(
            base_mode=args.base_mode,
            feature_mode=args.feature_mode,
            mapper_path=provenance["mapper_path"],
            mapper_digest=provenance["mapper_digest"],
            residual_kind=args.residual_kind,
            rank=args.rank,
            step=args.steps,
            source_device=devices["source_device"],
            target_device=devices["target_device"],
            residual_scale=args.residual_scale,
            validation_kl32=validation_kl,
            validation_top1=validation_top1,
            rollout_objective=args.objective,
            native_8b_anchor_weight=args.native_8b_anchor_weight,
            validation_source_teacher_kl=validation_components.get("source_teacher_kl"),
            validation_native_8b_anchor_kl=validation_components.get(
                "native_8b_anchor_kl"
            ),
        )
        write_json_atomic(output_dir / "selection_summary.json", asdict(selection))
        deterministic_plot(output_dir)
        write_json_atomic(
            output_dir / "progress.json",
            {
                "status": "complete",
                "step": args.steps,
                **devices,
                "summary": asdict(selection),
            },
        )
        return selection

    summary, final_rows = _final_eval(
        source.model,
        target.model,
        artifact,
        residual,
        source_cache_rope,
        target_rope,
        final_samples,
        args.rollout_steps,
        source_device=source_device,
        target_device=target_device,
        residual_kind=args.residual_kind,
        rank=args.rank,
        residual_scale=args.residual_scale,
        base_mode=args.base_mode,
        feature_mode=args.feature_mode,
        mapper_path=provenance["mapper_path"],
        mapper_digest=provenance["mapper_digest"],
        objective=args.objective,
        native_8b_anchor_weight=args.native_8b_anchor_weight,
    )
    write_json_atomic(output_dir / "final_summary.json", asdict(summary))
    write_json_atomic(output_dir / "final_samples.json", final_rows)
    deterministic_plot(output_dir)
    write_json_atomic(
        output_dir / "progress.json",
        {
            "status": "complete",
            "step": args.steps,
            **devices,
            "summary": asdict(summary),
        },
    )
    return summary


def _kv_reconstruction_loss_for_sample(
    source_model: Any,
    target_model: Any,
    artifact: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    input_ids: Any,
    *,
    source_device: str,
    target_device: str,
    base_mode: Literal["direct", "ridge"] = "direct",
    feature_mode: ResidualFeatureMode = "base",
) -> Any:
    """Teacher-forced KV MSE used only to warm-start the rollout residual."""

    prefix = input_ids[:, :-1].to(source_device)
    target_prefix = prefix.to(target_device)
    with residual.torch.no_grad():
        src = source_model(input_ids=prefix, use_cache=True)
        source_cache = _cache_to_device(src.past_key_values, target_device)
        target = target_model(input_ids=target_prefix, use_cache=True)
        target_cache = normalise_cache_layers(target.past_key_values)
        positions = residual.torch.arange(prefix.shape[1], device=target_device)
        base = _base_cache(
            source_cache,
            artifact,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
            base_mode=base_mode,
        )
    candidate = _apply_residual_to_base(
        base,
        residual,
        positions=positions,
        base_mode=base_mode,
        source_rope=source_rope,
        target_rope=target_rope,
        source_cache=source_cache,
        target_cache=target_cache,
        feature_mode=feature_mode,
        artifact=artifact,
    )
    if len(candidate) != len(target_cache):
        raise ValueError("candidate and target cache layer counts differ")
    losses = []
    for candidate_layer, target_layer in zip(candidate, target_cache, strict=True):
        losses.extend(
            (
                residual.torch.nn.functional.mse_loss(
                    candidate_layer.keys.float(), target_layer.keys.detach().float()
                ),
                residual.torch.nn.functional.mse_loss(
                    candidate_layer.values.float(), target_layer.values.detach().float()
                ),
            )
        )
    return residual.torch.stack(losses).mean()


def _loss_for_sample(
    source_model: Any,
    target_model: Any,
    artifact: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    input_ids: Any,
    rollout_steps: int,
    *,
    source_device: str,
    target_device: str,
    base_mode: Literal["direct", "ridge"] = "direct",
    feature_mode: ResidualFeatureMode = "base",
    objective: RolloutObjective = "native_8b_kl",
    native_8b_anchor_weight: float = 0.0,
) -> tuple[Any, float, dict[str, float]]:
    prefix = input_ids[:, :-1].to(source_device)
    target_input = input_ids.to(target_device)
    source_input = input_ids.to(source_device)
    _validate_identical_token_ids(source_input, target_input)
    boundary = target_input[:, -1:]
    with residual.torch.no_grad():
        src = source_model(input_ids=prefix, use_cache=True)
        source_cache = _cache_to_device(src.past_key_values, target_device)
        oracle_prefill = target_model(input_ids=target_input, use_cache=True)
        source_prefill = None
        if objective == "source_32b_teacher_kl":
            source_prefill = source_model(input_ids=source_input, use_cache=True)
        target_prefix_cache = _prefix_cache(
            oracle_prefill.past_key_values, prefix.shape[1]
        )
        positions = residual.torch.arange(prefix.shape[1], device=target_device)
        base = _base_cache(
            source_cache,
            artifact,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
            base_mode=base_mode,
        )
    candidate_cache = _apply_residual_to_base(
        base,
        residual,
        positions=positions,
        base_mode=base_mode,
        source_rope=source_rope,
        target_rope=target_rope,
        source_cache=source_cache,
        target_cache=target_prefix_cache,
        feature_mode=feature_mode,
        artifact=artifact,
    )
    if objective == "source_32b_teacher_kl":
        assert source_prefill is not None
        source_logits, candidate_logits, native_logits = _source_teacher_forced_logits(
            source_model=source_model,
            target_model=target_model,
            source_oracle_next=source_prefill.logits[:, -1, :],
            source_oracle_cache=source_prefill.past_key_values,
            native_oracle_next=oracle_prefill.logits[:, -1, :],
            native_oracle_cache=oracle_prefill.past_key_values,
            candidate_cache=candidate_cache,
            boundary_source=source_input[:, -1:],
            boundary_target=boundary,
            steps=rollout_steps,
        )
        loss, metrics = source_teacher_objective_loss(
            candidate_logits=candidate_logits,
            source_teacher_logits=source_logits,
            native_8b_logits=native_logits,
            native_8b_anchor_weight=native_8b_anchor_weight,
        )
        return loss, top1_agreement(candidate_logits, source_logits), metrics
    oracle_logits, candidate_logits = _oracle_forced_candidate_logits(
        target_model,
        oracle_prefill.logits[:, -1, :],
        oracle_prefill.past_key_values,
        candidate_cache,
        boundary,
        steps=rollout_steps,
    )
    loss = oracle_forced_kl32(candidate_logits, oracle_logits.detach())
    return (
        loss,
        top1_agreement(candidate_logits, oracle_logits),
        {"native_8b_kl": float(loss.detach().cpu()), "loss": float(loss.detach().cpu())},
    )


def _oracle_forced_candidate_logits(
    model: Any,
    oracle_next: Any,
    oracle_cache: Any,
    candidate_cache: Sequence[CacheLayer],
    boundary: Any,
    *,
    steps: int,
) -> tuple[Any, Any]:
    torch = __import__("torch")
    oracle_dynamic = create_dynamic_cache(to_legacy_cache(oracle_cache))
    candidate_dynamic = create_dynamic_cache(
        tuple((layer.keys, layer.values) for layer in candidate_cache)
    )
    position = int(to_legacy_cache(oracle_cache)[0][0].shape[2]) - 1
    cache_position = torch.tensor([position], device=boundary.device, dtype=torch.long)
    candidate_out = model(
        input_ids=boundary,
        past_key_values=candidate_dynamic,
        cache_position=cache_position,
        position_ids=cache_position.unsqueeze(0),
        use_cache=True,
    )
    ref_next = oracle_next
    cand_next = candidate_out.logits[:, -1, :]
    oracle_dynamic = create_dynamic_cache(to_legacy_cache(oracle_cache))
    candidate_dynamic = candidate_out.past_key_values
    ref_logits = []
    cand_logits = []
    for offset in range(steps):
        ref_logits.append(ref_next.detach())
        cand_logits.append(cand_next)
        if offset == steps - 1:
            break
        token = torch.argmax(ref_next, dim=-1, keepdim=True)
        next_position = position + offset + 1
        cache_position = torch.tensor(
            [next_position], device=boundary.device, dtype=torch.long
        )
        with torch.no_grad():
            ref_out = model(
                input_ids=token,
                past_key_values=oracle_dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        cand_out = model(
            input_ids=token,
            past_key_values=candidate_dynamic,
            cache_position=cache_position,
            position_ids=cache_position.unsqueeze(0),
            use_cache=True,
        )
        oracle_dynamic = ref_out.past_key_values
        candidate_dynamic = cand_out.past_key_values
        ref_next = ref_out.logits[:, -1, :]
        cand_next = cand_out.logits[:, -1, :]
    return torch.stack(ref_logits, dim=1), torch.stack(cand_logits, dim=1)


def _source_teacher_forced_logits(
    *,
    source_model: Any,
    target_model: Any,
    source_oracle_next: Any,
    source_oracle_cache: Any,
    native_oracle_next: Any,
    native_oracle_cache: Any,
    candidate_cache: Sequence[CacheLayer],
    boundary_source: Any,
    boundary_target: Any,
    steps: int,
) -> tuple[Any, Any, Any]:
    torch = __import__("torch")
    source_dynamic = create_dynamic_cache(to_legacy_cache(source_oracle_cache))
    native_dynamic = create_dynamic_cache(to_legacy_cache(native_oracle_cache))
    candidate_dynamic = create_dynamic_cache(
        tuple((layer.keys, layer.values) for layer in candidate_cache)
    )
    source_position = int(to_legacy_cache(source_oracle_cache)[0][0].shape[2]) - 1
    target_position = int(to_legacy_cache(native_oracle_cache)[0][0].shape[2]) - 1
    source_cache_position = torch.tensor([source_position], device=boundary_source.device, dtype=torch.long)
    target_cache_position = torch.tensor([target_position], device=boundary_target.device, dtype=torch.long)
    candidate_out = target_model(
        input_ids=boundary_target,
        past_key_values=candidate_dynamic,
        cache_position=target_cache_position,
        position_ids=target_cache_position.unsqueeze(0),
        use_cache=True,
    )
    src_next = source_oracle_next
    native_next = native_oracle_next
    cand_next = candidate_out.logits[:, -1, :]
    candidate_dynamic = candidate_out.past_key_values
    src_logits = []
    native_logits = []
    cand_logits = []
    for offset in range(steps):
        src_logits.append(src_next.detach().to(boundary_target.device))
        native_logits.append(native_next.detach())
        cand_logits.append(cand_next)
        if offset == steps - 1:
            break
        token_source = torch.argmax(src_next, dim=-1, keepdim=True)
        token_target = token_source.to(boundary_target.device)
        next_source_position = source_position + offset + 1
        next_target_position = target_position + offset + 1
        source_cache_position = torch.tensor([next_source_position], device=boundary_source.device, dtype=torch.long)
        target_cache_position = torch.tensor([next_target_position], device=boundary_target.device, dtype=torch.long)
        with torch.no_grad():
            src_out = source_model(input_ids=token_source, past_key_values=source_dynamic, cache_position=source_cache_position, position_ids=source_cache_position.unsqueeze(0), use_cache=True)
            native_out = target_model(input_ids=token_target, past_key_values=native_dynamic, cache_position=target_cache_position, position_ids=target_cache_position.unsqueeze(0), use_cache=True)
        cand_out = target_model(input_ids=token_target, past_key_values=candidate_dynamic, cache_position=target_cache_position, position_ids=target_cache_position.unsqueeze(0), use_cache=True)
        source_dynamic = src_out.past_key_values
        native_dynamic = native_out.past_key_values
        candidate_dynamic = cand_out.past_key_values
        src_next = src_out.logits[:, -1, :]
        native_next = native_out.logits[:, -1, :]
        cand_next = cand_out.logits[:, -1, :]
    return torch.stack(src_logits, dim=1), torch.stack(cand_logits, dim=1), torch.stack(native_logits, dim=1)


def _evaluate_residual(
    source_model: Any,
    target_model: Any,
    artifact: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    samples: Sequence[Any],
    rollout_steps: int,
    *,
    source_device: str,
    target_device: str,
    base_mode: Literal["direct", "ridge"] = "direct",
    feature_mode: ResidualFeatureMode = "base",
    objective: RolloutObjective = "native_8b_kl",
    native_8b_anchor_weight: float = 0.0,
) -> tuple[float, float, dict[str, float]]:
    rows = _evaluate_residual_rows(
        source_model,
        target_model,
        artifact,
        residual,
        source_rope,
        target_rope,
        samples,
        rollout_steps,
        source_device=source_device,
        target_device=target_device,
        base_mode=base_mode,
        feature_mode=feature_mode,
        objective=objective,
        native_8b_anchor_weight=native_8b_anchor_weight,
    )
    component_keys = set.intersection(*(set(row[2]) for row in rows))
    components = {
        key: sum(row[2][key] for row in rows) / len(rows)
        for key in sorted(component_keys)
    }
    return (
        sum(row[0] for row in rows) / len(rows),
        sum(row[1] for row in rows) / len(rows),
        components,
    )


def _evaluate_residual_rows(
    source_model: Any,
    target_model: Any,
    artifact: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    samples: Sequence[Any],
    rollout_steps: int,
    *,
    source_device: str,
    target_device: str,
    base_mode: Literal["direct", "ridge"] = "direct",
    feature_mode: ResidualFeatureMode = "base",
    objective: RolloutObjective = "native_8b_kl",
    native_8b_anchor_weight: float = 0.0,
) -> list[tuple[float, float, dict[str, float]]]:
    if not samples:
        raise ValueError("evaluation requires at least one sample")
    vals: list[tuple[float, float, dict[str, float]]] = []
    with residual.torch.no_grad():
        for sample in samples:
            loss, agreement, components = _loss_for_sample(
                source_model,
                target_model,
                artifact,
                residual,
                source_rope,
                target_rope,
                sample,
                rollout_steps,
                source_device=source_device,
                target_device=target_device,
                base_mode=base_mode,
                feature_mode=feature_mode,
                objective=objective,
                native_8b_anchor_weight=native_8b_anchor_weight,
            )
            vals.append((float(loss.item()), float(agreement), components))
    return vals


def _standard_error(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    average = sum(values) / len(values)
    variance = sum((value - average) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def _final_eval(
    source_model: Any,
    target_model: Any,
    artifact: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    samples: Sequence[tuple[str, Any]],
    rollout_steps: int,
    *,
    source_device: str,
    target_device: str,
    residual_kind: str,
    rank: int,
    residual_scale: float,
    base_mode: Literal["direct", "ridge"],
    feature_mode: ResidualFeatureMode,
    mapper_path: str,
    mapper_digest: str,
    objective: RolloutObjective = "native_8b_kl",
    native_8b_anchor_weight: float = 0.0,
) -> tuple[EvalSummary, list[dict[str, Any]]]:
    # Direct injection copies same-index source KV into target because this experiment
    # is restricted to frozen Qwen pairs with matching KV head geometry.
    if not samples:
        raise ValueError("final evaluation requires at least one sample")
    rows: list[dict[str, Any]] = []
    for sample_id, sample in samples:
        row: dict[str, Any] = {"sample_id": sample_id}
        for variant in ("direct", "ridge", "residual"):
            loss, agreement, components = _variant_loss(
                source_model,
                target_model,
                artifact,
                residual,
                source_rope,
                target_rope,
                sample,
                rollout_steps,
                variant,
                source_device=source_device,
                target_device=target_device,
                base_mode=base_mode,
                feature_mode=feature_mode,
                objective=objective,
                native_8b_anchor_weight=native_8b_anchor_weight,
            )
            row[f"{variant}_kl32"] = float(loss.item())
            row[f"{variant}_top1"] = float(agreement)
            for name, value in components.items():
                row[f"{variant}_{name}"] = value
        rows.append(row)

    def mean(name: str) -> float:
        return sum(float(row[name]) for row in rows) / len(rows)

    def se(name: str) -> float:
        values = [float(row[name]) for row in rows]
        if len(values) < 2:
            return 0.0
        average = sum(values) / len(values)
        variance = sum((value - average) ** 2 for value in values) / (len(values) - 1)
        return math.sqrt(variance / len(values))

    def mean_optional(name: str) -> float | None:
        return mean(name) if all(name in row for row in rows) else None

    direct_kl = mean("direct_kl32")
    ridge_kl = mean("ridge_kl32")
    residual_kl = mean("residual_kl32")

    def recovery(candidate: float) -> float | None:
        return None if direct_kl <= 0 else (direct_kl - candidate) / direct_kl

    summary = EvalSummary(
        base_mode=base_mode,
        feature_mode=feature_mode,
        mapper_path=mapper_path,
        mapper_digest=mapper_digest,
        residual_kind=residual_kind,
        rank=rank,
        residual_scale=residual_scale,
        source_device=source_device,
        target_device=target_device,
        direct_kl32=direct_kl,
        ridge_kl32=ridge_kl,
        residual_kl32=residual_kl,
        direct_top1=mean("direct_top1"),
        ridge_top1=mean("ridge_top1"),
        residual_top1=mean("residual_top1"),
        direct_kl32_se=se("direct_kl32"),
        ridge_kl32_se=se("ridge_kl32"),
        residual_kl32_se=se("residual_kl32"),
        ridge_gap_recovery=recovery(ridge_kl),
        residual_gap_recovery=recovery(residual_kl),
        rollout_objective=objective,
        native_8b_anchor_weight=native_8b_anchor_weight,
        direct_source_teacher_kl=mean_optional("direct_source_teacher_kl"),
        ridge_source_teacher_kl=mean_optional("ridge_source_teacher_kl"),
        residual_source_teacher_kl=mean_optional("residual_source_teacher_kl"),
        direct_native_8b_anchor_kl=mean_optional("direct_native_8b_anchor_kl"),
        ridge_native_8b_anchor_kl=mean_optional("ridge_native_8b_anchor_kl"),
        residual_native_8b_anchor_kl=mean_optional("residual_native_8b_anchor_kl"),
    )
    return summary, rows


def _variant_loss(
    source_model: Any,
    target_model: Any,
    artifact: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual,
    source_rope: RopeAdapter,
    target_rope: RopeAdapter,
    input_ids: Any,
    rollout_steps: int,
    variant: str,
    *,
    source_device: str,
    target_device: str,
    base_mode: Literal["direct", "ridge"] = "direct",
    feature_mode: ResidualFeatureMode = "base",
    objective: RolloutObjective = "native_8b_kl",
    native_8b_anchor_weight: float = 0.0,
) -> tuple[Any, float, dict[str, float]]:
    with residual.torch.no_grad():
        prefix = input_ids[:, :-1].to(source_device)
        target_input = input_ids.to(target_device)
        source_input = input_ids.to(source_device)
        _validate_identical_token_ids(source_input, target_input)
        boundary = target_input[:, -1:]
        src = source_model(input_ids=prefix, use_cache=True)
        source_cache = _cache_to_device(src.past_key_values, target_device)
        oracle_prefill = target_model(input_ids=target_input, use_cache=True)
        source_prefill = None
        if objective == "source_32b_teacher_kl":
            source_prefill = source_model(input_ids=source_input, use_cache=True)
        target_prefix_cache = _prefix_cache(
            oracle_prefill.past_key_values, prefix.shape[1]
        )
        positions = residual.torch.arange(prefix.shape[1], device=target_device)
        if variant == "direct":
            cache = _direct_cache(source_cache, len(artifact.layer_maps))
        elif variant == "ridge":
            cache = map_source_cache_to_target_cache(
                source_cache,
                artifact,
                positions=positions,
                source_rope=source_rope,
                target_rope=target_rope,
            )
        elif variant == "residual":
            cache = _base_cache(
                source_cache,
                artifact,
                positions=positions,
                source_rope=source_rope,
                target_rope=target_rope,
                base_mode=base_mode,
            )
        else:
            raise ValueError(f"unknown variant: {variant}")
        if variant == "residual":
            cache = _apply_residual_to_base(
                cache,
                residual,
                positions=positions,
                base_mode=base_mode,
                source_rope=source_rope,
                target_rope=target_rope,
                source_cache=source_cache,
                target_cache=target_prefix_cache,
                feature_mode=feature_mode,
                artifact=artifact,
            )
        if objective == "source_32b_teacher_kl":
            assert source_prefill is not None
            source_logits, candidate_logits, native_logits = _source_teacher_forced_logits(
                source_model=source_model,
                target_model=target_model,
                source_oracle_next=source_prefill.logits[:, -1, :],
                source_oracle_cache=source_prefill.past_key_values,
                native_oracle_next=oracle_prefill.logits[:, -1, :],
                native_oracle_cache=oracle_prefill.past_key_values,
                candidate_cache=cache,
                boundary_source=source_input[:, -1:],
                boundary_target=boundary,
                steps=rollout_steps,
            )
            loss, metrics = source_teacher_objective_loss(
                candidate_logits=candidate_logits,
                source_teacher_logits=source_logits,
                native_8b_logits=native_logits,
                native_8b_anchor_weight=native_8b_anchor_weight,
            )
            return loss, top1_agreement(candidate_logits, source_logits), metrics
        oracle_logits, candidate_logits = _oracle_forced_candidate_logits(
            target_model,
            oracle_prefill.logits[:, -1, :],
            oracle_prefill.past_key_values,
            cache,
            boundary,
            steps=rollout_steps,
        )
        loss = oracle_forced_kl32(candidate_logits, oracle_logits)
        return (
            loss,
            top1_agreement(candidate_logits, oracle_logits),
            {"native_8b_kl": float(loss.detach().cpu()), "loss": float(loss.detach().cpu())},
        )


def _load_token_samples(
    cfg: Any,
    tokenizer: Any,
    count: int,
    max_seq_len: int,
    *,
    sample_offset: int = 0,
) -> list[Any]:
    from datasets import load_dataset

    if cfg.data is None:
        raise ValueError("config must include data.calibration")
    pin = cfg.data.calibration
    ds = load_dataset(pin.dataset_id, pin.name, split=pin.split, revision=pin.revision)
    if sample_offset < 0:
        raise ValueError("sample_offset must be non-negative")
    samples = []
    usable_index = 0
    for row in ds:
        text = str(cast(Any, row)[pin.text_key])
        ids = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_seq_len
        ).input_ids
        if ids.shape[1] > 1 and usable_index >= sample_offset:
            samples.append(ids)
        if ids.shape[1] > 1:
            usable_index += 1
        if len(samples) >= count:
            break
    if len(samples) < count:
        raise ValueError(f"only loaded {len(samples)} usable samples, need {count}")
    return samples


def _load_final_wikitext_samples(
    cfg: Any, tokenizer: Any, *, count: int, chunk_offset: int
) -> list[tuple[str, Any]]:
    """Load a fixed WikiText prompt window for final strict KL32 evaluation."""

    import torch

    from .diagnostic_execution import load_diagnostic_validation_chunks

    if cfg.data is None:
        raise ValueError("config must include data.wikitext")
    data = cfg.data
    pin = data.wikitext
    chunk_length = data.wikitext_prefix_length + data.wikitext_continuation_length
    chunks = load_diagnostic_validation_chunks(
        tokenizer=tokenizer,
        dataset_id=pin.dataset_id,
        name=pin.name,
        split=pin.split,
        revision=pin.revision,
        text_key=pin.text_key,
        chunk_length=chunk_length,
        count=count,
        chunk_offset=chunk_offset,
        allow_final_split=True,
    )
    return [
        (
            chunk.exact_id,
            torch.tensor(
                [chunk.tokens[: data.wikitext_prefix_length]], dtype=torch.long
            ),
        )
        for chunk in chunks
    ]


def _tensor_sha256(tensor: Any) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def _model_pin(pin: Any) -> PinnedCheckpoint:
    return PinnedCheckpoint(
        model_id=pin.model_id,
        revision=pin.revision,
    )


def parse_args(argv: Sequence[str] | None = None) -> RolloutResidualConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=_default_output_dir())
    parser.add_argument("--base-mode", choices=("direct", "ridge"), default="direct")
    parser.add_argument(
        "--feature-mode",
        choices=(
            "base",
            "source",
            "source_minus_base",
            "source_base",
            "aligned_source_base",
            "mapper_source_base",
            "oracle_residual",
        ),
        default="base",
        help=(
            "Residual input: base cache, source cache, source-base disagreement, "
            "source/base concatenation, or non-deployable exact-target residual"
        ),
    )
    parser.add_argument(
        "--residual-kind",
        choices=("linear", "quadratic", "mlp", "gated"),
        default="linear",
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--key-rank", type=int, help="Override low-rank capacity for key corrections"
    )
    parser.add_argument(
        "--value-rank", type=int, help="Override low-rank capacity for value corrections"
    )
    parser.add_argument(
        "--sample-offset",
        type=int,
        default=0,
        help="Skip this many usable calibration samples before train/validation selection",
    )
    parser.add_argument("--train-samples", type=int, default=64)
    parser.add_argument("--val-samples", type=int, default=16)
    parser.add_argument("--final-samples", type=int, default=28)
    parser.add_argument("--final-chunk-offset", type=int, default=100)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="constant"
    )
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--kv-warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--residual-scales", type=float, nargs="+")
    parser.add_argument(
        "--objective",
        choices=("native_8b_kl", "source_32b_teacher_kl"),
        default="native_8b_kl",
    )
    parser.add_argument("--native-8b-anchor-weight", type=float, default=0.0)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--device")
    parser.add_argument("--source-device")
    parser.add_argument("--target-device")
    parser.add_argument("--dtype")
    parser.add_argument("--local-files-only", action="store_true", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    ns = parser.parse_args(argv)
    return RolloutResidualConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> None:
    summary = run(parse_args(argv))
    print(json.dumps(asdict(summary), sort_keys=True))


if __name__ == "__main__":
    main()
