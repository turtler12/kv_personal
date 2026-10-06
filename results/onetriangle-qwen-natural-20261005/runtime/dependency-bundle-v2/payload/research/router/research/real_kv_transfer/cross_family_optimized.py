# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Inference-only serial optimizations for cross-family KV translation.

Every optimization is opt-in and wraps ``CrossFamilyMultiGpuRuntime`` without
mutating its frozen language models or checkpoint.  Precision changes are
scoped to mapper dispatch and restored before receiver/native work.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .cross_family_alignment_fast import SparseTokenAlignment, apply_alignment
from .cross_family_multigpu import (
    CrossFamilyMultiGpuRuntime,
    FeatureCapture,
    _capture_content_to_device,
    _head_dim,
    _rotary_cos_sin,
    _target_layer_device,
    build_cache_from_content,
)
from .cross_family_prefill import CacheTranslator, dynamic, rotate_half
from .cross_family_preprocessing import PrefixPreprocessor


PrecisionMode = Literal["fp32", "tf32", "bf16_folded"]
CacheBuilder = Literal["reference", "batched"]
_PRECISION_LOCK = threading.Lock()


@dataclass(frozen=True)
class SerialOptimizationConfig:
    precision: PrecisionMode = "fp32"
    metadata_overlap: bool = False
    cache_builder: CacheBuilder = "reference"
    compile_mapper: bool = False
    alignment_mode: Literal["dense", "sparse"] = "dense"
    layer_chunk_size: int = 0

    def __post_init__(self) -> None:
        if self.precision not in {"fp32", "tf32", "bf16_folded"}:
            raise ValueError(f"unknown mapper precision {self.precision!r}")
        if self.cache_builder not in {"reference", "batched"}:
            raise ValueError(f"unknown cache builder {self.cache_builder!r}")
        if self.alignment_mode not in {"dense", "sparse"}:
            raise ValueError(f"unknown alignment mode {self.alignment_mode!r}")
        if self.layer_chunk_size < 0:
            raise ValueError("layer_chunk_size must be nonnegative")
        if self.layer_chunk_size and (
            self.precision != "bf16_folded" or self.cache_builder != "batched"
        ):
            raise ValueError(
                "layer chunking requires a folded BF16 mapper and batched cache builder"
            )


SERIAL_VARIANTS: dict[str, SerialOptimizationConfig] = {
    "reference_fp32": SerialOptimizationConfig(),
    "tf32_mapper": SerialOptimizationConfig(precision="tf32"),
    "bf16_folded_mapper": SerialOptimizationConfig(precision="bf16_folded"),
    "overlap_fp32": SerialOptimizationConfig(metadata_overlap=True),
    "batched_cache_fp32": SerialOptimizationConfig(cache_builder="batched"),
    "optimized_tf32": SerialOptimizationConfig(
        precision="tf32", metadata_overlap=True, cache_builder="batched"
    ),
    "optimized_bf16": SerialOptimizationConfig(
        precision="bf16_folded", metadata_overlap=True, cache_builder="batched"
    ),
    "optimized_sparse_bf16": SerialOptimizationConfig(
        precision="bf16_folded",
        metadata_overlap=True,
        cache_builder="batched",
        alignment_mode="sparse",
    ),
    "optimized_bf16_chunk8": SerialOptimizationConfig(
        precision="bf16_folded",
        metadata_overlap=True,
        cache_builder="batched",
        layer_chunk_size=8,
    ),
    "optimized_sparse_bf16_chunk8": SerialOptimizationConfig(
        precision="bf16_folded",
        metadata_overlap=True,
        cache_builder="batched",
        alignment_mode="sparse",
        layer_chunk_size=8,
    ),
    "sparse_alignment_fp32": SerialOptimizationConfig(alignment_mode="sparse"),
    "optimized_sparse_tf32": SerialOptimizationConfig(
        precision="tf32", metadata_overlap=True, cache_builder="batched",
        alignment_mode="sparse",
    ),
}


@dataclass(frozen=True)
class OptimizedMappedResult:
    output: Any
    capture: FeatureCapture
    prediction: torch.Tensor
    cache: Any
    stage_ms: dict[str, float] | None


@contextmanager
def mapper_precision(mode: PrecisionMode) -> Iterator[None]:
    """Scope FP32/TF32 policy to mapper launch and restore process globals."""

    if mode == "bf16_folded" or not torch.cuda.is_available():
        yield
        return
    with _PRECISION_LOCK:
        old_precision = torch.get_float32_matmul_precision()
        old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            if mode == "tf32":
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_tf32 = True
            else:
                torch.set_float32_matmul_precision("highest")
                torch.backends.cuda.matmul.allow_tf32 = False
            yield
        finally:
            torch.set_float32_matmul_precision(old_precision)
            torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32


class FoldedCacheTranslator(nn.Module):
    """Inference form with normalization folded into affine projections."""

    selected: torch.Tensor
    linear_weight: torch.Tensor
    linear_bias: torch.Tensor
    down_weight: torch.Tensor
    down_bias: torch.Tensor
    up_weight: torch.Tensor

    def __init__(
        self, mapper: CacheTranslator, dtype: torch.dtype, *, layer_chunk_size: int = 0
    ) -> None:
        super().__init__()
        if dtype not in {torch.float32, torch.bfloat16}:
            raise ValueError("folded mapper dtype must be float32 or bfloat16")
        if layer_chunk_size < 0:
            raise ValueError("layer_chunk_size must be nonnegative")
        with torch.no_grad():
            inverse_scale = mapper.x_scale.float().reciprocal()
            normalized_mean = mapper.x_mean.float() * inverse_scale
            output_scale = mapper.y_scale.float()

            linear_weight = mapper.weight.float() * inverse_scale.transpose(1, 2)
            linear_bias = mapper.bias.float() - torch.bmm(
                normalized_mean, mapper.weight.float()
            )
            linear_weight = linear_weight * output_scale
            linear_bias = linear_bias * output_scale + mapper.y_mean.float()

            down_weight = mapper.down.float() * inverse_scale.transpose(1, 2)
            down_bias = -torch.bmm(normalized_mean, mapper.down.float())
            up_weight = mapper.up.float() * output_scale

        self.register_buffer("selected", mapper.selected.detach().clone())
        self.register_buffer("linear_weight", linear_weight.to(dtype))
        self.register_buffer("linear_bias", linear_bias.to(dtype))
        self.register_buffer("down_weight", down_weight.to(dtype))
        self.register_buffer("down_bias", down_bias.to(dtype))
        self.register_buffer("up_weight", up_weight.to(dtype))
        self.compute_dtype = dtype
        self.layer_chunk_size = int(layer_chunk_size)

    def features(self, aligned: torch.Tensor) -> torch.Tensor:
        matched = aligned[self.selected]
        return torch.cat(
            (matched, aligned[:1].expand(matched.shape[0], -1, -1)), dim=-1
        )

    def forward(self, aligned: torch.Tensor) -> torch.Tensor:
        if self.layer_chunk_size == 0:
            x = self.features(aligned).to(self.compute_dtype)
            linear = torch.bmm(x, self.linear_weight) + self.linear_bias
            residual = torch.bmm(
                F.silu(torch.bmm(x, self.down_weight) + self.down_bias),
                self.up_weight,
            )
            return linear + residual

        target_layers = int(self.selected.shape[0])
        anchor = aligned[:1]
        output = torch.empty(
            target_layers,
            aligned.shape[1],
            self.linear_weight.shape[-1],
            dtype=self.compute_dtype,
            device=aligned.device,
        )
        for start in range(0, target_layers, self.layer_chunk_size):
            stop = min(start + self.layer_chunk_size, target_layers)
            selected = self.selected[start:stop]
            matched = aligned[selected]
            x = torch.cat(
                (matched, anchor.expand(stop - start, -1, -1)), dim=-1
            ).to(self.compute_dtype)
            linear = (
                torch.bmm(x, self.linear_weight[start:stop])
                + self.linear_bias[start:stop]
            )
            residual = torch.bmm(
                F.silu(
                    torch.bmm(x, self.down_weight[start:stop])
                    + self.down_bias[start:stop]
                ),
                self.up_weight[start:stop],
            )
            output[start:stop] = linear + residual
        return output


def fold_mapper(
    mapper: CacheTranslator,
    dtype: torch.dtype = torch.bfloat16,
    *,
    layer_chunk_size: int = 0,
) -> FoldedCacheTranslator:
    """Snapshot a trained mapper into an inference-only folded module."""

    return FoldedCacheTranslator(
        mapper, dtype, layer_chunk_size=layer_chunk_size
    ).to(mapper.weight.device).eval()


def build_cache_batched(
    prediction: torch.Tensor,
    model: Any,
    normalize_keys: bool = False,
    batch_size: int = 1,
    layer_chunk_size: int = 0,
) -> Any:
    """Vectorize cache reshape/RoPE/copy once per receiver device group."""

    if prediction.ndim != 3:
        raise ValueError("prediction must have shape [layers, tokens, width]")
    layer_count, length, doubled_width = prediction.shape
    config = model.config
    heads = int(config.num_key_value_heads)
    dim = _head_dim(config)
    if layer_count != int(config.num_hidden_layers):
        raise ValueError("translated cache layer count does not match receiver")
    if doubled_width != 2 * heads * dim:
        raise ValueError("translated cache width does not match receiver")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if layer_chunk_size < 0:
        raise ValueError("layer_chunk_size must be nonnegative")

    groups: dict[torch.device, list[int]] = {}
    for layer_index in range(layer_count):
        groups.setdefault(_target_layer_device(model, layer_index), []).append(
            layer_index
        )

    target_dtype = getattr(model, "dtype", prediction.dtype)
    result: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * layer_count
    for device, indices in groups.items():
        chunk_size = layer_chunk_size or len(indices)
        cos, sin = _rotary_cos_sin(model, length, output_device=device)
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start : start + chunk_size]
            index = torch.tensor(chunk, dtype=torch.long, device=prediction.device)
            block = prediction.index_select(0, index).to(
                device=device, dtype=torch.float32
            )
            key, value = block.chunk(2, dim=-1)
            group_count = len(chunk)
            key = key.reshape(group_count, length, heads, dim).permute(
                0, 2, 1, 3
            )[:, None]
            value = value.reshape(group_count, length, heads, dim).permute(
                0, 2, 1, 3
            )[:, None]
            if normalize_keys:
                weights = torch.stack(
                    [
                        model.model.layers[layer_index]
                        .self_attn.k_norm.weight.to(
                            device=device, dtype=torch.float32
                        )
                        for layer_index in chunk
                    ]
                )[:, None, None, None, :]
                if bool((weights.abs() < 1e-6).any()):
                    raise ValueError("receiver k_norm has a near-zero weight")
                normalized = key / weights
                key = key * torch.rsqrt(
                    normalized.square().mean(-1, keepdim=True).clamp_min(1e-8)
                )
            key = key * cos[None] + rotate_half(key) * sin[None]
            key = key.to(dtype=target_dtype)
            value = value.to(dtype=target_dtype)
            for group_index, layer_index in enumerate(chunk):
                result[layer_index] = (
                    key[group_index].expand(batch_size, -1, -1, -1),
                    value[group_index].expand(batch_size, -1, -1, -1),
                )
    if any(layer is None for layer in result):
        raise AssertionError("batched cache construction omitted a receiver layer")
    return dynamic([layer for layer in result if layer is not None])


class OptimizedSerialRuntime:
    """Configurable inference wrapper with ablation-safe serial variants."""

    def __init__(
        self,
        base: CrossFamilyMultiGpuRuntime,
        config: SerialOptimizationConfig,
        *,
        source_fingerprint: str = "source-tokenizer",
        target_fingerprint: str = "target-tokenizer",
        renderer_version: str = "raw-prefix-v1",
    ) -> None:
        self.base = base
        self.config = config
        self.preprocessor: PrefixPreprocessor | None = None
        if config.metadata_overlap or config.alignment_mode == "sparse":
            self.preprocessor = PrefixPreprocessor(
                base.source_tokenizer,
                base.target_tokenizer,
                source_fingerprint=source_fingerprint,
                target_fingerprint=target_fingerprint,
                renderer_version=renderer_version,
                alignment="sparse",
            )
        self._mapper: Callable[[torch.Tensor], torch.Tensor]
        self._compiled_mapper: Any | None = None
        self.refresh_mapper()

    def __getattr__(self, name: str) -> Any:
        if name in {"base", "config", "preprocessor", "_mapper", "_compiled_mapper"}:
            raise AttributeError(name)
        return getattr(self.base, name)

    @property
    def mapper(self) -> CacheTranslator:
        return self.base.mapper

    def refresh_mapper(self) -> None:
        """Refresh inference weights after loading a different base checkpoint."""

        if self.config.precision == "bf16_folded":
            mapper: Any = fold_mapper(
                self.base.mapper,
                torch.bfloat16,
                layer_chunk_size=self.config.layer_chunk_size,
            )
        else:
            mapper = self.base.mapper
        self._compiled_mapper = None
        if self.config.compile_mapper:
            mapper = torch.compile(mapper, dynamic=False, fullgraph=False)
            self._compiled_mapper = mapper
        self._mapper = mapper

    def close(self) -> None:
        if self.preprocessor is not None:
            self.preprocessor.close()

    def __enter__(self) -> "OptimizedSerialRuntime":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @torch.no_grad()
    def capture_source(
        self, prefix: str, *, instrument: bool = False
    ) -> FeatureCapture:
        if self.preprocessor is None:
            return self.base.capture_source(prefix, instrument=instrument)

        # Each experiment request pays tokenization/alignment preparation even
        # when warmup or another question uses the same textual prefix.
        self.preprocessor.clear()

        stages: dict[str, float] | None = {} if instrument else None
        if instrument:
            self.base.sync()
        started = time.perf_counter()

        def source_prefill(ids: tuple[int, ...]) -> Any:
            tensor = torch.tensor(
                [ids], dtype=torch.long, device=self.base.source_device
            )
            return self.base.source(input_ids=tensor, use_cache=True, logits_to_keep=1)

        prepared, output = self.preprocessor.prefill(
            prefix, source_prefill, overlap=self.config.metadata_overlap
        )
        if instrument:
            self.base.sync()
            assert stages is not None
            stages["metadata_and_source_prefill"] = (
                time.perf_counter() - started
            ) * 1000.0
            started = time.perf_counter()

        content = _capture_content_to_device(
            output.past_key_values, self.base.source, self.base.source_device
        )
        plan = prepared.plan
        if self.config.alignment_mode == "sparse":
            if not isinstance(plan, SparseTokenAlignment):
                raise TypeError("sparse application requires an interval-edge plan")
            aligned = apply_alignment(content, plan)
        elif isinstance(plan, SparseTokenAlignment):
            weights = plan.to(self.base.source_device).to_dense()
            aligned = torch.matmul(weights, content)
        else:
            weights = plan.to(self.base.source_device)
            aligned = torch.matmul(weights, content)
        if instrument:
            self.base.sync()
            assert stages is not None
            stages["inverse_rope_pool"] = (
                time.perf_counter() - started
            ) * 1000.0
            started = time.perf_counter()
        aligned = aligned.to(self.base.mapper_device)
        if instrument:
            self.base.sync()
            assert stages is not None
            stages["source_to_mapper"] = (
                time.perf_counter() - started
            ) * 1000.0
        return FeatureCapture(
            aligned,
            len(prepared.source.ids),
            len(prepared.target.ids),
            stages,
        )

    def predict_content(
        self, features: torch.Tensor, *, source_zero: bool = False
    ) -> torch.Tensor:
        features = features.to(self.base.mapper_device)
        if source_zero:
            features = torch.zeros_like(features)
        with mapper_precision(self.config.precision):
            return self._mapper(features)

    def build_cache_from_prediction(
        self,
        prediction: torch.Tensor,
        *,
        source_zero: bool = False,
        batch_size: int = 1,
    ) -> Any:
        normalize = self.base.normalize_target_keys and not source_zero
        if self.config.cache_builder == "batched":
            return build_cache_batched(
                prediction,
                self.base.target,
                normalize_keys=normalize,
                batch_size=batch_size,
                layer_chunk_size=self.config.layer_chunk_size,
            )
        return build_cache_from_content(
            prediction,
            self.base.target,
            normalize_keys=normalize,
            batch_size=batch_size,
        )

    def build_cache(
        self,
        features: torch.Tensor,
        *,
        source_zero: bool = False,
        batch_size: int = 1,
    ) -> Any:
        prediction = self.predict_content(features, source_zero=source_zero)
        return self.build_cache_from_prediction(
            prediction, source_zero=source_zero, batch_size=batch_size
        )

    @torch.no_grad()
    def mapped_forward(
        self,
        prefix: str,
        suffix: str,
        *,
        source_zero: bool = False,
        instrument: bool = False,
        stage_callback: Callable[[str, float], None] | None = None,
    ) -> OptimizedMappedResult:
        stages: dict[str, float] | None = {} if instrument else None

        def timed(name: str, operation: Callable[[], Any]) -> Any:
            if not instrument:
                return operation()
            self.base.sync()
            started = time.perf_counter()
            value = operation()
            self.base.sync()
            elapsed = (time.perf_counter() - started) * 1000.0
            assert stages is not None
            stages[name] = elapsed
            if stage_callback is not None:
                stage_callback(name, elapsed)
            return value

        capture = self.capture_source(prefix, instrument=instrument)
        if stages is not None and capture.stage_ms is not None:
            stages.update(capture.stage_ms)
            if stage_callback is not None:
                for name, elapsed in capture.stage_ms.items():
                    stage_callback(name, elapsed)
        prediction = timed(
            "learned_translation",
            lambda: self.predict_content(
                capture.features, source_zero=source_zero
            ),
        )
        cache = timed(
            "target_cache_construction",
            lambda: self.build_cache_from_prediction(
                prediction, source_zero=source_zero
            ),
        )
        output = timed(
            "qwen_suffix",
            lambda: self.base.target(
                input_ids=self.base.target_ids(suffix),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ),
        )
        return OptimizedMappedResult(output, capture, prediction, cache, stages)


def make_serial_variant(
    base: CrossFamilyMultiGpuRuntime,
    variant: str,
    **fingerprints: str,
) -> OptimizedSerialRuntime:
    """Construct one named ablation without mutating the base runtime."""

    try:
        config = SERIAL_VARIANTS[variant]
    except KeyError as error:
        raise ValueError(f"unknown serial variant {variant!r}") from error
    return OptimizedSerialRuntime(base, config, **fingerprints)


__all__ = [
    "FoldedCacheTranslator",
    "OptimizedMappedResult",
    "OptimizedSerialRuntime",
    "SERIAL_VARIANTS",
    "SerialOptimizationConfig",
    "build_cache_batched",
    "fold_mapper",
    "make_serial_variant",
    "mapper_precision",
]
