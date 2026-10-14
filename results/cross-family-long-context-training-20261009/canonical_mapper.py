"""Canonical-block training helpers for ``CacheTranslator``.

This module deliberately depends only on the public tensor layout of the
existing mapper.  It leaves the frozen implementation untouched and streams
one target layer and a bounded number of tokens through the mapper at a time.

Mapper arithmetic is defined by fixed 1,024-token GEMMs anchored at token zero.
The final partial block is zero padded before FP32 normalization/affine/residual
work and padding outputs are discarded.  This is a prospective numerical
method, not a retroactive correction to results produced by the earlier
shape-dependent streamed implementation.  Base models, CPU captures, and
receiver caches remain BF16; mapper arithmetic remains FP32 and the objective,
optimizer, and trainable-parameter policy are unchanged.

GPU suitability is unverified.  These helpers bound mapper feature/prediction
memory; they do not prove that a receiver forward/backward pass fits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


Capture = Mapping[str, Tensor]
CANONICAL_TOKEN_BLOCK = 1024


@dataclass(frozen=True)
class LayerChunkPrediction:
    """A differentiable prediction for one target-layer token interval."""

    layer: int
    start: int
    stop: int
    value: Tensor


@dataclass(frozen=True)
class StreamedMSE:
    """Detached accounting returned after streamed gradient accumulation."""

    context_normalized_error_sum: float
    context_count: int
    loss_coefficient: float

    @property
    def mean(self) -> float:
        """Equal-context mean of y-scale-normalized cache MSE."""

        return self.context_normalized_error_sum / self.context_count

    @property
    def loss(self) -> float:
        """The cache-loss contribution after applying its integration weight."""

        return self.loss_coefficient * self.mean


def configure_residual_only(mapper: nn.Module) -> list[nn.Parameter]:
    """Freeze affine state and return the trainable low-rank parameters.

    The mapper's buffers are inherently non-trainable.  This function also
    freezes ``weight`` and ``bias`` and leaves only ``down`` and ``up`` in the
    optimizer surface, matching the selected scale-72 training policy.
    """

    required = ("weight", "bias", "down", "up")
    missing = [name for name in required if not hasattr(mapper, name)]
    if missing:
        raise TypeError(f"mapper is missing parameters: {', '.join(missing)}")
    for name, parameter in mapper.named_parameters():
        parameter.requires_grad_(name in {"down", "up"})
    parameters = [mapper.down, mapper.up]
    if not all(isinstance(parameter, nn.Parameter) for parameter in parameters):
        raise TypeError("mapper down/up must be torch Parameters")
    return parameters


def detached_cpu_bf16_capture(source: Tensor, target: Tensor) -> dict[str, Tensor]:
    """Create a detached CPU capture with a BF16 source cache.

    Targets remain in their supplied dtype so callers can retain higher
    precision supervision while source captures use compact CPU storage.
    """

    if source.ndim != 3 or target.ndim != 3:
        raise ValueError("source and target must have [layers, tokens, width] shape")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target token counts must match")
    return {
        "source": source.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        "target": target.detach().to(device="cpu").contiguous(),
    }


def _mapper_device(mapper: nn.Module) -> torch.device:
    tensors = list(mapper.parameters()) + list(mapper.buffers())
    if not tensors:
        raise TypeError("mapper has no parameters or buffers")
    devices = {tensor.device for tensor in tensors}
    if len(devices) != 1:
        raise ValueError(f"mapper state spans multiple devices: {sorted(map(str, devices))}")
    return next(iter(devices))


def _validate_source_structure(mapper: nn.Module, source: Tensor) -> None:
    if source.ndim != 3:
        raise ValueError("source must have [layers, tokens, width] shape")
    if source.device.type != "cpu":
        raise ValueError("source capture must remain on CPU")
    if source.requires_grad:
        raise ValueError("source capture must be detached")
    if source.dtype != torch.bfloat16:
        raise ValueError("source capture must use BF16 storage")
    if source.shape[1] == 0:
        raise ValueError("source capture must contain at least one token")
    if int(mapper.selected.max()) >= source.shape[0]:
        raise ValueError("source does not contain every selected mapper layer")
    expected_width = mapper.x_mean.shape[-1] // 2
    if source.shape[-1] != expected_width:
        raise ValueError(
            f"source width {source.shape[-1]} does not match mapper width {expected_width}"
        )


def _validate_source_values(source: Tensor) -> None:
    if not bool(torch.isfinite(source).all()):
        raise ValueError("source capture must be finite")


def _validate_token_chunk_size(token_chunk_size: int) -> None:
    if (
        not isinstance(token_chunk_size, int)
        or isinstance(token_chunk_size, bool)
        or token_chunk_size <= 0
    ):
        raise ValueError("token_chunk_size must be a positive integer")


def _layer_forward(mapper: nn.Module, layer: int, features: Tensor) -> Tensor:
    x = (features.float() - mapper.x_mean[layer]) / mapper.x_scale[layer]
    z = x @ mapper.weight[layer] + mapper.bias[layer]
    z = z + F.silu(x @ mapper.down[layer]) @ mapper.up[layer]
    return (z * mapper.y_scale[layer] + mapper.y_mean[layer]).float()


def _predict_layer_chunk_validated(
    mapper: nn.Module,
    source: Tensor,
    *,
    layer: int,
    start: int,
    stop: int,
    use_checkpoint: bool = True,
) -> Tensor:
    target_layers = mapper.weight.shape[0]
    if not 0 <= layer < target_layers:
        raise IndexError(f"target layer {layer} outside [0, {target_layers})")
    if not 0 <= start < stop <= source.shape[1]:
        raise ValueError("token interval must satisfy 0 <= start < stop <= tokens")

    device = _mapper_device(mapper)
    source_layer = int(mapper.selected[layer])
    pieces: list[Tensor] = []
    first_block = (start // CANONICAL_TOKEN_BLOCK) * CANONICAL_TOKEN_BLOCK
    for block_start in range(first_block, stop, CANONICAL_TOKEN_BLOCK):
        block_valid_stop = min(block_start + CANONICAL_TOKEN_BLOCK, source.shape[1])
        valid_features = torch.cat(
            (
                source[source_layer, block_start:block_valid_stop],
                source[0, block_start:block_valid_stop],
            ),
            dim=-1,
        )
        # The checkpoint input is always a detached CPU BF16 tensor with the
        # canonical leading dimension.  Only the tail beyond the real capture
        # is padded, and no full feature block is retained on the mapper GPU.
        features_cpu = torch.zeros(
            (CANONICAL_TOKEN_BLOCK, valid_features.shape[-1]),
            dtype=torch.bfloat16,
            device="cpu",
        )
        features_cpu[: valid_features.shape[0]].copy_(valid_features)
        requested_start = max(start, block_start) - block_start
        requested_stop = min(stop, block_valid_stop) - block_start

        def run(
            cpu_value: Tensor,
            local_start: int = requested_start,
            local_stop: int = requested_stop,
        ) -> Tensor:
            value = cpu_value.to(device=device, non_blocking=device.type == "cuda")
            canonical = _layer_forward(mapper, layer, value)
            return canonical[local_start:local_stop]

        if use_checkpoint and torch.is_grad_enabled():
            piece = checkpoint(run, features_cpu, use_reentrant=False)
        else:
            piece = run(features_cpu)
        pieces.append(piece)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


def predict_layer_chunk(
    mapper: nn.Module,
    source: Tensor,
    *,
    layer: int,
    start: int,
    stop: int,
    use_checkpoint: bool = True,
) -> Tensor:
    """Predict one target layer and token interval on the mapper device.

    Only the selected source layer and layer-zero anchor for this interval are
    transferred.  Non-reentrant activation checkpointing recomputes the layer
    function during backward and works even though the detached source does not
    require gradients.  Full-forward parity assumes the reference mapper sees
    the same detached BF16 source capture; parity to a full-precision model
    capture belongs to the eventual integration validation.
    """

    _validate_source_structure(mapper, source)
    _validate_source_values(source)
    return _predict_layer_chunk_validated(
        mapper,
        source,
        layer=layer,
        start=start,
        stop=stop,
        use_checkpoint=use_checkpoint,
    )


def _iter_layer_chunks_validated(
    mapper: nn.Module,
    source: Tensor,
    *,
    token_chunk_size: int,
    layers: Iterable[int] | None = None,
    use_checkpoint: bool = True,
) -> Iterator[LayerChunkPrediction]:
    layer_indices = range(mapper.weight.shape[0]) if layers is None else layers
    for layer in layer_indices:
        layer = int(layer)
        for start in range(0, source.shape[1], token_chunk_size):
            stop = min(start + token_chunk_size, source.shape[1])
            yield LayerChunkPrediction(
                layer=layer,
                start=start,
                stop=stop,
                value=_predict_layer_chunk_validated(
                    mapper,
                    source,
                    layer=layer,
                    start=start,
                    stop=stop,
                    use_checkpoint=use_checkpoint,
                ),
            )


def iter_layer_chunks(
    mapper: nn.Module,
    source: Tensor,
    *,
    token_chunk_size: int,
    layers: Iterable[int] | None = None,
    use_checkpoint: bool = True,
) -> Iterator[LayerChunkPrediction]:
    """Yield differentiable mapper-device predictions in bounded chunks.

    Capture-wide finiteness is checked once before iteration rather than once
    per target layer or token chunk.
    """

    _validate_token_chunk_size(token_chunk_size)
    _validate_source_structure(mapper, source)
    _validate_source_values(source)
    yield from _iter_layer_chunks_validated(
        mapper,
        source,
        token_chunk_size=token_chunk_size,
        layers=layers,
        use_checkpoint=use_checkpoint,
    )


def _validate_captures(mapper: nn.Module, captures: Sequence[Capture]) -> None:
    if not captures:
        raise ValueError("captures must not be empty")
    target_layers, target_width = mapper.y_mean.shape[0], mapper.y_mean.shape[-1]
    if not bool(torch.isfinite(mapper.y_scale).all()) or bool(
        (mapper.y_scale == 0).any()
    ):
        raise ValueError("mapper y_scale must be finite and nonzero")
    for capture in captures:
        if not {"source", "target"}.issubset(capture):
            raise ValueError("each capture must contain source and target")
        source, target = capture["source"], capture["target"]
        _validate_source_structure(mapper, source)
        if target.ndim != 3 or target.device.type != "cpu" or target.requires_grad:
            raise ValueError("target must be a detached CPU [layers, tokens, width] tensor")
        if target.shape != (target_layers, source.shape[1], target_width):
            raise ValueError(
                "target shape must match mapper target layers, source tokens, and target width"
            )
        # These whole-capture scans intentionally happen here, before any
        # backward call, and are not repeated inside the layer/chunk loops.
        _validate_source_values(source)
        if not bool(torch.isfinite(target).all()):
            raise ValueError("target capture must be finite")


def backward_global_cache_mse(
    mapper: nn.Module,
    captures: Sequence[Capture],
    *,
    token_chunk_size: int,
    loss_coefficient: float = 1.0,
    use_checkpoint: bool = True,
) -> StreamedMSE:
    """Accumulate the original normalized cache-MSE objective in chunks.

    The selected objective computes ``((prediction - target) / y_scale)^2``.
    Each context is reduced to its own elementwise mean, then contexts receive
    equal weight regardless of token length.  With the original four-context
    updates, each context therefore contributes exactly one quarter.  The
    resulting equal-context mean is multiplied by ``loss_coefficient`` before
    backward so it can be integrated with CE and other objective terms.

    Existing gradients are intentionally preserved.  Predictions and their
    autograd graphs are released after each chunk's backward call.
    Numerical parity to the original full mapper is defined for identical
    detached input-capture precision; validating captures taken directly from
    the full models remains an integration responsibility.
    """

    if not torch.is_grad_enabled():
        raise RuntimeError("gradient tracking must be enabled")
    _validate_token_chunk_size(token_chunk_size)
    if not isinstance(loss_coefficient, (int, float)) or isinstance(
        loss_coefficient, bool
    ):
        raise ValueError("loss_coefficient must be a finite nonnegative number")
    loss_coefficient = float(loss_coefficient)
    if not math.isfinite(loss_coefficient) or loss_coefficient < 0:
        raise ValueError("loss_coefficient must be a finite nonnegative number")
    _validate_captures(mapper, captures)
    device = _mapper_device(mapper)
    context_normalized_error_sum = 0.0
    context_weight = 1.0 / len(captures)
    for capture in captures:
        target = capture["target"]
        context_element_count = target.numel()
        context_normalized_error = 0.0
        for prediction in _iter_layer_chunks_validated(
            mapper,
            capture["source"],
            token_chunk_size=token_chunk_size,
            use_checkpoint=use_checkpoint,
        ):
            expected = target[
                prediction.layer, prediction.start : prediction.stop
            ].to(device=device, dtype=torch.float32, non_blocking=device.type == "cuda")
            scale = mapper.y_scale[prediction.layer]
            chunk_sum = ((prediction.value - expected) / scale).square().sum()
            normalized_chunk = chunk_sum / context_element_count
            context_normalized_error += float(normalized_chunk.detach().cpu())
            (loss_coefficient * context_weight * normalized_chunk).backward()
        context_normalized_error_sum += context_normalized_error
    return StreamedMSE(
        context_normalized_error_sum=context_normalized_error_sum,
        context_count=len(captures),
        loss_coefficient=loss_coefficient,
    )


__all__ = [
    "CANONICAL_TOKEN_BLOCK",
    "LayerChunkPrediction",
    "StreamedMSE",
    "backward_global_cache_mse",
    "configure_residual_only",
    "detached_cpu_bf16_capture",
    "iter_layer_chunks",
    "predict_layer_chunk",
]
