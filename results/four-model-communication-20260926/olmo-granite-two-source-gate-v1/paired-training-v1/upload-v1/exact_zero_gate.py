"""Exact-zero two-source gate with bounded backward recomputation."""

from __future__ import annotations

from typing import Any, cast

import torch


class ExactZeroGateError(ValueError):
    """Raised when the fixed frozen-source gate contract is malformed."""


def _dimension(source: torch.Tensor, layer_dim: int) -> int:
    dimension = layer_dim + source.ndim if layer_dim < 0 else layer_dim
    if not 0 <= dimension < source.ndim:
        raise ExactZeroGateError("layer_dim is outside the source tensor")
    return dimension


def _alpha_view(alpha: torch.Tensor, output_ndim: int, layer_dim: int) -> torch.Tensor:
    shape = [1] * output_ndim
    shape[layer_dim] = alpha.shape[0]
    return alpha.reshape(shape)


class _RecomputedExactZeroBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        source: torch.Tensor,
        primary_indices: torch.Tensor,
        secondary_indices: torch.Tensor,
        alpha: torch.Tensor,
        layer_dim: int,
    ) -> torch.Tensor:
        dimension = _dimension(source, layer_dim)
        primary = torch.index_select(source, dimension, primary_indices)
        secondary = torch.index_select(source, dimension, secondary_indices)
        viewed = _alpha_view(alpha, primary.ndim, dimension)
        delta = secondary - primary
        blended = primary + viewed * delta
        output = torch.where(viewed == 0, primary, blended)

        # Source is an already-live frozen input. Saving its reference and two
        # tiny index vectors avoids retaining the newly allocated full delta.
        ctx.save_for_backward(source, primary_indices, secondary_indices)
        ctx.layer_dim = dimension
        return output

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[None, None, None, torch.Tensor | None, None]:
        source, primary_indices, secondary_indices = ctx.saved_tensors
        if not ctx.needs_input_grad[3]:
            return None, None, None, None, None

        # Match the accepted per-layer reduction while bounding each temporary
        # delta to one selected source layer rather than the full gate tensor.
        alpha_gradients: list[torch.Tensor] = []
        for layer in range(primary_indices.numel()):
            primary = torch.index_select(
                source, ctx.layer_dim, primary_indices[layer : layer + 1]
            ).squeeze(ctx.layer_dim)
            secondary = torch.index_select(
                source, ctx.layer_dim, secondary_indices[layer : layer + 1]
            ).squeeze(ctx.layer_dim)
            upstream = gradient.select(ctx.layer_dim, layer)
            alpha_gradients.append((upstream * (secondary - primary)).sum())
        return None, None, None, torch.stack(alpha_gradients), None


def exact_zero_blend(
    source: torch.Tensor,
    primary_indices: torch.Tensor,
    secondary_indices: torch.Tensor,
    alpha: torch.Tensor,
    *,
    layer_dim: int = 0,
) -> torch.Tensor:
    """Blend frozen source layers while recomputing the alpha derivative.

    The forward is the declared ``primary + alpha * (secondary - primary)``
    with exact primary bytes selected wherever alpha is positive or negative
    zero. The source must be frozen. Backward returns only the per-layer alpha
    derivative and recomputes one source-layer delta at a time.
    """

    if not all(
        isinstance(value, torch.Tensor)
        for value in (source, primary_indices, secondary_indices, alpha)
    ):
        raise ExactZeroGateError("source, indices, and alpha must be tensors")
    dimension = _dimension(source, layer_dim)
    if source.requires_grad:
        raise ExactZeroGateError("source must remain frozen")
    if not source.is_floating_point() or not alpha.is_floating_point():
        raise ExactZeroGateError("source and alpha must be floating point")
    if alpha.device != source.device or alpha.dtype != source.dtype:
        raise ExactZeroGateError("alpha dtype or device differs from source")
    if (
        primary_indices.dtype != torch.long
        or secondary_indices.dtype != torch.long
        or primary_indices.device != source.device
        or secondary_indices.device != source.device
        or primary_indices.ndim != 1
        or secondary_indices.ndim != 1
        or alpha.ndim != 1
        or primary_indices.shape != secondary_indices.shape
        or alpha.shape != primary_indices.shape
        or alpha.numel() == 0
    ):
        raise ExactZeroGateError("one int64 index and alpha value per layer required")
    if not bool(
        torch.isfinite(source).all()
        and torch.isfinite(alpha).all()
        and (primary_indices >= 0).all()
        and (secondary_indices >= 0).all()
        and (primary_indices < source.shape[dimension]).all()
        and (secondary_indices < source.shape[dimension]).all()
    ):
        raise ExactZeroGateError("gate inputs must be finite and indices in bounds")
    return cast(
        torch.Tensor,
        _RecomputedExactZeroBlend.apply(
            source, primary_indices, secondary_indices, alpha, layer_dim
        ),
    )
