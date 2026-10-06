"""Bit-preserving zero gate with the declared linear-blend derivative."""

from __future__ import annotations

from typing import Any, cast

import torch


class ExactZeroGateError(ValueError):
    """Raised when the fixed gate tensor contract is malformed."""


def _alpha_view(
    primary: torch.Tensor, alpha: torch.Tensor, layer_dim: int
) -> tuple[torch.Tensor, int]:
    dimension = layer_dim + primary.ndim if layer_dim < 0 else layer_dim
    if not 0 <= dimension < primary.ndim:
        raise ExactZeroGateError("layer_dim is outside the primary tensor")
    if alpha.ndim == 0:
        return alpha.reshape((1,) * primary.ndim), dimension
    if alpha.ndim != 1 or alpha.shape[0] != primary.shape[dimension]:
        raise ExactZeroGateError("alpha must be scalar or one value per selected layer")
    shape = [1] * primary.ndim
    shape[dimension] = alpha.shape[0]
    return alpha.reshape(shape), dimension


class _ExactZeroBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        primary: torch.Tensor,
        secondary: torch.Tensor,
        alpha: torch.Tensor,
        layer_dim: int,
    ) -> torch.Tensor:
        viewed, dimension = _alpha_view(primary, alpha, layer_dim)
        delta = secondary - primary
        blended = primary + viewed * delta
        output = torch.where(viewed == 0, primary, blended)
        ctx.save_for_backward(delta, viewed)
        ctx.alpha_ndim = alpha.ndim
        ctx.layer_dim = dimension
        return output

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        delta, viewed = ctx.saved_tensors
        primary_gradient = gradient * (1 - viewed) if ctx.needs_input_grad[0] else None
        secondary_gradient = gradient * viewed if ctx.needs_input_grad[1] else None
        alpha_gradient = gradient * delta if ctx.needs_input_grad[2] else None
        if alpha_gradient is not None:
            if ctx.alpha_ndim == 0:
                alpha_gradient = alpha_gradient.sum()
            else:
                reduce = tuple(
                    index for index in range(gradient.ndim) if index != ctx.layer_dim
                )
                alpha_gradient = alpha_gradient.sum(dim=reduce)
        return primary_gradient, secondary_gradient, alpha_gradient, None


def exact_zero_blend(
    primary: torch.Tensor,
    secondary: torch.Tensor,
    alpha: torch.Tensor,
    *,
    layer_dim: int = 0,
) -> torch.Tensor:
    """Return ``primary + alpha * (secondary - primary)`` with exact zero forwards.

    Scalar alpha applies to the whole tensor. A one-dimensional alpha supplies one
    value per layer along ``layer_dim``. At exact alpha zero, the forward selects
    the primary tensor bytes directly while backward retains the declared blend's
    derivative, including the alpha dot-gradient against ``secondary-primary``.
    """

    if not all(
        isinstance(value, torch.Tensor) for value in (primary, secondary, alpha)
    ):
        raise ExactZeroGateError("primary, secondary, and alpha must be tensors")
    if primary.shape != secondary.shape:
        raise ExactZeroGateError("primary and secondary shapes differ")
    if primary.dtype != secondary.dtype or primary.device != secondary.device:
        raise ExactZeroGateError("primary and secondary dtype or device differs")
    if not primary.is_floating_point() or not alpha.is_floating_point():
        raise ExactZeroGateError("gate inputs must be floating point")
    if alpha.device != primary.device or alpha.dtype != primary.dtype:
        raise ExactZeroGateError("alpha dtype or device differs from the blend")
    if not bool(
        torch.isfinite(primary).all()
        and torch.isfinite(secondary).all()
        and torch.isfinite(alpha).all()
    ):
        raise ExactZeroGateError("gate inputs must be finite")
    _alpha_view(primary, alpha, layer_dim)
    return cast(
        torch.Tensor, _ExactZeroBlend.apply(primary, secondary, alpha, layer_dim)
    )
