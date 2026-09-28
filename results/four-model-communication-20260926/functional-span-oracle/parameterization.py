"""Trainable cache parameterizations for the functional-span oracle.

The parameterizations accept an explicit initial cache. The functional-span runner
uses source-derived mapped content; target-native content is reserved for teacher
behavior and the separate frozen oracle reference.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def _layer_features(value: Tensor, name: str) -> Tensor:
    """Normalize checkpoint affine tensors to shape ``[layers, features]``."""

    if value.ndim == 3 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 2 or not value.is_floating_point():
        raise ValueError(f"{name} must have shape [layers, features] or [layers, 1, features]")
    return value


def affine_center_scale(bias: Tensor, y_scale: Tensor, y_mean: Tensor) -> tuple[Tensor, Tensor]:
    """Return the frozen raw-coordinate center and positive scale in float32."""

    bias = _layer_features(bias, "bias").detach().cpu().float()
    scale = _layer_features(y_scale, "y_scale").detach().cpu().float()
    mean = _layer_features(y_mean, "y_mean").detach().cpu().float()
    if bias.shape != scale.shape or bias.shape != mean.shape:
        raise ValueError("bias, y_scale, and y_mean shapes differ")
    if not torch.isfinite(bias).all() or not torch.isfinite(scale).all() or not torch.isfinite(mean).all():
        raise ValueError("affine tensors contain nonfinite values")
    if bool((scale <= 0).any()):
        raise ValueError("y_scale must be strictly positive")
    return bias * scale + mean, scale


def normalized_bases(
    decoder: Tensor, residual_up: Tensor
) -> tuple[Tensor, dict[str, Any]]:
    """Build equal-rank per-layer normalized-coordinate bases with CPU float64 SVD."""

    if (
        decoder.ndim != 3
        or residual_up.ndim != 3
        or not decoder.is_floating_point()
        or not residual_up.is_floating_point()
        or decoder.shape[0] != residual_up.shape[0]
        or decoder.shape[2] != residual_up.shape[2]
    ):
        raise ValueError("decoder and residual_up must be [layers, directions, features]")
    layer_bases: list[Tensor] = []
    layers: list[dict[str, Any]] = []
    ranks: list[int] = []
    for layer in range(decoder.shape[0]):
        directions = torch.cat((decoder[layer], residual_up[layer]), dim=0)
        matrix = directions.detach().cpu().double().contiguous()
        if not torch.isfinite(matrix).all():
            raise ValueError(f"layer {layer} directions contain nonfinite values")
        _u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        maximum = float(singular[0]) if singular.numel() else 0.0
        tolerance = max(matrix.shape) * torch.finfo(torch.float64).eps * maximum
        rank = int((singular > tolerance).sum())
        if rank <= 0:
            raise ValueError(f"layer {layer} has zero numerical rank")
        basis = vh[:rank].float().contiguous()
        ranks.append(rank)
        layer_bases.append(basis)
        layers.append(
            {
                "layer": layer,
                "rank": rank,
                "candidate_directions": matrix.shape[0],
                "features": matrix.shape[1],
                "float64_tolerance": tolerance,
                "maximum_singular_value": maximum,
                "minimum_retained_singular_value": float(singular[rank - 1]),
                "basis32_orthogonality_max_abs": float(
                    (basis @ basis.T - torch.eye(rank)).abs().max()
                ),
            }
        )
    if len(set(ranks)) != 1:
        raise ValueError(f"independent coefficient tensor requires equal layer ranks; observed {ranks}")
    return torch.stack(layer_bases), {"rank": ranks[0], "layer_ranks": ranks, "layers": layers}


def decode_span(coefficients: Tensor, basis: Tensor, center: Tensor, scale: Tensor) -> Tensor:
    """Decode normalized span coefficients into raw cache content."""

    if coefficients.ndim != 3 or basis.ndim != 3 or center.ndim != 2 or scale.ndim != 2:
        raise ValueError("invalid coefficient or affine tensor rank")
    layers, _tokens, rank = coefficients.shape
    if (
        basis.shape[:2] != (layers, rank)
        or center.shape != (layers, basis.shape[2])
        or scale.shape != center.shape
    ):
        raise ValueError("coefficient, basis, center, and scale shapes differ")
    return torch.einsum("ltr,lrf->ltf", coefficients, basis) * scale[:, None] + center[:, None]


def projected_coefficients(value: Tensor, basis: Tensor, center: Tensor, scale: Tensor) -> Tensor:
    """Coordinates of the normalized-metric orthogonal projection of cache content."""

    if value.ndim != 3 or basis.ndim != 3 or center.ndim != 2 or scale.ndim != 2:
        raise ValueError("invalid cache or affine tensor rank")
    if value.shape[0] != basis.shape[0] or value.shape[2] != basis.shape[2]:
        raise ValueError("cache content geometry differs from basis")
    if center.shape != value.shape[::2] or scale.shape != center.shape:
        raise ValueError("cache content geometry differs from affine tensors")
    normalized = (value - center[:, None]) / scale[:, None]
    return torch.einsum("ltf,lrf->ltr", normalized, basis)


class SpanCacheParameterization(nn.Module):
    """Independent trainable coefficients constrained to each layer's frozen affine span."""

    basis: Tensor
    center: Tensor
    scale: Tensor

    def __init__(self, initial: Tensor, basis: Tensor, center: Tensor, scale: Tensor) -> None:
        super().__init__()
        dtype = torch.float32
        basis = basis.detach().to(device="cpu", dtype=dtype).contiguous()
        center = center.detach().to(device="cpu", dtype=dtype).contiguous()
        scale = scale.detach().to(device="cpu", dtype=dtype).contiguous()
        initial = initial.detach().to(device="cpu", dtype=dtype).contiguous()
        if not all(torch.isfinite(value).all() for value in (basis, center, scale, initial)):
            raise ValueError("span parameterization tensors must be finite")
        if bool((scale <= 0).any()):
            raise ValueError("scale must be strictly positive")
        coefficients = projected_coefficients(initial, basis, center, scale)
        self.register_buffer("basis", basis)
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.coefficients = nn.Parameter(coefficients)

    def content(self) -> Tensor:
        return decode_span(self.coefficients, self.basis, self.center, self.scale)

    def forward(self) -> Tensor:
        return self.content()


class FullCacheParameterization(nn.Module):
    """Unconstrained normalized cache coordinates initialized from a projected cache."""

    center: Tensor
    scale: Tensor

    def __init__(self, projected: Tensor, center: Tensor, scale: Tensor) -> None:
        super().__init__()
        projected = projected.detach().cpu().float().contiguous()
        center = center.detach().cpu().float().contiguous()
        scale = scale.detach().cpu().float().contiguous()
        if projected.ndim != 3 or center.shape != projected.shape[::2] or scale.shape != center.shape:
            raise ValueError("projected cache and affine tensor shapes differ")
        if not all(torch.isfinite(value).all() for value in (projected, center, scale)):
            raise ValueError("full-cache parameterization tensors must be finite")
        if bool((scale <= 0).any()):
            raise ValueError("scale must be strictly positive")
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.normalized = nn.Parameter((projected - center[:, None]) / scale[:, None])

    def content(self) -> Tensor:
        return self.normalized * self.scale[:, None] + self.center[:, None]

    def forward(self) -> Tensor:
        return self.content()


class NativeOracleReference(nn.Module):
    """A frozen target-native cache reference kept separate from trainable controls."""

    content: Tensor

    def __init__(self, native: Tensor) -> None:
        super().__init__()
        if native.ndim != 3 or not native.is_floating_point() or not torch.isfinite(native).all():
            raise ValueError("native reference must be finite floating [layers, tokens, features]")
        self.register_buffer("content", native.detach().cpu().float().contiguous())


def build_parameterizations(
    native: Tensor,
    decoder: Tensor,
    residual_up: Tensor,
    bias: Tensor,
    y_scale: Tensor,
    y_mean: Tensor,
) -> tuple[SpanCacheParameterization, FullCacheParameterization, NativeOracleReference, dict[str, Any]]:
    """Convenience fixture initialized from native projection; the runner does not use it."""

    basis, metadata = normalized_bases(decoder, residual_up)
    center, scale = affine_center_scale(bias, y_scale, y_mean)
    span = SpanCacheParameterization(native, basis, center, scale)
    full = FullCacheParameterization(span.content().detach(), center, scale)
    oracle = NativeOracleReference(native)
    return span, full, oracle, metadata


__all__ = [
    "FullCacheParameterization",
    "NativeOracleReference",
    "SpanCacheParameterization",
    "affine_center_scale",
    "build_parameterizations",
    "decode_span",
    "normalized_bases",
    "projected_coefficients",
]
