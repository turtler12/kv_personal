"""Llama/Qwen half-split rotary position embedding helpers for KV caches."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, TypeAlias, cast

Tensor: TypeAlias = Any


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
        raise RuntimeError("PyTorch is required for real KV-transfer RoPE operations") from exc
    return cast(Any, module)


def _rotate_half_split(values: Tensor) -> Tensor:
    """Rotate ``[..., :d/2]`` and ``[..., d/2:]`` as Llama/Qwen RoPE pairs."""
    if values.shape[-1] % 2 != 0:
        raise ValueError("RoPE requires an even last dimension")
    half = values.shape[-1] // 2
    first = values[..., :half]
    second = values[..., half:]
    return _require_torch().cat((-second, first), dim=-1)


def _expand_half_angles(angles: Tensor, *, dim: int, name: str) -> Tensor:
    if angles.shape[-1] == dim:
        return angles
    if angles.shape[-1] == dim // 2:
        return _require_torch().cat((angles, angles), dim=-1)
    raise ValueError(f"{name} last dimension must be {dim} or {dim // 2}; got {angles.shape[-1]}")


def _canonical_angles(angles: Tensor, *, dim: int, seq_len: int, name: str) -> Tensor:
    """Return angles broadcastable to cache tensors shaped [batch, heads, seq, dim]."""
    angles = _expand_half_angles(angles, dim=dim, name=name)
    if angles.ndim == 1:
        if seq_len != 1:
            raise ValueError(f"1-D {name} can only be used when seq_len is 1")
        return angles.reshape(1, 1, 1, dim)
    if angles.ndim == 2:
        if angles.shape[0] != seq_len:
            raise ValueError(f"{name} seq dimension must be {seq_len}; got {angles.shape[0]}")
        return angles.reshape(1, 1, seq_len, dim)
    if angles.ndim == 3:
        if angles.shape[-2] != seq_len:
            raise ValueError(f"{name} seq dimension must be {seq_len}; got {angles.shape[-2]}")
        return angles.unsqueeze(1)
    if angles.ndim == 4:
        if angles.shape[-2] != seq_len:
            raise ValueError(f"{name} seq dimension must be {seq_len}; got {angles.shape[-2]}")
        return angles
    raise ValueError(f"{name} must have 1, 2, 3, or 4 dimensions")


def apply_rope(values: Tensor, cos: Tensor, sin: Tensor, *, inverse: bool = False) -> Tensor:
    """Apply Llama/Qwen half-split RoPE to cache tensors.

    Args:
        values: Tensor shaped ``[batch, heads, seq, dim]``.
        cos: Cosine angles with common shapes like ``[seq, dim]``,
            ``[seq, dim/2]``, ``[batch, seq, dim]``, or ``[batch, 1, seq, dim]``.
        sin: Sine angles with the same supported shape rules as ``cos``.
        inverse: When true, apply the exact inverse rotation by negating sine.

    Returns:
        A rotated tensor with the same shape, dtype, and device as ``values``.
    """
    torch = _require_torch()
    if values.ndim != 4:
        raise ValueError("values must be shaped [batch, heads, seq, dim]")
    if values.shape[-1] % 2 != 0:
        raise ValueError("RoPE requires an even last dimension")
    if cos.shape != sin.shape:
        raise ValueError("cos and sin must have the same shape")
    if not torch.is_floating_point(values):
        raise TypeError("values must be a floating-point tensor")
    dim = values.shape[-1]
    seq_len = values.shape[-2]
    cos = _canonical_angles(
        cos.to(device=values.device, dtype=values.dtype),
        dim=dim,
        seq_len=seq_len,
        name="cos",
    )
    sin = _canonical_angles(
        sin.to(device=values.device, dtype=values.dtype),
        dim=dim,
        seq_len=seq_len,
        name="sin",
    )
    if inverse:
        sin = -sin
    return (values * cos) + (_rotate_half_split(values) * sin)


def invert_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Remove Llama/Qwen half-split RoPE from cache tensors."""
    return apply_rope(values, cos, sin, inverse=True)


def inverse_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Alias for inverse Llama/Qwen half-split RoPE."""
    return invert_rope(values, cos, sin)


def remove_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Alias for inverse Llama/Qwen half-split RoPE."""
    return invert_rope(values, cos, sin)


def apply_rotary_pos_emb(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Alias matching common transformer helper naming."""
    return apply_rope(values, cos, sin)


def apply_llama_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Alias for forward Llama/Qwen half-split RoPE."""
    return apply_rope(values, cos, sin)


def invert_llama_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Alias for inverse Llama/Qwen half-split RoPE."""
    return invert_rope(values, cos, sin)
