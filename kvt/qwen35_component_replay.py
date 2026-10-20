"""Structured component mapping and exact Qwen3.5 gated-DeltaNet replay.

This module is dependency-light apart from PyTorch.  It intentionally mirrors the
Transformers reference recurrence so component-level mapper experiments can be
validated without relying on a fused kernel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _torch() -> Any:
    import torch

    return torch


def apply_component_affine(
    sources: Sequence[Any],
    weight: Any,
    *,
    x_mean: Any | None = None,
    y_mean: Any | None = None,
    compute_dtype: Any | None = None,
) -> Any:
    """Map component heads while sharing one map across tokens and cell coordinates.

    Each source tensor must be either ``[B, T, H]`` for a scalar gate or
    ``[B, T, H, D]`` for a vector component. ``weight`` has shape
    ``[len(sources) * H_source, H_target]``.  This is the same structured
    head-mixing geometry used by the existing stage-one recurrent mapper.
    """

    torch = _torch()
    if not sources:
        raise ValueError("component mapping requires at least one source tensor")
    shape = tuple(sources[0].shape)
    if len(shape) not in (3, 4):
        raise ValueError(f"component tensor must be [B,T,H] or [B,T,H,D], got {shape}")
    if any(tuple(value.shape) != shape for value in sources):
        raise ValueError("component source shapes differ")
    source_heads = shape[2]
    if weight.ndim != 2:
        raise ValueError("component weight must be a matrix")
    expected = (len(sources) * source_heads, weight.shape[1])
    if tuple(weight.shape) != expected:
        raise ValueError(
            f"component weight is {tuple(weight.shape)}, expected {expected}"
        )

    work_dtype = compute_dtype or weight.dtype
    device = weight.device
    stacked = torch.stack(
        [value.to(device=device, dtype=work_dtype) for value in sources], dim=2
    )
    if len(shape) == 4:
        # [B,T,band,H,D] -> [B,T,D,band*H], then restore [B,T,H_target,D].
        features = stacked.permute(0, 1, 4, 2, 3).flatten(-2)
    else:
        features = stacked.flatten(2, 3)

    if x_mean is not None:
        x_mean = x_mean.to(device=device, dtype=work_dtype)
        if tuple(x_mean.shape) not in ((features.shape[-1],), (1, features.shape[-1])):
            raise ValueError("component x_mean has incompatible shape")
        features = features - x_mean
    output = features @ weight.to(dtype=work_dtype)
    if y_mean is not None:
        y_mean = y_mean.to(device=device, dtype=work_dtype)
        if tuple(y_mean.shape) not in ((output.shape[-1],), (1, output.shape[-1])):
            raise ValueError("component y_mean has incompatible shape")
        output = output + y_mean

    if len(shape) == 4:
        output = output.permute(0, 1, 3, 2).contiguous()
    return output


def replay_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    *,
    initial_state: Any | None = None,
    normalize_qk: bool = True,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Replay the exact reference gated-delta recurrence in FP32.

    Inputs use Transformers' public layout: Q/K/V are ``[B,T,H,D]`` and gates
    are ``[B,T,H]``. The returned output has ``[B,T,H,D_v]`` and the final
    recurrent state has ``[B,H,D_k,D_v]``.
    """

    torch = _torch()
    for name, tensor in (("query", query), ("key", key), ("value", value)):
        if tensor.ndim != 4:
            raise ValueError(f"{name} must be [B,T,H,D], got {tuple(tensor.shape)}")
    if query.shape[:3] != key.shape[:3] or key.shape[:3] != value.shape[:3]:
        raise ValueError("query, key, and value batch/token/head geometry differs")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key dimensions differ")
    expected_gate = tuple(value.shape[:3])
    if tuple(g.shape) != expected_gate or tuple(beta.shape) != expected_gate:
        raise ValueError(f"g and beta must both have shape {expected_gate}")
    if not all(torch.isfinite(tensor).all() for tensor in (query, key, value, g, beta)):
        raise ValueError("DeltaNet replay inputs must be finite")

    original_dtype = query.dtype
    q = query.transpose(1, 2).float().contiguous()
    k = key.transpose(1, 2).float().contiguous()
    v = value.transpose(1, 2).float().contiguous()
    decay = g.transpose(1, 2).float().contiguous()
    step = beta.transpose(1, 2).float().contiguous()
    if normalize_qk:
        q = torch.nn.functional.normalize(q, dim=-1, eps=eps)
        k = torch.nn.functional.normalize(k, dim=-1, eps=eps)
    q = q / (q.shape[-1] ** 0.5)

    state_shape = (q.shape[0], q.shape[1], q.shape[-1], v.shape[-1])
    if initial_state is None:
        state = torch.zeros(state_shape, device=v.device, dtype=torch.float32)
    else:
        if tuple(initial_state.shape) != state_shape:
            raise ValueError(
                f"initial state is {tuple(initial_state.shape)}, expected {state_shape}"
            )
        state = initial_state.to(device=v.device, dtype=torch.float32)
        if not torch.isfinite(state).all():
            raise ValueError("initial recurrent state must be finite")

    outputs = []
    for token in range(q.shape[2]):
        q_t, k_t, v_t = q[:, :, token], k[:, :, token], v[:, :, token]
        state = state * decay[:, :, token].exp()[..., None, None]
        prediction = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - prediction) * step[:, :, token].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))

    output = torch.stack(outputs, dim=2).transpose(1, 2).contiguous()
    return output.to(original_dtype), state


def relative_frobenius_loss(prediction: Any, target: Any, *, eps: float = 1e-8) -> Any:
    """Squared Frobenius error divided by target energy."""

    torch = _torch()
    if tuple(prediction.shape) != tuple(target.shape):
        raise ValueError("prediction and target shapes differ")
    if eps <= 0:
        raise ValueError("eps must be positive")
    delta = prediction.float() - target.float()
    denominator = target.float().square().sum().clamp_min(eps)
    return torch.sum(delta.square()) / denominator
