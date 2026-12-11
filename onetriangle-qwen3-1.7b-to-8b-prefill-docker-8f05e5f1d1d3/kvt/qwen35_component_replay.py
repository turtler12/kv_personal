"""Pure functions: affine DeltaNet component mapping + native recurrence replay.

``results/qwen35-deltanet-components-20261020/README.md`` found that the
token-level Gated DeltaNet update variables (``k``, ``v``, ``beta``, ``g``)
are far more linearly mappable cross-model than the accumulated recurrent
state, but mapping them is only useful if they can be replayed through the
target's native recurrence. This module is that minimal replay path:

- :func:`fit_affine_component_map` / :func:`apply_affine_component_map` learn
  and apply one affine (bias + weight) map from a source-layer band of one
  per-token component variable to one target layer's heads, reusing the
  trace-scaled ridge convention of :mod:`kvt.qwen35_fit`.
- :func:`gated_delta_net_recurrence` sequentially replays the official
  Qwen3.5/Qwen3.8 Gated DeltaNet recurrence over a full token prefix::

      S_t = exp(g_t) * S_(t-1)
      error_t = v_t - k_t^T S_t
      S_t = S_t + beta_t * k_t * error_t^T

  to construct the accumulated ``recurrent_state``.
- :func:`replay_target_layer` composes both: map ``k``/``v``/``beta``/``g``
  for one target layer from a source-layer band, then replay the recurrence.

No artifact class, serving hook, or save/load format is defined here; this is
the component-mapping and recurrence-replay math only.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

COMPONENT_VARIABLES = ("k", "v", "beta", "g")


def _torch() -> Any:
    import torch

    return torch


def fit_affine_component_map(sources: Sequence[Any], target: Any, *, alpha: float = 1e-2) -> dict[str, Any]:
    """Fit one affine map from a source-layer band to one target layer, per component.

    ``sources`` are ``[batch, sequence, source_heads, *trailing]`` tensors for
    one component variable (one per source layer in the band); ``target`` is
    the paired ``[batch, sequence, target_heads, *trailing]`` tensor. Rows are
    tokens (and, for vector components, trailing coordinates); columns are
    ``len(sources) * source_heads`` stacked source heads. Returns a dict with
    ``weight`` (``[len(sources) * source_heads, target_heads]``), ``bias``
    (``[target_heads]``), and float64 fit diagnostics.
    """

    torch = _torch()
    if not sources:
        raise ValueError("fit_affine_component_map needs at least one source tensor")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    shape = tuple(sources[0].shape)
    if len(shape) < 3:
        raise ValueError(f"component tensors must be [batch, sequence, heads, *trailing], got {shape}")
    if any(tuple(tensor.shape) != shape for tensor in sources):
        raise ValueError("source tensors must share one shape across the band")
    if tuple(target.shape[:2]) != tuple(shape[:2]) or tuple(target.shape[3:]) != tuple(shape[3:]):
        raise ValueError(
            f"target batch/sequence/trailing axes {tuple(target.shape)} do not match source axes {shape}"
        )

    band, source_heads = len(sources), shape[2]
    target_heads = target.shape[2]
    stacked = torch.stack([tensor.detach().double() for tensor in sources], dim=2)
    trailing = list(range(4, stacked.ndim))
    x = stacked.permute(0, 1, *trailing, 2, 3).reshape(-1, band * source_heads)
    target_trailing = list(range(3, target.ndim))
    y = target.detach().double().permute(0, 1, *target_trailing, 2).reshape(-1, target_heads)
    if x.shape[0] != y.shape[0]:  # pragma: no cover - defensive, implied by shape checks above
        raise ValueError("source and target row counts differ")

    x_mean, y_mean = x.mean(dim=0, keepdim=True), y.mean(dim=0, keepdim=True)
    xc, yc = x - x_mean, y - y_mean
    xx, xy = xc.T @ xc, xc.T @ yc
    scale = float(torch.trace(xx).item()) / max(xx.shape[0], 1)
    system = xx.clone()
    system.diagonal().add_(alpha * max(scale, torch.finfo(torch.float64).tiny))
    try:
        weight64 = torch.linalg.solve(system, xy)
        solver = "solve"
    except RuntimeError:
        weight64 = torch.linalg.pinv(system) @ xy
        solver = "pinv"
    bias64 = y_mean - x_mean @ weight64
    prediction = x @ weight64 + bias64
    residual = prediction - y
    sse = float((residual * residual).sum().item())
    sst = float(((y - y_mean) ** 2).sum().item())

    return {
        "weight": weight64.to(torch.float32),
        "bias": bias64.reshape(-1).to(torch.float32),
        "rows": int(x.shape[0]),
        "input_heads": band * source_heads,
        "output_heads": target_heads,
        "alpha": float(alpha),
        "solver": solver,
        "train_nrmse": (sse / max(sst, torch.finfo(torch.float64).tiny)) ** 0.5,
    }


def apply_affine_component_map(sources: Sequence[Any], weight: Any, bias: Any) -> Any:
    """Apply a fitted affine map to a new source-layer band of one component variable.

    ``sources`` are ``[batch, sequence, source_heads, *trailing]`` tensors in
    the same band order used to fit ``weight``/``bias``. Returns
    ``[batch, sequence, target_heads, *trailing]``.
    """

    torch = _torch()
    if not sources:
        raise ValueError("apply_affine_component_map needs at least one source tensor")
    shape = tuple(sources[0].shape)
    if len(shape) < 3:
        raise ValueError(f"component tensors must be [batch, sequence, heads, *trailing], got {shape}")
    if any(tuple(tensor.shape) != shape for tensor in sources):
        raise ValueError("source tensors must share one shape across the band")
    band, source_heads = len(sources), shape[2]
    if weight.ndim != 2 or weight.shape[0] != band * source_heads:
        raise ValueError(f"weight is {tuple(weight.shape)}, expected ({band * source_heads}, target_heads)")
    target_heads = weight.shape[1]
    if bias.ndim != 1 or bias.shape[0] != target_heads:
        raise ValueError(f"bias is {tuple(bias.shape)}, expected ({target_heads},)")

    work_dtype = weight.dtype
    stacked = torch.stack([tensor.to(dtype=work_dtype) for tensor in sources], dim=2)
    flat = stacked.flatten(2, 3)
    output = torch.einsum("bti...,io->bto...", flat, weight.to(device=flat.device))
    bias_shape = (1, 1, target_heads) + (1,) * (output.ndim - 3)
    return output + bias.to(device=output.device, dtype=output.dtype).reshape(bias_shape)


def gated_delta_net_recurrence(
    k: Any,
    v: Any,
    beta: Any,
    g: Any,
    *,
    initial_state: Any | None = None,
    return_trace: bool = False,
) -> Any:
    """Sequentially replay the Gated DeltaNet recurrence over a full token prefix.

    ``k``/``v`` are ``[batch, sequence, heads, key_dim]``/``[batch, sequence,
    heads, value_dim]``; ``beta``/``g`` are ``[batch, sequence, heads]``. The
    returned (and optional ``initial_state``) ``recurrent_state`` is
    ``[batch, heads, key_dim, value_dim]``.

    With ``return_trace=True``, also returns every intermediate state as
    ``[batch, sequence, heads, key_dim, value_dim]`` (the final state equals
    ``trace[:, -1]``).
    """

    torch = _torch()
    if k.ndim != 4:
        raise ValueError(f"k must be [batch, sequence, heads, key_dim], got {tuple(k.shape)}")
    if v.ndim != 4:
        raise ValueError(f"v must be [batch, sequence, heads, value_dim], got {tuple(v.shape)}")
    if beta.ndim != 3 or g.ndim != 3:
        raise ValueError("beta and g must be [batch, sequence, heads]")
    batch, sequence, heads, key_dim = k.shape
    if sequence < 1:
        raise ValueError("gated_delta_net_recurrence needs at least one token")
    if tuple(v.shape[:3]) != (batch, sequence, heads):
        raise ValueError(f"v batch/sequence/heads {tuple(v.shape[:3])} != k's {(batch, sequence, heads)}")
    value_dim = v.shape[-1]
    if tuple(beta.shape) != (batch, sequence, heads) or tuple(g.shape) != (batch, sequence, heads):
        raise ValueError(
            f"beta/g must be {(batch, sequence, heads)}, got {tuple(beta.shape)} and {tuple(g.shape)}"
        )

    compute_dtype = torch.float32 if k.dtype in (torch.float16, torch.bfloat16) else k.dtype
    k_, v_, beta_, g_ = (tensor.to(compute_dtype) for tensor in (k, v, beta, g))
    if initial_state is None:
        state = k_.new_zeros((batch, heads, key_dim, value_dim))
    else:
        if tuple(initial_state.shape) != (batch, heads, key_dim, value_dim):
            raise ValueError(
                f"initial_state must be {(batch, heads, key_dim, value_dim)}, got {tuple(initial_state.shape)}"
            )
        state = initial_state.to(compute_dtype).clone()

    trace: list[Any] = []
    for step in range(sequence):
        decay = g_[:, step].exp().unsqueeze(-1).unsqueeze(-1)
        state = decay * state
        prediction = torch.einsum("bhk,bhkv->bhv", k_[:, step], state)
        error = v_[:, step] - prediction
        state = state + beta_[:, step].unsqueeze(-1).unsqueeze(-1) * torch.einsum(
            "bhk,bhv->bhkv", k_[:, step], error
        )
        if return_trace:
            trace.append(state)

    final = state.to(k.dtype)
    if not return_trace:
        return final
    return final, torch.stack(trace, dim=1).to(k.dtype)


def fit_target_layer_maps(
    source_by_variable: Mapping[str, Sequence[Any]],
    target_by_variable: Mapping[str, Any],
    *,
    alpha: float = 1e-2,
) -> dict[str, dict[str, Any]]:
    """Fit one affine map per component variable (``k``/``v``/``beta``/``g``) for one target layer."""

    missing = [name for name in COMPONENT_VARIABLES if name not in source_by_variable or name not in target_by_variable]
    if missing:
        raise KeyError(f"missing component variable(s) for target-layer fit: {missing}")
    return {
        variable: fit_affine_component_map(source_by_variable[variable], target_by_variable[variable], alpha=alpha)
        for variable in COMPONENT_VARIABLES
    }


def replay_target_layer(
    source_by_variable: Mapping[str, Sequence[Any]],
    fitted: Mapping[str, Mapping[str, Any]],
    *,
    initial_state: Any | None = None,
    return_trace: bool = False,
) -> Any:
    """Map ``k``/``v``/``beta``/``g`` for one target layer, then replay the recurrence.

    ``fitted`` is the per-variable output of :func:`fit_target_layer_maps`
    (or any mapping with the same ``weight``/``bias`` keys).
    """

    missing = [name for name in COMPONENT_VARIABLES if name not in fitted or name not in source_by_variable]
    if missing:
        raise KeyError(f"missing component variable(s) for target-layer replay: {missing}")
    predicted = {
        variable: apply_affine_component_map(
            source_by_variable[variable], fitted[variable]["weight"], fitted[variable]["bias"]
        )
        for variable in COMPONENT_VARIABLES
    }
    return gated_delta_net_recurrence(
        predicted["k"],
        predicted["v"],
        predicted["beta"],
        predicted["g"],
        initial_state=initial_state,
        return_trace=return_trace,
    )


def apply_component_affine(
    sources: Sequence[Any],
    weight: Any,
    *,
    x_mean: Any | None = None,
    y_mean: Any | None = None,
    compute_dtype: Any | None = None,
) -> Any:
    """Apply the centered affine representation used by the diagnostic fitter."""

    if weight.ndim != 2:
        raise ValueError("component weight must be a matrix")
    dtype = compute_dtype or weight.dtype
    weight = weight.to(dtype=dtype)
    if x_mean is None:
        x_mean = weight.new_zeros((1, weight.shape[0]))
    if y_mean is None:
        y_mean = weight.new_zeros((1, weight.shape[1]))
    bias = y_mean.to(weight).reshape(-1) - x_mean.to(weight).reshape(-1) @ weight
    return apply_affine_component_map(sources, weight, bias)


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
    """Replay the Transformers reference recurrence and return output plus state."""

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
    return delta.square().sum() / target.float().square().sum().clamp_min(eps)


__all__ = [
    "COMPONENT_VARIABLES",
    "apply_component_affine",
    "apply_affine_component_map",
    "fit_affine_component_map",
    "fit_target_layer_maps",
    "gated_delta_net_recurrence",
    "relative_frobenius_loss",
    "replay_gated_delta_rule",
    "replay_target_layer",
]
