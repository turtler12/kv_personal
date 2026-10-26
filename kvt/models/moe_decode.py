"""Routed experts of one-token decode steps without host syncs (CUDA-graph capturable): bf16 experts run batched per
(token, expert) pair when few pairs, else every expert densely over the step's tokens; FP8 experts run the Triton
grouped kernel. Same math as transformers' per-expert loop up to float rounding; active only inside :func:`decode`.
"""

from __future__ import annotations

import contextlib
import types
from collections.abc import Iterator

import torch
from torch import Tensor, nn

_ON = [False]
BATCHED_SHARE = 4
"""bf16: batched (per pair) when token x top-k pairs <= experts / BATCHED_SHARE, else dense (B300: crossover ~S=4)."""


@contextlib.contextmanager
def decode() -> Iterator[None]:
    """Route every patched experts module through the capturable decode paths."""
    before, _ON[0] = _ON[0], True
    try:
        yield
    finally:
        _ON[0] = before


def is_experts(m: nn.Module) -> bool:
    """A transformers fused 3-D experts module (``use_experts_implementation``)."""
    return (getattr(getattr(m, "gate_up_proj", None), "ndim", 0) == 3 and hasattr(m, "has_gate")
            and getattr(getattr(m, "down_proj", None), "ndim", 0) == 3)


def install(model: nn.Module) -> int:
    """Patch every experts module of ``model`` (idempotent); returns how many were patched."""
    n = 0
    for m in model.modules():
        if is_experts(m) and "_kvt_experts_orig" not in m.__dict__:
            m._kvt_experts_orig = m.forward
            m.forward = types.MethodType(_forward, m)
            n += 1
    return n


def _forward(self: nn.Module, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
    if not _ON[0]:
        return self._kvt_experts_orig(hidden_states, top_k_index, top_k_weights)
    return experts_forward(self, hidden_states, top_k_index, top_k_weights)


def experts_forward(m: nn.Module, x: Tensor, index: Tensor, weights: Tensor) -> Tensor:
    """The decode path of experts module ``m`` on tokens ``x`` [S, d] routed to ``index`` / ``weights`` [S, k]."""
    if m.gate_up_proj.element_size() == 1:
        if getattr(m, "activation_scheme", "dynamic") == "static":
            return m._kvt_experts_orig(x, index, weights)
        from transformers.integrations.finegrained_fp8 import fp8_grouped_mm_experts_forward

        return fp8_grouped_mm_experts_forward(m, x, index, weights)
    if not m.has_gate or m.has_bias or getattr(m, "has_post_expert_norm", False):
        from transformers.integrations.moe import batched_mm_experts_forward

        return batched_mm_experts_forward(m, x, index, weights)
    if x.shape[0] * index.shape[-1] * BATCHED_SHARE <= m.num_experts:
        from transformers.integrations.moe import batched_mm_experts_forward

        return batched_mm_experts_forward(m, x, index, weights)
    return dense(m, x, index, weights)


def dense(m: nn.Module, x: Tensor, index: Tensor, weights: Tensor) -> Tensor:
    """Every local expert on every token (static shapes), summed with the routing weights in fp32; an index equal to
    ``num_experts`` (the expert-parallel sentinel) adds nothing."""
    up = m.gate_up_proj if m.is_transposed else m.gate_up_proj.transpose(1, 2)        # [E, d, 2I]
    down = m.down_proj if m.is_transposed else m.down_proj.transpose(1, 2)           # [E, I, d]
    h = m._apply_gate(torch.matmul(x, up))                                           # [E, S, I]
    y = torch.bmm(h, down)                                                           # [E, S, d]
    r = torch.zeros(x.shape[0], m.num_experts + 1, device=x.device, dtype=torch.float32)
    r.scatter_(1, index.long(), weights.float())
    return torch.einsum("esd,se->sd", y.float(), r[:, :m.num_experts]).to(x.dtype)
