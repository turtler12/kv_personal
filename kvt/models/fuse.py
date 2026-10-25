"""Fused element-wise work of every CUDA forward: ``torch.compile(dynamic=True)`` of RMSNorms, MLPs and RoPE functions.

Exact: same ops in the same order, inside fused kernels. CPU models, FP8-weight modules and routed experts stay eager;
one-token eager decode steps run inside :func:`eager`, where per-call dispatch costs more than fusion saves.
"""

from __future__ import annotations

import contextlib
import functools
import sys
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn

ROPE_FUNCTIONS = ("apply_rotary_pos_emb", "apply_rotary_pos_emb_interleave")
"""The modeling-module globals the families' attention calls for RoPE."""
FUSED_SUFFIXES = ("RMSNorm", "MLP")
_PLAIN = (torch.bfloat16, torch.float16, torch.float32)
_EAGER = [False]


@contextlib.contextmanager
def eager() -> Iterator[None]:
    """Run the fused pieces as their original eager code."""
    before, _EAGER[0] = _EAGER[0], True
    try:
        yield
    finally:
        _EAGER[0] = before


@functools.cache
def _compiled(fn: Callable[..., Any]) -> Callable[..., Any]:
    """One dynamic-shape compile of ``fn`` per process; the recompile limit scales with the GPU count."""
    cfg = torch._dynamo.config
    cfg.recompile_limit = max(cfg.recompile_limit, 8 * max(1, torch.cuda.device_count()))
    return torch.compile(fn, dynamic=True)


def _cuda_only(fn: Callable[..., Any]) -> Callable[..., Any]:
    compiled = _compiled(fn)

    @functools.wraps(fn)
    def call(q: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        return (compiled if q.is_cuda and not _EAGER[0] else fn)(q, *args, **kwargs)

    call.kvt_fused = True    # type: ignore[attr-defined]
    return call


def _bound(compiled: Callable[..., Any], mod: nn.Module) -> Callable[..., Any]:
    """``mod.forward`` as a closure passing ``mod`` explicitly, so an enclosing compile can inline it."""
    plain = type(mod).forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        return (plain if _EAGER[0] else compiled)(mod, *args, **kwargs)

    return forward


def fuse_elementwise(model: nn.Module) -> None:
    """Compile ``model``'s RMSNorms, MLPs and RoPE functions for CUDA; idempotent, no-op if compile fails its check."""
    from kvt.models.kernels import decide

    dev = next((p.device for p in model.parameters() if p.is_cuda), None)
    if dev is None or not decide("inductor fusion", dev, _check_compile):
        return
    for mod in model.modules():
        params = list(mod.parameters())
        if (type(mod).__name__.endswith(FUSED_SUFFIXES) and "forward" not in vars(mod) and params
                and all(p.is_cuda and p.dtype in _PLAIN for p in params)):
            mod.forward = _bound(_compiled(type(mod).forward), mod)
    modeling = sys.modules[type(model).__module__]
    for name in ROPE_FUNCTIONS:
        fn = getattr(modeling, name, None)
        if fn is not None and not getattr(fn, "kvt_fused", False):
            setattr(modeling, name, _cuda_only(fn))


def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    h = x.float()
    return w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def _check_compile(dev: torch.device) -> str | None:
    """A dynamic-shape compiled RMSNorm on ``dev`` matches eager."""
    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(0)
    x, w = torch.randn(3, 5, 256, generator=gen).to(dev, torch.bfloat16), torch.randn(256).to(dev, torch.bfloat16)
    with torch.inference_mode(False):
        got = torch.compile(_rms, dynamic=True)(x, w)
    return close(got, _rms(x, w), 2e-2)
