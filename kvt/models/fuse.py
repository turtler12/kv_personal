"""Fused element-wise work of every CUDA forward (stage-1 capture, stage-2 teacher / student, eval prefills).

An eager decoder layer spends a quarter to a third of a 32k prefill on unfused element-wise kernels between the GEMMs
and the attention: RMSNorm's float32 round trip, RoPE's ``rotate_half`` copies and the MLP's ``silu(gate) * up``.
:func:`fuse_elementwise` compiles exactly those pieces with ``torch.compile(dynamic=True)``: every ``*RMSNorm`` module
(layer norms, Qwen3 ``q_norm`` / ``k_norm``, the final norm, MLA's latent norms), every ``*MLP`` module (dense MLPs and
MoE shared experts; routed experts are ``*Experts`` modules and stay eager) and the modeling module's RoPE functions.
Modules holding FP8 weights stay eager (their kernels are swapped at run time for stage-2 backward). Each original
function is compiled once per process (shared by every layer, model and length). Whole decoder layers are not
compiled: attention is already one fused kernel, and the whole-layer graph measured slower.

Exact: the same float32 / bf16 ops in the same order, inside fused kernels (measured no further from a float32 model
than eager: ``tests/perf_eq/stage1_r3_gpu_check.py``). CPU models (tests, CPU runs) stay eager, and the RoPE wrapper
takes the compiled path only for CUDA tensors. A captured CUDA graph (graphed decode) replays the fused kernels with no
dispatch cost; an eager decode step (MLA, MoE, multi-GPU states) runs inside :func:`eager`, because there the compiled
wrappers' per-call dispatch (about 70 us each) costs more than the fusion saves on one-token steps.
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
_EAGER = [False]   # inside :func:`eager`


@contextlib.contextmanager
def eager() -> Iterator[None]:
    """Run the fused pieces as their original eager code (one-token eager decode steps: module doc)."""
    before, _EAGER[0] = _EAGER[0], True
    try:
        yield
    finally:
        _EAGER[0] = before


@functools.cache
def _compiled(fn: Callable[..., Any]) -> Callable[..., Any]:
    """One dynamic-shape compile of ``fn`` per process. Dynamo keys its graphs on the device and grad mode too, so the
    recompile limit grows with the visible GPUs (a model spread over 8 GPUs must not fall back to eager)."""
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
    """``mod.forward`` as a closure that passes ``mod`` explicitly: an enclosing compile inlines a compiled function
    called with explicit arguments, but not one bound as a method."""
    plain = type(mod).forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        return (plain if _EAGER[0] else compiled)(mod, *args, **kwargs)

    return forward


def fuse_elementwise(model: nn.Module) -> None:
    """Compile ``model``'s RMSNorms, MLPs and RoPE functions for CUDA (module doc); idempotent. A model with no CUDA
    parameter, or on a device where a compiled RMSNorm fails its once-per-process check against eager
    (``kvt.models.kernels``: Inductor / Triton cannot build for it), is left as it is."""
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
    """``kvt.models.kernels`` check: a dynamic-shape compiled RMSNorm on ``dev`` matches eager."""
    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(0)
    x, w = torch.randn(3, 5, 256, generator=gen).to(dev, torch.bfloat16), torch.randn(256).to(dev, torch.bfloat16)
    with torch.inference_mode(False):
        got = torch.compile(_rms, dynamic=True)(x, w)
    return close(got, _rms(x, w), 2e-2)
