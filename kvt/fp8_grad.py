"""Input gradients through a FROZEN fine-grained FP8 model (1018 GLM-5 pair, stage 2; transformers >= 5.15).

transformers' FP8 modules (``FP8Linear``, the eager ``FP8Experts`` loop) call ``integrations.finegrained_fp8.fp8_linear``
-- a Triton / DeepGEMM kernel with no backward. Stage 2 needs d loss / d input through the receiver (to the mapped
cache), never weight gradients. :func:`fp8_input_grads` swaps that function for :class:`_FP8Linear`: the forward is the
unchanged kernel call (bitwise the same output); the backward is ``grad_in = grad_out @ dequant(W)`` with ``W``
dequantised blockwise (``W[i, j] * scale_inv[i // bn, j // bk]``, the checkpoint's ``weight_scale_inv`` convention) in
float32 and cast to the gradient dtype. The weights / scales get no gradient.

Experts: the model's own experts forward (FP8 grouped_mm: one sorted grouped kernel per projection, no per-expert
Python loop or host syncs) is kept for EVERY pass -- teacher, held-out and student alike, so one kernel serves all of
them -- and wrapped in :class:`_ExpertsGrad`, whose backward recomputes each active expert's SwiGLU block in float32
with dequantised weights and returns d/d hidden_states and d/d routing weights (the router's gradient path), exactly
the derivatives of ``sum_e w_e * down_e(gate(gate_up_e(x)))``. (Until 2026-10-18 the block switched the experts to
the eager per-expert loop instead: same math, ~7x slower forwards.)
"""

from __future__ import annotations

import contextlib
import os
from typing import Any


def bwd_dtype() -> Any:
    """Matmul dtype of the backward passes (KVT_FP8_BWD_DTYPE: bf16 (default) -- the precision of the Qwen path, whose
    bf16 receiver backpropagates in bf16 with fp32 accumulation -- or fp32)."""
    import torch

    return torch.float32 if os.environ.get("KVT_FP8_BWD_DTYPE", "bf16") == "fp32" else torch.bfloat16


def dequant_fp8_block(weight: Any, scale_inv: Any, block_size: Any, dtype: Any = None) -> Any:
    """``weight`` [N, K] (float8) * per-block ``scale_inv`` [ceil(N/bn), ceil(K/bk)] -> float32 (or ``dtype``) [N, K];
    ``block_size`` None = one per-tensor scale."""
    import torch

    w = weight.to(torch.float32)
    s = scale_inv.to(torch.float32)
    if block_size is None or s.ndim == 0 or s.numel() == 1:
        out = w * s.reshape(())
    else:
        bn, bk = int(block_size[0]), int(block_size[1])
        n, k = int(w.shape[-2]), int(w.shape[-1])
        full = s.repeat_interleave(bn, dim=-2)[..., :n, :].repeat_interleave(bk, dim=-1)[..., :k]
        out = w * full
    return out if dtype is None else out.to(dtype)


class _FP8Linear:
    """autograd.Function factory around the original ``fp8_linear`` (built lazily: torch imported on use)."""

    _fn: Any = None

    @classmethod
    def get(cls, original: Any) -> Any:
        import torch

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, input: Any, weight: Any, scale_inv: Any, block_size: Any, bias: Any,
                        activation_scale: Any, allow_deepgemm: bool) -> Any:
                ctx.save_for_backward(weight, scale_inv)
                ctx.block_size = block_size
                with torch.no_grad():
                    return original(input, weight, scale_inv, block_size, bias, activation_scale, allow_deepgemm)

            @staticmethod
            def backward(ctx: Any, grad_out: Any) -> Any:
                weight, scale_inv = ctx.saved_tensors
                dt = bwd_dtype()
                w = dequant_fp8_block(weight, scale_inv, ctx.block_size, dt)
                grad_in = (grad_out.to(dt) @ w).to(grad_out.dtype)
                return grad_in, None, None, None, None, None, None

        return Fn

    @classmethod
    def wrap(cls, original: Any) -> Any:
        import torch

        fn = cls.get(original)

        def fp8_linear(input: Any, weight: Any, weight_scale_inv: Any, block_size: Any = None, bias: Any = None,
                       activation_scale: Any = None, allow_deepgemm: bool = True) -> Any:
            if not (torch.is_grad_enabled() and input.requires_grad):
                return original(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)
            return fn.apply(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)

        fp8_linear.__wrapped__ = original
        return fp8_linear


def _moe_modules(model: Any) -> list:
    return [m for m in model.modules() if type(m).__name__.endswith("MoE")]


def _experts_modules(model: Any) -> list:
    """Modules holding stacked expert weights (``gate_up_proj`` [E, 2I, H], ``down_proj`` [E, H, I])."""
    return [m for m in model.modules() if getattr(getattr(m, "gate_up_proj", None), "ndim", 0) == 3
            and getattr(getattr(m, "down_proj", None), "ndim", 0) == 3]


def _expert_weights(mod: Any, e: int, dtype: Any) -> tuple[Any, Any]:
    """(gate_up [2I, H], down [H, I]) of expert ``e`` in ``dtype`` (FP8: blockwise dequantised in float32 first)."""
    gu, dn = mod.gate_up_proj[e], mod.down_proj[e]
    if gu.element_size() == 1:
        bs = getattr(mod, "block_size", None)
        return (dequant_fp8_block(gu, mod.gate_up_proj_scale_inv[e], bs, dtype),
                dequant_fp8_block(dn, mod.down_proj_scale_inv[e], bs, dtype))
    return gu.to(dtype), dn.to(dtype)


def _gate(mod: Any, gate_up: Any) -> Any:
    if hasattr(mod, "_apply_gate"):
        return mod._apply_gate(gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return mod.act_fn(g) * u


class _ExpertsGrad:
    """autograd.Function factory (torch imported on use): forward = the experts module's own forward (no grad);
    backward = per active expert, the float32 recompute of ``h = down(gate(gate_up(x)))`` -> d hidden (sum over the
    token's experts of w * dh/dx) and d routing weight (<grad_out, h>)."""

    fn: Any = None

    @classmethod
    def get(cls) -> Any:
        if cls.fn is not None:
            return cls.fn
        import torch

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, hidden: Any, weights: Any, index: Any, mod: Any, fwd: Any) -> Any:
                ctx.mod = mod
                ctx.save_for_backward(hidden, weights, index)
                with torch.no_grad():
                    return fwd(hidden, index, weights)

            @staticmethod
            def backward(ctx: Any, grad_out: Any) -> Any:
                hidden, weights, index = ctx.saved_tensors
                mod = ctx.mod
                k = int(index.shape[-1])
                flat = index.reshape(-1)
                order = torch.argsort(flat, stable=True)
                counts = torch.bincount(flat, minlength=int(mod.gate_up_proj.shape[0])).tolist()
                tok, slot = order // k, order % k
                dt = bwd_dtype()
                go = grad_out.to(dt)
                dx = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
                dw = torch.zeros(weights.shape, dtype=torch.float32, device=weights.device)
                start = 0
                for e, c in enumerate(counts):
                    if c == 0 or e >= mod.gate_up_proj.shape[0]:
                        start += c
                        continue
                    t, sl = tok[start:start + c], slot[start:start + c]
                    start += c
                    w_gu, w_dn = _expert_weights(mod, e, dt)
                    with torch.enable_grad():
                        xe = hidden[t].to(dt).detach().requires_grad_(True)
                        h = _gate(mod, xe @ w_gu.T) @ w_dn.T
                        gh = (go[t].to(torch.float32) * weights[t, sl].to(torch.float32).unsqueeze(-1)).to(dt)
                        (gx,) = torch.autograd.grad(h, xe, gh)
                    dx.index_add_(0, t, gx.to(torch.float32))
                    dw[t, sl] = (go[t].to(torch.float32) * h.detach().to(torch.float32)).sum(-1)
                return dx.to(hidden.dtype), dw.to(weights.dtype), None, None, None

        cls.fn = Fn
        return Fn


def patch_experts_grad(model: Any) -> list:
    """Wrap every experts module's forward (its configured implementation, e.g. FP8 grouped_mm) in
    :class:`_ExpertsGrad` when a gradient is needed; returns [(module, previous instance forward or None)]."""
    import torch

    fn = _ExpertsGrad.get()
    saved = []
    for m in _experts_modules(model):
        prev = m.__dict__.get("forward")
        fwd = m.forward  # the configured implementation (bound; the decorator's dispatcher)

        def forward(hidden: Any, top_k_index: Any, top_k_weights: Any, _m: Any = m, _f: Any = fwd) -> Any:
            if torch.is_grad_enabled() and (hidden.requires_grad or top_k_weights.requires_grad):
                return fn.apply(hidden, top_k_weights, top_k_index, _m, _f)
            return _f(hidden, top_k_index, top_k_weights)

        forward._kvt_experts_grad = True
        m.forward = forward
        saved.append((m, prev))
    return saved


def _unpatch(saved: list) -> None:
    for m, prev in saved:
        if prev is None:
            m.__dict__.pop("forward", None)
        else:
            m.forward = prev


def _check_grad_fn(module: Any, args: Any, output: Any) -> None:
    """Forward hook on a MoE block inside :func:`fp8_input_grads`: with grad on and a grad-requiring input, the output
    must carry a grad_fn (else a kernel without backward slipped through and the map would get no gradient)."""
    import torch

    x = args[0] if args else None
    out = output[0] if isinstance(output, tuple) else output
    if torch.is_grad_enabled() and x is not None and x.requires_grad and out.grad_fn is None:
        raise RuntimeError(f"{type(module).__name__}: output has no grad_fn under fp8_input_grads")


@contextlib.contextmanager
def fp8_input_grads(model: Any = None) -> Any:
    """Within the block, transformers' FP8 linears pass input gradients and ``model``'s experts keep their configured
    forward kernel for every pass with :class:`_ExpertsGrad` backward (see the module docstring) -- asserted: every
    experts module is wrapped and every MoE block's output carries a grad_fn when its input requires grad."""
    from transformers.integrations import finegrained_fp8 as f8

    original = f8.fp8_linear
    if getattr(original, "__wrapped__", None) is not None:  # nested: already wrapped
        yield
        return
    saved, hooks = [], []
    if model is not None:
        saved = patch_experts_grad(model)
        missing = [m for m in _experts_modules(model) if not getattr(m.forward, "_kvt_experts_grad", False)]
        if missing:
            raise RuntimeError(f"fp8_input_grads: {len(missing)} experts modules not wrapped")
        hooks = [m.register_forward_hook(_check_grad_fn) for m in _moe_modules(model)]
    f8.fp8_linear = _FP8Linear.wrap(original)
    try:
        yield
    finally:
        f8.fp8_linear = original
        for h in hooks:
            h.remove()
        _unpatch(saved)


def experts_implementation(model: Any) -> Any:
    """The model's experts implementation as transformers resolved it (``config._experts_implementation``)."""
    cfg = model.config
    return getattr(cfg, "_experts_implementation_internal", None) or getattr(cfg, "_experts_implementation", None)


def fp8_kernel_check(model: Any, x_rows: int = 4) -> dict:
    """GPU check on the REAL weights: for the first FP8Linear and the first FP8Experts expert of ``model``,
    ``x @ dequant(W).T`` (float32) vs the kernel's ``fp8_linear(x, W)`` on random bf16 x -- relative error, the scale
    dtype (fp32 vs ue8m0) and the block size."""
    import torch
    from transformers.integrations import finegrained_fp8 as f8

    out: dict = {}
    for name, mod in model.named_modules():
        if "linear" not in out and isinstance(mod, f8.FP8Linear) and mod.weight.element_size() == 1:
            w, s = mod.weight, mod.weight_scale_inv
            x = torch.randn(x_rows, w.shape[1], device=w.device, dtype=torch.bfloat16)
            y = f8.fp8_linear(x, w, s, mod.block_size).float()
            ref = x.float() @ dequant_fp8_block(w, s, mod.block_size).T
            out["linear"] = {"module": name, "scale_dtype": str(s.dtype), "block": list(mod.block_size or []),
                             "rel_err": float((y - ref).norm() / ref.norm())}
        if "expert" not in out and isinstance(mod, f8.FP8Experts):
            w = mod.gate_up_proj[0] if mod.has_gate else mod.up_proj[0]
            s = mod.gate_up_proj_scale_inv[0] if mod.has_gate else mod.up_proj_scale_inv[0]
            x = torch.randn(x_rows, w.shape[1], device=w.device, dtype=torch.bfloat16)
            y = f8.fp8_linear(x, w, s, mod.block_size).float()
            ref = x.float() @ dequant_fp8_block(w, s, mod.block_size).T
            out["expert"] = {"module": f"{name}[0].gate_up", "scale_dtype": str(s.dtype),
                             "block": list(mod.block_size or []), "rel_err": float((y - ref).norm() / ref.norm())}
        if "linear" in out and "expert" in out:
            break
    return out
