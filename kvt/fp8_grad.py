"""Input gradients through a FROZEN fine-grained FP8 model (1018 GLM-5 pair, stage 2; transformers >= 5.15).

transformers' FP8 modules (``FP8Linear``, the eager ``FP8Experts`` loop) call ``integrations.finegrained_fp8.fp8_linear``
-- a Triton / DeepGEMM kernel with no backward. Stage 2 needs d loss / d input through the receiver (to the mapped
cache), never weight gradients. :func:`fp8_input_grads` swaps that function for :class:`_FP8Linear`: the forward is the
unchanged kernel call (bitwise the same output); the backward is ``grad_in = grad_out @ dequant(W)`` with ``W``
dequantised blockwise (``W[i, j] * scale_inv[i // bn, j // bk]``, the checkpoint's ``weight_scale_inv`` convention) in
float32 and cast to the gradient dtype. The weights / scales get no gradient. The grouped / batched expert kernels
(``FP8ExpertsInterface``) have no such hook, so the block also switches the model's experts implementation to
``"eager"`` (restored on exit).
"""

from __future__ import annotations

import contextlib
from typing import Any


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
                w = dequant_fp8_block(weight, scale_inv, ctx.block_size)
                grad_in = (grad_out.to(torch.float32) @ w).to(grad_out.dtype)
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


def _check_grad_fn(module: Any, args: Any, output: Any) -> None:
    """Forward hook on a MoE block inside :func:`fp8_input_grads`: with grad on and a grad-requiring input, the output
    must carry a grad_fn (else a kernel without backward slipped through and the map would get no gradient)."""
    import torch

    x = args[0] if args else None
    out = output[0] if isinstance(output, tuple) else output
    if torch.is_grad_enabled() and x is not None and x.requires_grad and out.grad_fn is None:
        raise RuntimeError(f"{type(module).__name__}: output has no grad_fn under fp8_input_grads (experts "
                           f"implementation {getattr(module, 'config', None) and getattr(module.config, '_experts_implementation', None)!r})")


@contextlib.contextmanager
def fp8_input_grads(model: Any = None) -> Any:
    """Within the block, transformers' FP8 linears pass input gradients (see the module docstring); ``model`` (if
    given) runs its experts eagerly so every expert matmul goes through ``fp8_linear`` -- asserted: the experts
    implementation reads "eager" and every MoE block's output carries a grad_fn when its input requires grad."""
    from transformers.integrations import finegrained_fp8 as f8

    original = f8.fp8_linear
    if getattr(original, "__wrapped__", None) is not None:  # nested: already wrapped
        yield
        return
    prev_impl, hooks = None, []
    if model is not None and hasattr(model, "set_experts_implementation") and _moe_modules(model):
        prev_impl = experts_implementation(model)
        model.set_experts_implementation("eager")
        got = experts_implementation(model)
        if got != "eager":
            raise RuntimeError(f"fp8_input_grads: experts implementation is {got!r} after setting 'eager'")
        hooks = [m.register_forward_hook(_check_grad_fn) for m in _moe_modules(model)]
    f8.fp8_linear = _FP8Linear.wrap(original)
    try:
        yield
    finally:
        f8.fp8_linear = original
        for h in hooks:
            h.remove()
        if prev_impl is not None:
            model.set_experts_implementation(prev_impl)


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
