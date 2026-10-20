"""Backward through a FROZEN fine-grained-FP8 receiver (GLM-5.3 kept FP8 as stored, ``ModelSpec.weights =
"fp8_native"``), FP8 row chunking for the Triton kernel's 32-bit offsets, and blockwise dequantisation.

**Input gradients** (:func:`fp8_input_grads`). transformers' FP8 modules (``FP8Linear``, the eager ``FP8Experts``
loop) call the module-level ``transformers.integrations.finegrained_fp8.fp8_linear``: a Triton / DeepGEMM kernel
with no backward. Stage 2 needs d loss / d input through the receiver (down to the mapped cache), never weight
gradients. Inside the context that function is swapped for an autograd Function whose forward is the unchanged
kernel call (bitwise the same output) and whose backward is ``grad_in = grad_out @ dequant(W)`` in
``ModelSpec.fp8_bwd_dtype`` (``W[i, j] * scale_inv[i // bn, j // bk]``, the checkpoint's ``weight_scale_inv``
convention). Weights and scales get no gradient.

Experts keep their configured forward (FP8 grouped_mm: one sorted grouped kernel per projection) for EVERY pass, so
the teacher, held-out and student passes share one kernel; with grad needed it is wrapped in an autograd Function
whose backward recomputes each active expert's SwiGLU block in ``bwd_dtype`` with dequantised weights and returns
d hidden and d routing weights (the router's gradient path): exactly the derivatives of
``sum_e w_e * down_e(gate(gate_up_e(x)))``. A forward hook on every MoE block asserts that its output carries a
``grad_fn`` whenever its input requires grad (a kernel without backward slipping through would silently starve the
map of gradient).

**Row chunking** (:func:`install_fp8_row_chunking`). The fine-grained FP8 Triton linear indexes its output with
32-bit offsets: rows x out_features >= 2^31 writes out of bounds ("illegal memory access"; reproduced on an H200 at
74,898+ rows for N = 28,672). GLM-5.3's ``kv_b_proj`` (N = 64 x (192 + 256)) runs over every cached latent in
``expand_kv``, so a batch of B rows over T cached tokens crosses it at B x T >= 74,898. The wrapper splits such calls
into row blocks below the limit: exact, because the kernel quantises activations per row and rows are independent.

Ported from the old ``kvt/fp8_grad.py`` and ``kvt/glm5.py`` (same math, dtypes and order of operations). The Triton
kernel has no CPU path: :func:`fp8_kernel_check` / :func:`fp8_grad_check` run on the pod (``mla_dsa.fp8_selfcheck``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal

import torch
from torch import Tensor, nn

FP8_MAX_OUT_ELEMS = 2**31 - 1
"""Largest output (rows x out_features) one fine-grained FP8 kernel call may write (int32 offsets)."""

BwdDtype = Literal["bf16", "fp32"]


def bwd_torch_dtype(name: BwdDtype) -> torch.dtype:
    """``ModelSpec.fp8_bwd_dtype`` as a torch dtype: bf16 (the precision of the bf16 receivers' backward, fp32
    accumulation) or fp32."""
    if name not in ("bf16", "fp32"):
        raise ValueError(f"fp8 backward dtype must be 'bf16' or 'fp32', got {name!r}")
    return torch.float32 if name == "fp32" else torch.bfloat16


def dequant_fp8_block(weight: Tensor, scale_inv: Tensor, block_size: Sequence[int] | None,
                      dtype: torch.dtype | None = None) -> Tensor:
    """``weight`` [..., N, K] (float8) times its per-block ``scale_inv`` [..., ceil(N/bn), ceil(K/bk)] -> float32
    (or ``dtype``) [..., N, K]. ``block_size`` None, or a scalar scale = one per-tensor scale. The product runs in
    float32 (ragged edge blocks are cropped)."""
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


# ------------------------------------------------------------------------------------------------- linear
def _fp8_linear_fn(original: Callable[..., Tensor], dt: torch.dtype) -> type[torch.autograd.Function]:
    class Fp8LinearGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, input: Tensor, weight: Tensor, scale_inv: Tensor, block_size: Any, bias: Tensor | None,
                    activation_scale: Tensor | None, allow_deepgemm: bool) -> Tensor:
            ctx.save_for_backward(weight, scale_inv)
            ctx.block_size = block_size
            with torch.no_grad():
                return original(input, weight, scale_inv, block_size, bias, activation_scale, allow_deepgemm)

        @staticmethod
        def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
            weight, scale_inv = ctx.saved_tensors
            w = dequant_fp8_block(weight, scale_inv, ctx.block_size, dt)
            grad_in = (grad_out.to(dt) @ w).to(grad_out.dtype)
            return grad_in, None, None, None, None, None, None

    return Fp8LinearGrad


def wrap_fp8_linear(original: Callable[..., Tensor], bwd_dtype: BwdDtype) -> Callable[..., Tensor]:
    """``original`` (the ``fp8_linear`` signature) with an input-gradient backward; calls that need no gradient go
    straight to ``original``. The wrapper carries ``__wrapped__ = original``."""
    fn = _fp8_linear_fn(original, bwd_torch_dtype(bwd_dtype))

    def fp8_linear(input: Tensor, weight: Tensor, weight_scale_inv: Tensor, block_size: Any = None,
                   bias: Tensor | None = None, activation_scale: Tensor | None = None,
                   allow_deepgemm: bool = True) -> Tensor:
        if not (torch.is_grad_enabled() and input.requires_grad):
            return original(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)
        return fn.apply(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)

    fp8_linear.__wrapped__ = original  # type: ignore[attr-defined]
    return fp8_linear


# ------------------------------------------------------------------------------------------------- experts
def moe_modules(model: nn.Module) -> list[nn.Module]:
    """The MoE blocks (router + experts + shared experts) of ``model``."""
    return [m for m in model.modules() if type(m).__name__.endswith("MoE")]


def experts_modules(model: nn.Module) -> list[nn.Module]:
    """Modules holding stacked expert weights (``gate_up_proj`` [E, 2I, H], ``down_proj`` [E, H, I])."""
    return [m for m in model.modules() if getattr(getattr(m, "gate_up_proj", None), "ndim", 0) == 3
            and getattr(getattr(m, "down_proj", None), "ndim", 0) == 3]


def expert_weights(mod: nn.Module, e: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """(gate_up [2I, H], down [H, I]) of expert ``e`` in ``dtype`` (FP8: blockwise dequantised in float32 first)."""
    gu, dn = mod.gate_up_proj[e], mod.down_proj[e]
    if gu.element_size() == 1:
        bs = getattr(mod, "block_size", None)
        return (dequant_fp8_block(gu, mod.gate_up_proj_scale_inv[e], bs, dtype),
                dequant_fp8_block(dn, mod.down_proj_scale_inv[e], bs, dtype))
    return gu.to(dtype), dn.to(dtype)


def _gate(mod: nn.Module, gate_up: Tensor) -> Tensor:
    if hasattr(mod, "_apply_gate"):
        return mod._apply_gate(gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return mod.act_fn(g) * u


def _experts_fn(dt: torch.dtype) -> type[torch.autograd.Function]:
    class ExpertsGrad(torch.autograd.Function):
        """forward = the experts module's own forward (no grad); backward = per active expert, the recompute of
        ``h = down(gate(gate_up(x)))`` in ``dt`` -> d hidden (sum over the token's experts of w * dh/dx) and
        d routing weight (<grad_out, h>)."""

        @staticmethod
        def forward(ctx: Any, hidden: Tensor, weights: Tensor, index: Tensor, mod: nn.Module,
                    fwd: Callable[..., Tensor]) -> Tensor:
            ctx.mod = mod
            ctx.save_for_backward(hidden, weights, index)
            with torch.no_grad():
                return fwd(hidden, index, weights)

        @staticmethod
        def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
            hidden, weights, index = ctx.saved_tensors
            mod = ctx.mod
            n_experts = int(mod.gate_up_proj.shape[0])
            k = int(index.shape[-1])
            flat = index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=n_experts).tolist()
            tok, slot = order // k, order % k
            go = grad_out.to(dt)
            dx = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
            dw = torch.zeros(weights.shape, dtype=torch.float32, device=weights.device)
            start = 0
            for e, c in enumerate(counts):
                if c == 0 or e >= n_experts:
                    start += c
                    continue
                t, sl = tok[start:start + c], slot[start:start + c]
                start += c
                w_gu, w_dn = expert_weights(mod, e, dt)
                with torch.enable_grad():
                    xe = hidden[t].to(dt).detach().requires_grad_(True)
                    h = _gate(mod, xe @ w_gu.T) @ w_dn.T
                    gh = (go[t].to(torch.float32) * weights[t, sl].to(torch.float32).unsqueeze(-1)).to(dt)
                    (gx,) = torch.autograd.grad(h, xe, gh)
                dx.index_add_(0, t, gx.to(torch.float32))
                dw[t, sl] = (go[t].to(torch.float32) * h.detach().to(torch.float32)).sum(-1)
            return dx.to(hidden.dtype), dw.to(weights.dtype), None, None, None

    return ExpertsGrad


def patch_experts_grad(model: nn.Module, bwd_dtype: BwdDtype) -> list[tuple[nn.Module, Any]]:
    """Wrap every experts module's forward (its configured implementation) in the recompute backward when a gradient
    is needed; returns [(module, previous instance forward or None)] for :func:`unpatch_experts_grad`."""
    fn = _experts_fn(bwd_torch_dtype(bwd_dtype))
    saved = []
    for m in experts_modules(model):
        prev = m.__dict__.get("forward")
        fwd = m.forward

        def forward(hidden: Tensor, top_k_index: Tensor, top_k_weights: Tensor, _m: nn.Module = m,
                    _f: Callable[..., Tensor] = fwd) -> Tensor:
            if torch.is_grad_enabled() and (hidden.requires_grad or top_k_weights.requires_grad):
                return fn.apply(hidden, top_k_weights, top_k_index, _m, _f)
            return _f(hidden, top_k_index, top_k_weights)

        forward._kvt_experts_grad = True  # type: ignore[attr-defined]
        m.forward = forward
        saved.append((m, prev))
    return saved


def unpatch_experts_grad(saved: list[tuple[nn.Module, Any]]) -> None:
    for m, prev in saved:
        if prev is None:
            m.__dict__.pop("forward", None)
        else:
            m.forward = prev


def _check_grad_fn(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    x = args[0] if args else None
    out = output[0] if isinstance(output, tuple) else output
    if torch.is_grad_enabled() and isinstance(x, Tensor) and x.requires_grad and out.grad_fn is None:
        raise RuntimeError(f"{type(module).__name__}: output has no grad_fn under fp8_input_grads")


@contextlib.contextmanager
def fp8_input_grads(model: nn.Module | None, bwd_dtype: BwdDtype) -> Iterator[None]:
    """Within the block, transformers' FP8 linears pass input gradients and ``model``'s experts keep their configured
    forward kernel with the recompute backward (module docstring); asserted: every experts module is wrapped and every
    MoE block's output carries a grad_fn when its input requires grad. Nested use is a no-op."""
    from transformers.integrations import finegrained_fp8 as f8

    original = f8.fp8_linear
    if getattr(original, "__wrapped__", None) is not None:   # already inside fp8_input_grads
        yield
        return
    saved: list[tuple[nn.Module, Any]] = []
    hooks = []
    if model is not None:
        saved = patch_experts_grad(model, bwd_dtype)
        missing = [m for m in experts_modules(model) if not getattr(m.forward, "_kvt_experts_grad", False)]
        if missing:
            unpatch_experts_grad(saved)
            raise RuntimeError(f"fp8_input_grads: {len(missing)} experts modules not wrapped")
        hooks = [m.register_forward_hook(_check_grad_fn) for m in moe_modules(model)]
    f8.fp8_linear = wrap_fp8_linear(original, bwd_dtype)
    try:
        yield
    finally:
        f8.fp8_linear = original
        for h in hooks:
            h.remove()
        unpatch_experts_grad(saved)


# ------------------------------------------------------------------------------------------------- row chunking
def install_fp8_row_chunking(max_out: int | None = None) -> None:
    """Wrap transformers' module-level ``fp8_linear`` (FP8Linear and the eager FP8Experts loop call it) so that no
    single kernel call writes more than ``max_out`` (default :data:`FP8_MAX_OUT_ELEMS`) output elements. Idempotent;
    the wrapper carries ``_kvt_row_chunked`` and ``_kvt_orig``."""
    from transformers.integrations import finegrained_fp8 as f8

    orig = f8.fp8_linear
    if getattr(orig, "_kvt_row_chunked", False):
        return
    limit = int(FP8_MAX_OUT_ELEMS if max_out is None else max_out)

    def fp8_linear(input: Tensor, weight: Tensor, weight_scale_inv: Tensor, block_size: Any = None,
                   bias: Tensor | None = None, activation_scale: Tensor | None = None,
                   allow_deepgemm: bool = True) -> Tensor:
        n, k = int(weight.shape[0]), int(input.shape[-1])
        rows = input.numel() // max(k, 1)
        if rows * n <= limit:
            return orig(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)
        step = max(1, limit // n)
        x = input.reshape(rows, k)
        out = torch.cat([orig(x[i:i + step], weight, weight_scale_inv, block_size, bias, activation_scale,
                              allow_deepgemm) for i in range(0, rows, step)])
        return out.reshape(*input.shape[:-1], out.shape[-1])

    fp8_linear._kvt_row_chunked = True  # type: ignore[attr-defined]
    fp8_linear._kvt_orig = orig  # type: ignore[attr-defined]
    f8.fp8_linear = fp8_linear


def uninstall_fp8_row_chunking() -> None:
    """Undo :func:`install_fp8_row_chunking` (tests)."""
    from transformers.integrations import finegrained_fp8 as f8

    orig = getattr(f8.fp8_linear, "_kvt_orig", None)
    if orig is not None:
        f8.fp8_linear = orig


# ------------------------------------------------------------------------------------------------- pod checks
def fp8_kernel_check(model: nn.Module, x_rows: int = 4) -> dict[str, dict[str, object]]:
    """GPU check on the REAL weights: for the first FP8Linear and the first FP8Experts expert of ``model``, the
    kernel's ``fp8_linear(x, W)`` vs ``x @ dequant(W).T`` (float32) on random bf16 x: relative error, the scale dtype
    (fp32 vs ue8m0) and the block size."""
    from transformers.integrations import finegrained_fp8 as f8

    out: dict[str, dict[str, object]] = {}
    for name, mod in model.named_modules():
        if "linear" not in out and isinstance(mod, f8.FP8Linear) and mod.weight.element_size() == 1:
            w, s = mod.weight, mod.weight_scale_inv
            x = torch.randn(x_rows, w.shape[1], device=w.device, dtype=torch.bfloat16)
            y = f8.fp8_linear(x, w, s, mod.block_size).float()
            ref = x.float() @ dequant_fp8_block(w, s, mod.block_size).T
            out["linear"] = {"module": name, "scale_dtype": str(s.dtype), "block": list(mod.block_size or []),
                             "rel_err": float((y - ref).norm() / ref.norm())}
        if "expert" not in out and isinstance(mod, f8.FP8Experts) and mod.has_gate:
            w, s = mod.gate_up_proj[0], mod.gate_up_proj_scale_inv[0]
            x = torch.randn(x_rows, w.shape[1], device=w.device, dtype=torch.bfloat16)
            y = f8.fp8_linear(x, w, s, mod.block_size).float()
            ref = x.float() @ dequant_fp8_block(w, s, mod.block_size).T
            out["expert"] = {"module": f"{name}[0].gate_up", "scale_dtype": str(s.dtype),
                             "block": list(mod.block_size or []), "rel_err": float((y - ref).norm() / ref.norm())}
        if "linear" in out and "expert" in out:
            break
    return out


def fp8_grad_check(model: nn.Module, bwd_dtype: BwdDtype, x_rows: int = 4) -> dict[str, dict[str, object]]:
    """GPU check of :func:`fp8_input_grads` on the REAL weights: the input gradient through the first FP8Linear and
    the first experts module under the context vs autograd through the float32-dequantised weights (relative error;
    expected at ``bwd_dtype`` precision)."""
    from transformers.integrations import finegrained_fp8 as f8

    out: dict[str, dict[str, object]] = {}
    lin = next((m for m in model.modules() if isinstance(m, f8.FP8Linear) and m.weight.element_size() == 1), None)
    if lin is not None:
        x = torch.randn(x_rows, lin.weight.shape[1], device=lin.weight.device, dtype=torch.bfloat16)
        g = torch.randn(x_rows, lin.weight.shape[0], device=lin.weight.device, dtype=torch.bfloat16)
        xa = x.clone().requires_grad_(True)
        with fp8_input_grads(None, bwd_dtype):
            (lin(xa).float() * g.float()).sum().backward()
        ref = g.float() @ dequant_fp8_block(lin.weight, lin.weight_scale_inv, lin.block_size)
        out["linear"] = {"rel_err": float((xa.grad.float() - ref).norm() / ref.norm())}
    exp = next(iter(experts_modules(model)), None)
    if exp is not None:
        dev = exp.gate_up_proj.device
        n_exp, k = int(exp.gate_up_proj.shape[0]), min(2, int(exp.gate_up_proj.shape[0]))
        hdt = torch.bfloat16 if exp.gate_up_proj.element_size() == 1 else exp.gate_up_proj.dtype
        h = torch.randn(x_rows, exp.gate_up_proj.shape[-1], device=dev, dtype=hdt)
        idx = torch.stack([torch.randperm(n_exp, device=dev)[:k] for _ in range(x_rows)])
        wts = torch.rand(x_rows, k, device=dev, dtype=torch.float32)
        ha, wa = h.clone().requires_grad_(True), wts.clone().requires_grad_(True)
        saved = patch_experts_grad(exp, bwd_dtype)
        try:
            exp(ha, idx, wa).float().sum().backward()
        finally:
            unpatch_experts_grad(saved)
        hr, wr = h.float().clone().requires_grad_(True), wts.clone().requires_grad_(True)
        y = torch.zeros(x_rows, h.shape[-1], device=dev)
        for r in range(x_rows):
            for j in range(k):
                w_gu, w_dn = expert_weights(exp, int(idx[r, j]), torch.float32)
                y[r] = y[r] + wr[r, j] * (_gate(exp, hr[r] @ w_gu.T) @ w_dn.T)
        y.sum().backward()
        out["experts"] = {"rel_err_hidden": float((ha.grad.float() - hr.grad).norm() / hr.grad.norm()),
                          "rel_err_weights": float((wa.grad.float() - wr.grad).norm() / wr.grad.norm())}
    return out
