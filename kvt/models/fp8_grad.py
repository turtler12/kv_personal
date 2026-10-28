"""Backward through a FROZEN fine-grained-FP8 receiver, FP8 row chunking, and blockwise FP8 / packed-FP4 dequantisation.

:func:`fp8_input_grads` gives transformers' FP8 kernels (linears, grouped linears, FP8 or FP4 experts) an input-gradient
backward (``grad_out @ dequant(W)``, one expert / module at a time; forward bitwise unchanged, no weight grads).
:func:`install_fp8_row_chunking` splits calls whose rows x out_features would overflow the Triton kernel's 32-bit
offsets (exact: rows are independent). GPU-only checks: :func:`fp8_grad_check`."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal

import torch
from torch import Tensor, nn

FP8_MAX_OUT_ELEMS = 2**31 - 1
"""Largest output (rows x out_features) one fine-grained FP8 kernel call may write (int32 offsets)."""

BwdDtype = Literal["bf16", "fp32"]

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
"""The 16 FP4 (e2m1) codes as values: bit 3 sign, bits 1-2 exponent, bit 0 mantissa (OCP MX)."""
FP4_GROUP = 32
"""Packed-FP4 values sharing one ue8m0 scale along K (``expert_dtype = "fp4"``)."""


def bwd_torch_dtype(name: BwdDtype) -> torch.dtype:
    """``ModelSpec.fp8_bwd_dtype`` as a torch dtype (bf16 or fp32)."""
    if name not in ("bf16", "fp32"):
        raise ValueError(f"fp8 backward dtype must be 'bf16' or 'fp32', got {name!r}")
    return torch.float32 if name == "fp32" else torch.bfloat16


def pow2(e: Tensor) -> Tensor:
    """``2 ** e`` in float32 for integer-valued ``e``, exact, from the exponent bits (torch's ``exp2`` is a jiterated
    CUDA kernel whose nvrtc may not know the GPU: B300 sm_103 under torch cu128)."""
    e = e.to(torch.int32)

    def bits(x: Tensor) -> Tensor:
        return ((x + 127).clamp(0, 255) << 23).view(torch.float32)

    return torch.where(e < -126, bits(e + 64) * 2.0 ** -64, bits(e))     # below -126: subnormal, exact via 2^-64


def scale_f32(scale: Tensor) -> Tensor:
    """Scales as float32: ue8m0 (``float8_e8m0fnu`` or raw uint8 exponents) decoded as ``2 ** (e - 127)``."""
    if scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
        return pow2(scale.view(torch.uint8).to(torch.int32) - 127)
    return scale.to(torch.float32)


def dequant_fp8_block(weight: Tensor, scale_inv: Tensor, block_size: Sequence[int] | None,
                      dtype: torch.dtype | None = None) -> Tensor:
    """``weight`` [..., N, K] (float8) times per-block ``scale_inv`` -> float32 (or ``dtype``) [..., N, K];
    ``block_size`` None = one per-tensor scale."""
    w = weight.to(torch.float32)
    s = scale_f32(scale_inv)
    if block_size is None or s.ndim == 0 or s.numel() == 1:
        out = w * s.reshape(())
    else:
        bn, bk = int(block_size[0]), int(block_size[1])
        n, k = int(w.shape[-2]), int(w.shape[-1])
        full = s.repeat_interleave(bn, dim=-2)[..., :n, :].repeat_interleave(bk, dim=-1)[..., :k]
        out = w * full
    return out if dtype is None else out.to(dtype)


def dequant_fp4(weight: Tensor, scale: Tensor, dtype: torch.dtype | None = None) -> Tensor:
    """Packed e2m1 ``weight`` [..., N, K / 2] (int8, two codes per byte, low nibble first along K) times its ue8m0
    ``scale`` [..., N, K / 32] -> float32 (or ``dtype``) [..., N, K]."""
    if weight.dtype not in (torch.int8, torch.uint8):
        raise TypeError(f"packed FP4 weights are int8 / uint8, got {weight.dtype}")
    k = 2 * int(weight.shape[-1])
    if tuple(scale.shape) != (*weight.shape[:-1], k // FP4_GROUP):
        raise ValueError(f"FP4 scale {tuple(scale.shape)} does not cover weight {tuple(weight.shape)} in groups of "
                         f"{FP4_GROUP}")
    b = weight.view(torch.uint8)
    table = torch.tensor(E2M1, dtype=torch.float32, device=weight.device)
    vals = torch.stack((table[(b & 0xF).int()], table[(b >> 4).int()]), dim=-1).reshape(*b.shape[:-1], -1, FP4_GROUP)
    out = (vals * scale_f32(scale).unsqueeze(-1)).reshape(*b.shape[:-1], k)
    return out if dtype is None else out.to(dtype)


def is_fp4(weight: Tensor) -> bool:
    """A packed-FP4 expert weight (int8 storage, two e2m1 codes per byte)."""
    return weight.dtype == torch.int8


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
    """``original`` (``fp8_linear`` signature) with an input-gradient backward; no-grad calls go straight to
    ``original``."""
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
    return [m for m in model.modules() if type(m).__name__.endswith(("MoE", "SparseMoeBlock"))]


def experts_modules(model: nn.Module) -> list[nn.Module]:
    """Modules holding stacked expert weights (``gate_up_proj`` [E, 2I, H], ``down_proj`` [E, H, I])."""
    return [m for m in model.modules() if getattr(getattr(m, "gate_up_proj", None), "ndim", 0) == 3
            and getattr(getattr(m, "down_proj", None), "ndim", 0) == 3]


def expert_weights(mod: nn.Module, e: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """(gate_up [2I, H], down [H, I]) of expert ``e`` in ``dtype`` (FP8 / packed FP4: dequantised in float32 first)."""
    gu, dn = mod.gate_up_proj[e], mod.down_proj[e]
    if is_fp4(gu):
        return (dequant_fp4(gu, mod.gate_up_proj_scale_inv[e], dtype),
                dequant_fp4(dn, mod.down_proj_scale_inv[e], dtype))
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
        """forward = the experts module's own forward; backward recomputes each active expert in ``dt`` -> d hidden and
        d routing weight."""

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
    """Wrap every experts module's forward in the recompute backward; returns [(module, previous forward)] to
    unpatch."""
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


# ------------------------------------------------------------------------------------------------- grouped linears
def grouped_modules(model: nn.Module) -> list[nn.Module]:
    """FP8 block-diagonal grouped linears (``n_groups``; weight [G * out, in], one block of rows per group)."""
    return [m for m in model.modules() if isinstance(getattr(m, "n_groups", None), int)
            and getattr(getattr(m, "weight", None), "element_size", lambda: 2)() == 1
            and getattr(m, "weight_scale_inv", None) is not None]


def _grouped_fn(dt: torch.dtype) -> type[torch.autograd.Function]:
    class GroupedGrad(torch.autograd.Function):
        """forward = the module's own ([..., G, in] -> [..., G, out]); backward = grad @ dequant(W_g) per group."""

        @staticmethod
        def forward(ctx: Any, x: Tensor, mod: nn.Module, fwd: Callable[[Tensor], Tensor]) -> Tensor:
            ctx.mod = mod
            with torch.no_grad():
                return fwd(x)

        @staticmethod
        def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
            mod = ctx.mod
            w = dequant_fp8_block(mod.weight, mod.weight_scale_inv, mod.block_size, dt)
            w = w.view(mod.n_groups, -1, w.shape[-1])                                     # [G, out, in]
            grad_in = torch.einsum("...go,goi->...gi", grad_out.to(dt), w)
            return grad_in.to(grad_out.dtype), None, None

    return GroupedGrad


def patch_grouped_grad(model: nn.Module, bwd_dtype: BwdDtype) -> list[tuple[nn.Module, Any]]:
    """Wrap every FP8 grouped linear's forward in :func:`_grouped_fn`; returns [(module, previous forward)]."""
    fn = _grouped_fn(bwd_torch_dtype(bwd_dtype))
    saved = []
    for m in grouped_modules(model):
        prev = m.__dict__.get("forward")
        fwd = m.forward

        def forward(x: Tensor, _m: nn.Module = m, _f: Callable[[Tensor], Tensor] = fwd) -> Tensor:
            if torch.is_grad_enabled() and x.requires_grad:
                return fn.apply(x, _m, _f)
            return _f(x)

        m.forward = forward
        saved.append((m, prev))
    return saved


def _check_grad_fn(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
    x = args[0] if args else None
    out = output[0] if isinstance(output, tuple) else output
    if torch.is_grad_enabled() and isinstance(x, Tensor) and x.requires_grad and out.grad_fn is None:
        raise RuntimeError(f"{type(module).__name__}: output has no grad_fn under fp8_input_grads")


@contextlib.contextmanager
def fp8_input_grads(model: nn.Module | None, bwd_dtype: BwdDtype) -> Iterator[None]:
    """Context: FP8 linears, grouped linears and FP8 / FP4 experts pass input gradients, asserting every MoE and grouped
    output carries a grad_fn when its input requires grad. Nested use is a no-op."""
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
        saved += patch_grouped_grad(model, bwd_dtype)
        hooks = [m.register_forward_hook(_check_grad_fn) for m in (*moe_modules(model), *grouped_modules(model))]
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
    """Wrap transformers' ``fp8_linear`` so no single kernel call writes more than ``max_out`` output elements.
    Idempotent."""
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


# ------------------------------------------------------------------------------------------------- pod checks
def fp8_kernel_check(model: nn.Module, x_rows: int = 4) -> dict[str, dict[str, object]]:
    """GPU check on real weights: kernel ``fp8_linear(x, W)`` vs ``x @ dequant(W).T`` (relative error, scale dtype,
    block size)."""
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
    """GPU check of :func:`fp8_input_grads` vs autograd through float32-dequantised weights (relative error)."""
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
