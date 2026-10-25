"""bf16 tensor-core GEMMs with fp32 accumulation for fp32-accurate products (stage-1 moments, held-out NRMSE, stage-2
base product).

bf16 x bf16 products are exact in fp32; an fp32 operand runs as bf16 ``hi`` + ``lo`` parts, so :func:`split_mm` is an
fp32 product to ~1e-5 relative."""

from __future__ import annotations

import torch
from torch import Tensor


def split_bf16(x: Tensor) -> tuple[Tensor, Tensor | None]:
    """``x`` as bf16 ``(hi, lo)`` with ``hi + lo ~= x`` to ~2^-17 relative; ``lo`` is None when ``x`` is bf16."""
    hi = x.to(torch.bfloat16)
    return hi, (None if x.dtype == torch.bfloat16 else (x.float() - hi.float()).to(torch.bfloat16))


def mm32(a: Tensor, b: Tensor) -> Tensor:
    """bf16 ``a @ b`` (2-D or batched 3-D) accumulated and returned in fp32 (tensor cores on CUDA, plain fp32
    elsewhere)."""
    from kvt.models.kernels import decide

    if a.is_cuda and decide("bf16 gemm fp32 out", a.device, _check_mm32):
        return (torch.mm if a.ndim == 2 else torch.bmm)(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _check_mm32(dev: torch.device) -> str | None:
    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(0)
    a, b = (torch.randn(2, 64, 96, generator=gen).to(dev, torch.bfloat16) for _ in range(2))
    bad = close(torch.mm(a[0], b[0].T, out_dtype=torch.float32), a[0].float() @ b[0].float().T, 1e-3)
    return bad or close(torch.bmm(a, b.transpose(1, 2), out_dtype=torch.float32), a.float() @ b.float().transpose(1, 2),
                        1e-3)


def split_mm(x: Tensor, w: Tensor) -> Tensor:
    """fp32 ``x @ w`` of ``x`` [N, d_in] and ``w`` [d_in, d_out] as ``x_hi @ w_hi + (x_hi @ w_lo + x_lo @ w_hi)``."""
    x_hi, x_lo = split_bf16(x)
    w_hi, w_lo = split_bf16(w)
    small = [mm32(a, b) for a, b in ((x_hi, w_lo), (x_lo, w_hi)) if a is not None and b is not None]
    big = mm32(x_hi, w_hi)
    return big if not small else big + sum(small[1:], small[0])
