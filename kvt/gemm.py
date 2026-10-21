"""bf16 tensor-core GEMMs with fp32 accumulation: the one helper for every fp32-accurate product that is cheaper on
tensor cores than as an fp32 / fp64 GEMM (stage-1 moments, the held-out NRMSE, the stage-2 frozen base product).

A bf16 x bf16 product is exact in fp32, so ``mm32`` of bf16 operands rounds only in the fp32 sum. An fp32 operand
runs as a bf16 ``hi`` part plus a bf16 ``lo`` part (``split_bf16``; about 16 mantissa bits together), so
``split_mm`` is an fp32 product to ~1e-5 relative in two or three bf16 GEMMs.
"""

from __future__ import annotations

import torch
from torch import Tensor


def split_bf16(x: Tensor) -> tuple[Tensor, Tensor | None]:
    """``x`` as bf16 ``(hi, lo)`` with ``hi + lo ~= x`` to ~2^-17 relative; ``lo`` is None when ``x`` is bf16."""
    hi = x.to(torch.bfloat16)
    return hi, (None if x.dtype == torch.bfloat16 else (x.float() - hi.float()).to(torch.bfloat16))


def mm32(a: Tensor, b: Tensor) -> Tensor:
    """bf16 ``a @ b`` (2-D or batched 3-D) accumulated and returned in fp32: tensor cores on CUDA (where the fp32-out
    GEMM passes its once-per-process check, ``kvt.models.kernels``); elsewhere the same products in fp32 (bf16 values
    are exact in fp32)."""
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
    """fp32 ``x @ w`` of 2-D ``x`` [N, d_in] and ``w`` [d_in, d_out] as split bf16 GEMMs (module doc): ``x_hi @ w_hi +
    (x_hi @ w_lo + x_lo @ w_hi)``, the ``x_lo`` term only for a non-bf16 ``x``."""
    x_hi, x_lo = split_bf16(x)
    w_hi, w_lo = split_bf16(w)
    small = [mm32(a, b) for a, b in ((x_hi, w_lo), (x_lo, w_hi)) if a is not None and b is not None]
    big = mm32(x_hi, w_hi)
    return big if not small else big + sum(small[1:], small[0])
