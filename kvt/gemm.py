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
    """bf16 ``a @ b`` (2-D or batched 3-D) accumulated and returned in fp32: tensor cores on CUDA; off CUDA the same
    products in fp32 (bf16 values are exact in fp32)."""
    if a.is_cuda:
        return (torch.mm if a.ndim == 2 else torch.bmm)(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def split_mm(x: Tensor, w: Tensor) -> Tensor:
    """fp32 ``x @ w`` of 2-D ``x`` [N, d_in] and ``w`` [d_in, d_out] as split bf16 GEMMs (module doc): ``x_hi @ w_hi +
    (x_hi @ w_lo + x_lo @ w_hi)``, the ``x_lo`` term only for a non-bf16 ``x``."""
    x_hi, x_lo = split_bf16(x)
    w_hi, w_lo = split_bf16(w)
    small = [mm32(a, b) for a, b in ((x_hi, w_lo), (x_lo, w_hi)) if a is not None and b is not None]
    big = mm32(x_hi, w_hi)
    return big if not small else big + sum(small[1:], small[0])
