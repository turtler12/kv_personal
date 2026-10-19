"""Backward through a frozen fine-grained-FP8 receiver: ``fp8_input_grads`` (grad_out @ dequant(W) in
``ModelSpec.fp8_bwd_dtype``; grouped experts recomputed), FP8 row chunking for the 2^31 Triton offset limit, block
dequant. Owner: agent B (phase 2). STUB."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Literal

from torch import Tensor, nn

_OWNER = "agent B: kvt/models/fp8_grad.py"


def fp8_input_grads(model: nn.Module, bwd_dtype: Literal["bf16", "fp32"]) -> AbstractContextManager[None]:
    raise NotImplementedError(_OWNER)


def install_fp8_row_chunking() -> None:
    raise NotImplementedError(_OWNER)


def dequant_fp8_block(weight: Tensor, scale_inv: Tensor, block: tuple[int, int] = (128, 128)) -> Tensor:
    raise NotImplementedError(_OWNER)
