"""padded_grouped_mm equals transformers' per-expert grouped-GEMM fallback (empty groups, unrouted tail rows), forward
and, with frozen weights, the input gradient."""

import pytest
import torch

from kvt.models import mla_dsa
from kvt.models.mla_dsa import _FrozenGroupedMM, looped_grouped_mm, padded_grouped_mm

moe = pytest.importorskip("transformers.integrations.moe")


@pytest.mark.parametrize("counts,tail", [([3, 0, 5, 1], 0), ([0, 0, 7, 0], 4), ([2, 2, 2, 2], 3), ([0, 0, 0, 0], 2)])
def test_padded_equals_loop(counts: list[int], tail: int) -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(sum(counts) + tail, 16, generator=g)
    w = torch.randn(len(counts), 16, 24, generator=g)
    offs = torch.tensor(counts).cumsum(0).to(torch.int32)
    got = padded_grouped_mm(x, w, offs)
    want = moe._grouped_mm_fallback(x, w, offs)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(looped_grouped_mm(x, w, offs), want, rtol=1e-5, atol=1e-5)
    assert got[sum(counts):].abs().max().item() == 0 if tail else True


@pytest.mark.parametrize("padded_rows", [0, 1000])     # 0: every call loops; 1000: every call pads
@pytest.mark.parametrize("counts,tail", [([3, 0, 5, 1], 0), ([0, 0, 7, 0], 4), ([2, 2, 2, 2], 3)])
def test_frozen_input_grad_equals_loop(counts: list[int], tail: int, padded_rows: int,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mla_dsa, "PADDED_ROWS", padded_rows)
    g = torch.Generator().manual_seed(1)
    w = torch.randn(len(counts), 16, 24, generator=g)
    offs = torch.tensor(counts).cumsum(0).to(torch.int32)
    x1 = torch.randn(sum(counts) + tail, 16, generator=g).requires_grad_()
    x2 = x1.detach().clone().requires_grad_()
    up = torch.randn(sum(counts) + tail, 24, generator=g)
    (_FrozenGroupedMM.apply(x1, w, offs) * up).sum().backward()
    (torch.ops.transformers.grouped_mm_fallback(x2, w, offs) * up).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)
    wt = w.clone().requires_grad_()
    with pytest.raises(RuntimeError, match="frozen"):
        _FrozenGroupedMM.apply(x1.detach().requires_grad_(), wt, offs).sum().backward()


@pytest.mark.parametrize("padded_rows", [0, 1000])
def test_frozen_bf16_transposed_weight(padded_rows: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """As transformers calls it under stage 2: bf16 input, the transposed view of a [E, o, i] weight."""
    monkeypatch.setattr(mla_dsa, "PADDED_ROWS", padded_rows)
    g = torch.Generator().manual_seed(2)
    counts = [3, 0, 5, 2]
    w = torch.randn(len(counts), 24, 16, generator=g).to(torch.bfloat16).transpose(-2, -1)     # [E, 16, 24] view
    offs = torch.tensor(counts).cumsum(0).to(torch.int32)
    x1 = torch.randn(sum(counts) + 2, 16, generator=g).to(torch.bfloat16).requires_grad_()
    x2 = x1.detach().clone().requires_grad_()
    up = torch.randn(sum(counts) + 2, 24, generator=g).to(torch.bfloat16)
    y1 = _FrozenGroupedMM.apply(x1, w, offs)
    y2 = torch.ops.transformers.grouped_mm_fallback(x2, w, offs)
    assert y1.dtype == torch.bfloat16
    torch.testing.assert_close(y1, y2, rtol=2e-2, atol=2e-2)
    (y1.float() * up.float()).sum().backward()
    (y2.float() * up.float()).sum().backward()
    torch.testing.assert_close(x1.grad.float(), x2.grad.float(), rtol=2e-2, atol=2e-2)
