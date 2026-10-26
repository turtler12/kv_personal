"""padded_grouped_mm equals transformers' per-expert grouped-GEMM fallback (empty groups, unrouted tail rows)."""

import pytest
import torch

from kvt.models.mla_dsa import padded_grouped_mm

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
    assert got[sum(counts):].abs().max().item() == 0 if tail else True
