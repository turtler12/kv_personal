import torch

from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, pool
from kvt_vllm.inkling_periodic_aux import positions


def test_every_original_token_in_one_compressed_slot():
    for n in [12, 13, 67, 68, 69, 75, 76, 77, 128, 131, 140, 317]:
        a = torch.tensor(positions(n, 12))
        g = group_indices(n, 12, a)
        assert len(g) == n and g.max().item() == len(a) - 1
        assert g[:12].tolist() == list(range(12))
        assert len(g.unique()) == len(a) and g.tolist() == sorted(g.tolist())
        pts = torch.arange(n).float().view(-1, 1)
        result = pool(pts, g, len(a))
        assert torch.allclose(result.flatten(), torch.tensor([pts[g == j].mean() for j in range(len(a))]))


def test_zero_correction_and_unchanged_native_opening():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(23, 8, generator=g)
    kv = torch.randn(23, 2, 6, generator=g).bfloat16()
    weights = torch.randn(21, 6, generator=g)
    assert torch.equal(apply_weights(x, kv, 12, weights, weights)[:12], kv[:12])
    assert torch.equal(apply_weights(x, kv, 12, weights * 0, weights * 0), kv)
