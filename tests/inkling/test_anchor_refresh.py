import torch

from scripts.inkling_anchor_refresh_fit import GAINS, scores, trials
from scripts.inkling_query_grounded_fit import attention


def test_fixed_anchor_grid_matches_dense_cache_replay():
    g = torch.Generator().manual_seed(105)
    q = torch.randn(3, 2, 4, generator=g)
    k, v, native_k, native_v = torch.randn(4, 11, 4, generator=g).bfloat16().float()
    bias = torch.randn(3, 2, 11, generator=g)
    sink = torch.randn(3, 2, generator=g)
    pos = torch.tensor([3, 4, 8])
    reference, target = attention(q, native_k, native_v, bias, sink)
    obtained = trials(q, bias, sink, k, v, pos, native_k[pos], native_v[pos], reference, target)
    for row, (kg, vg) in zip(obtained, ((kg, vg) for kg in GAINS for vg in GAINS), strict=True):
        adjusted_k, adjusted_v = k.clone(), v.clone()
        adjusted_k[pos] = torch.lerp(k[pos], native_k[pos], kg).bfloat16().float()
        adjusted_v[pos] = torch.lerp(v[pos], native_v[pos], vg).bfloat16().float()
        lp, output = attention(q, adjusted_k, adjusted_v, bias, sink)
        torch.testing.assert_close(row, scores(lp, output, reference, target))
