import torch

from kvt_vllm.inkling_joint_value import equations, extra_features
from kvt_vllm.inkling_prefix_distill import solve


def test_nested_features_and_full_passage_readouts_recover_value_correction():
    torch.manual_seed(119)
    old = torch.randn(16, 5)
    weights = torch.randn(3, 5)
    x = torch.randn(16, 3)
    native = old + x @ weights
    att = torch.randn(12, 16)
    p = att.softmax(-1)
    full = torch.cat([torch.zeros(12, 2), att, torch.ones(12, 4)], -1).log_softmax(-1).reshape(2, 6, -1)
    fp = full.flatten(0, 1).exp()[:, 2:18]
    # Outside contribution cancels in the fit but is included in the error normalizer.
    outside = torch.randn(12, 5)
    ref = (fp @ native + outside).reshape(2, 6, 5)
    base = (fp @ old + outside).reshape(2, 6, 5)
    g, c = equations(x, att, att, full, ref, base, native, old, 2, 18)
    torch.testing.assert_close(solve(g, c, 0), weights, atol=1e-4, rtol=1e-4)
    raw = torch.randn(16, 65)
    states = torch.randn(16, 256)
    feat = extra_features(raw, states, torch.zeros(256), torch.randn(256, 32), torch.ones(32))
    assert feat.shape == (16, 129) and torch.equal(feat[:, :65], raw)
