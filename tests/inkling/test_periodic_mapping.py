import torch

from kvt_vllm.inkling_periodic_map import local_inputs, predict
from scripts.inkling_periodic_fit import fitted


def test_local_feature_order_matches_training_capture():
    x = torch.arange(8704).repeat(2, 1)
    keys = list(x[:, :1024].split(128, 1))
    values = list(x[:, 2048:3072].split(128, 1))
    got = local_inputs(x[:, 4096:], keys, values)
    assert torch.equal(got, x[:, list(range(1024)) + list(range(2048, 3072)) + list(range(4096, 8704))])


def test_scatter_uses_true_compressed_rows_only_at_retained_indices():
    g = torch.Generator().manual_seed(99)
    anchors = torch.tensor([0, 2, 5])
    x = torch.zeros(6, 2, dtype=torch.bfloat16)
    y = torch.randn(3, 8, 2048, generator=g).bfloat16()
    w = dict(word=torch.zeros(2, 16384, dtype=torch.bfloat16), word_bias=torch.zeros(16384, dtype=torch.bfloat16))
    p = predict(x, torch.arange(6), anchors, y, w, "scatter")
    assert torch.equal(p[anchors], y)
    assert p[[1, 3, 4]].count_nonzero() == 0


def test_centered_ridge_includes_an_intercept():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(96, 4, generator=g, dtype=torch.double) + 0.6
    y = x @ torch.randn(4, 3, generator=g, dtype=torch.double) + 0.3
    w, b = fitted(x.T @ x / len(x), x.T @ y / len(x), x.mean(0), y.mean(0), 0.0)
    assert torch.allclose(x @ w.double() + b.double(), y, atol=0.024)
