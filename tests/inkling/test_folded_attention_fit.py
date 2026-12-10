import torch

from scripts.inkling_folded_attention_fit import Residual, losses


def test_residual_folding_preserves_input_conditioned_mapping():
    torch.manual_seed(2)
    x = torch.randn(3, 7, 5)
    w = torch.randn(5, 4)
    residual = Residual(x, 4, 2)
    residual.up.data.normal_()
    torch.testing.assert_close(x @ w + residual(x), x @ residual.fold(w))


def test_attention_loss_identity_with_causal_mask_and_sinks():
    torch.manual_seed(3)
    q, k, v = [torch.randn(2, 4, 8, 128) for _ in range(3)]
    bias = torch.zeros(2, 8, 4, 4).masked_fill(torch.ones(4, 4).triu(1).bool(), -torch.inf)
    sink = torch.randn(2, 4, 8)
    actual = losses(q, k, v, bias, sink, k, v)
    torch.testing.assert_close(actual, torch.zeros(4))
    corrupted = losses(q, k + torch.randn_like(k) * 0.1, v, bias, sink, k, v)
    assert torch.isfinite(corrupted).all() and corrupted[0] > 0 and corrupted[1] > 0
