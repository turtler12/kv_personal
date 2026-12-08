import torch

from kvt_vllm.inkling_attention_adapter import apply_head_correction
from scripts.inkling_attention_distill import distill_loss, weights


def test_identity_is_exact_and_masked_kl_gradients_are_finite():
    torch.manual_seed(19)
    x, y = [torch.randn(2, 7, 8, 128) for _ in range(2)]
    q = torch.randn(2, 3, 8, 128)
    bias = torch.zeros(2, 8, 3, 7)
    bias[..., 4:] = float("-inf")
    sink = torch.zeros(2, 3, 8)
    w = weights(8, "cpu")
    corrected = apply_head_correction(x, w)
    torch.testing.assert_close(corrected, x, atol=0, rtol=0)
    _, kl, rel = distill_loss(q, corrected, y, bias, sink, x, y)
    assert kl.abs() < 1e-6 and rel == 0
    loss, *_ = distill_loss(q, corrected, y, bias, sink, x.roll(1, 1), y.roll(1, 1))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in w.values())
    assert w["up"].grad.norm() > 0
