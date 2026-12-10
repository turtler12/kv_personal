import torch

from kvt_vllm.inkling_attention_adapter import apply_head_correction
from scripts.inkling_attention_distill import distill_loss, fit_visit, weights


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


def test_key_only_fit_improves_heldout_attention_without_value_updates():
    torch.manual_seed(41)
    q = torch.randn(12, 3, 8, 128)
    keys = torch.randn(12, 12, 8, 128)
    values = torch.randn_like(keys)
    bias = torch.zeros(12, 8, 3, 12)
    sinks = torch.zeros(12, 3, 8)
    wk, wv = weights(2, "cpu"), weights(2, "cpu")
    original_values = {k: v.detach().clone() for k, v in wv.items()}
    _, _, before, after, selected = fit_visit(
        q,
        bias,
        sinks,
        keys,
        keys * 1.4,
        values,
        values,
        wk,
        wv,
        torch.arange(6),
        torch.arange(6, 9),
        torch.arange(9, 12),
        4,
        keys_only=True,
    )
    assert after[1] < before[1]
    assert all(torch.equal(original_values[k], v) for k, v in wv.items())
    assert all(torch.equal(original_values[k], v) for k, v in selected[1].items())
