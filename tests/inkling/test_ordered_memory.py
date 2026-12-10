import torch

from kvt_vllm.inkling_ordered_memory import apply_residual, slot_features


def test_order_sensitive_control_has_same_width_and_uses_every_token():
    z = torch.arange(6 * 64).reshape(6, 64).bfloat16() / 512
    ids = torch.tensor([0, 1, 1, 1, 1, 2])
    rev = z.clone()
    rev[1:5] = z[1:5].flip(0)
    a, b = slot_features(z, ids, 3)
    c, d = slot_features(rev, ids, 3)
    assert a.shape == b.shape == (3, 128) and not torch.equal(a[1], c[1])
    assert torch.equal(b, d) and torch.equal(a[[0, 2]], c[[0, 2]])
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert not torch.count_nonzero(a[[0, 2], :64])


def test_ordered_residual_preserves_opening_and_zero_weights_are_exact():
    torch.manual_seed(7)
    base = torch.randn(9, 2, 128).bfloat16()
    x = torch.randn(9, 128).bfloat16()
    w = torch.randn(128, 128).bfloat16()
    assert torch.equal(base, apply_residual(base, x, 3, torch.zeros_like(w), torch.zeros_like(w)))
    out = apply_residual(base, x, 3, w, torch.zeros_like(w))
    assert (
        torch.equal(base[:3], out[:3])
        and torch.equal(base[:, 1], out[:, 1])
        and not torch.equal(base[3:, 0], out[3:, 0])
    )
