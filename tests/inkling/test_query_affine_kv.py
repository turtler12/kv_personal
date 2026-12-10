import torch

from scripts.inkling_query_affine_kv import fold_pair, loss


def test_affine_pairs_fold_without_chaining_new_keys_into_values():
    g = torch.Generator().manual_seed(18)
    x = torch.randn(6, 5, generator=g)
    w = torch.randn(5, 256, generator=g)
    b = torch.randn(256, generator=g)
    k = torch.randn(257, 128, generator=g) * 0.02
    v = torch.randn(257, 128, generator=g) * 0.03
    orig = x @ w + b
    expected = orig + torch.cat((orig, torch.ones(len(x), 1)), 1) @ torch.cat((k, v), 1)
    ww, bb = fold_pair(w, b, k, v)
    torch.testing.assert_close(x @ ww + bb, expected, rtol=1e-5, atol=3e-6)


def test_query_loss_ignores_impossible_future_and_preserves_native_sink():
    g = torch.Generator().manual_seed(5)
    q = torch.randn(2, 128, generator=g) * 0.1
    k = torch.randn(8, 128, generator=g)
    v = torch.randn(8, 128, generator=g)
    logits = torch.cat((q @ k.T, torch.tensor([[0.2], [-0.3]])), 1)
    logits[0, 7] = -torch.inf
    lp = logits.log_softmax(1)
    data = dict(
        q=q,
        logits=logits,
        truth=lp,
        v=v,
        z=torch.cat((k[2:6], v[2:6], torch.ones(4, 1)), 1),
        target=lp.exp()[:, :-1] @ v,
        head=2,
        end=6,
    )
    K = torch.zeros(257, 128, requires_grad=True)
    V = torch.zeros_like(K, requires_grad=True)
    l = loss(data, K, V)
    assert l.abs().max() < 1e-6
    l.sum().backward()
    assert K.grad.isfinite().all() and V.grad.isfinite().all()
