import torch
from kvt_vllm.inkling_periodic_aux import layout_positions
from kvt_vllm.inkling_prefix_adapt import correction, prefix_budget


def test_prefix_calibration_only_uses_true_contiguous_opening():
    for n in (92, 1724, 26000):
        b = prefix_budget(n, 12)
        assert 12 <= b <= 256
        assert layout_positions(n, 12, "bookends8")[:b] == list(range(b))


def test_unseen_tokens_get_only_the_affine_prediction():
    phi = torch.tensor([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]])
    ids = torch.tensor([4, 4, 6, 6])
    truth = torch.tensor([[9.0], [2.0], [-8.0], [-12.0]])
    x = torch.tensor([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
    a, m = correction(ids, phi, truth, torch.tensor([4, 5, 6]), x, 0.3)
    assert torch.equal(a[:1], a[1:2]) and m[1] == 0
    assert m[0] > 0 and m[2] < 0


def test_adaptation_preserves_exact_opening_and_an_unmodified_key_policy():
    from kvt_vllm.inkling_prefix_adapt import predict

    gen = torch.Generator().manual_seed(17)
    n, b = 8, 3
    w = dict(scale=torch.ones(64), prior=torch.zeros(65, 16384))
    z = torch.randn(n, 64, generator=gen).bfloat16()
    base = torch.randn(n, 16384, generator=gen).bfloat16()
    anchor = (base[:b].float() + 2).bfloat16()
    prior, adapted = predict(torch.arange(n), z, base, anchor, base[:b], w, ["prior", "0.3/1/0"])
    assert torch.equal(prior[:b], anchor) and torch.equal(adapted[:b], anchor)
    assert torch.equal(adapted.view(n, 16, 1024)[:, ::2], prior.view(n, 16, 1024)[:, ::2])
    assert not torch.equal(adapted[b:], prior[b:])
