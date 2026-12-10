import torch

from scripts.inkling_grid_query_distill import grouped_mass, losses


def test_grouped_attention_preserves_mass_suffix_and_sink():
    p = torch.tensor([[[0.1, 0.05, 0.25, 0.2, 0.15, 0.05, 0.2]]])
    result = grouped_mass(p, torch.tensor([0, 1, 1, 2]), 3)
    assert torch.allclose(result, torch.tensor([[[0.1, 0.3, 0.2, 0.15, 0.05, 0.2]]]))
    assert torch.allclose(result.sum(-1), p.sum(-1))


def test_both_banks_receive_finite_gradients_with_masked_future_suffix():
    seed = torch.Generator().manual_seed(4)

    def sample(*shape):
        return torch.randn(shape, generator=seed).bfloat16()

    row = dict(x=sample(2, 3, 5), q=sample(2, 3, 128), v=sample(2, 6, 128), h=1, m=4, truth=sample(2, 3, 128))
    row["base"] = sample(2, 3, 7)
    row["base"][:, 0, 5] = -torch.inf
    row["p"] = row["base"].float().softmax(-1).bfloat16()
    key = torch.zeros(2, 5, 128, requires_grad=True)
    value = torch.zeros_like(key, requires_grad=True)
    original = row["base"].clone()
    score = losses(row, key, value)
    assert score.shape == (2, 2) and score[:, 1].abs().max() < 1e-4
    score.sum().backward()
    assert torch.equal(row["base"], original)
    for grad in (key.grad, value.grad):
        assert grad.isfinite().all() and grad.abs().max() > 0


def test_conditional_loss_tracks_the_older_prefix_separately():
    q = torch.zeros(1, 2, 128, dtype=torch.bfloat16)
    prefix_values = torch.full((1, 2, 128), 2.0, dtype=torch.bfloat16)
    values = torch.cat(
        [torch.zeros_like(prefix_values[:, :1]), prefix_values, torch.zeros_like(prefix_values[:, :1])], 1
    )
    base = torch.zeros(1, 2, 5, dtype=torch.bfloat16)
    p = base.float().softmax(-1).bfloat16()
    original = (base.float().softmax(-1)[..., :-1] @ values.float()).bfloat16()
    row = dict(
        h=1,
        m=3,
        q=q,
        x=torch.ones(1, 2, 2, dtype=torch.bfloat16),
        v=values,
        base=base,
        p=p,
        truth=original,
        memory_truth=prefix_values,
    )
    k = torch.zeros(1, 2, 128)
    v = torch.zeros_like(k)
    before = losses(row, k, v)
    assert before.shape == (1, 4) and before[0, 2:].abs().max() < 1e-6
    v.fill_(0.5)
    assert losses(row, k, v)[0, 2] > 0.2
