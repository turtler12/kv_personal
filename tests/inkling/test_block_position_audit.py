import math

import torch

from scripts.inkling_block_position_audit import attention, bias_at, counterfactual, tau


def record(position):
    origin = position - 1100
    keys = origin + torch.arange(1280)
    values = (position - keys).float().repeat(2, 1)
    return dict(positions=torch.tensor([position]), bias_key_origins=torch.tensor([origin]),
                bias_rows=values[None])


def test_original_and_rebased_opening_bias():
    r, head, position, start = record(16000), 12, 16000, 15745
    keys = torch.cat((torch.arange(head), torch.arange(start, position + 1)))
    original, rebased = counterfactual(r, 0, keys, head, start)
    assert torch.equal(original[:, :head], torch.zeros(2, head))
    assert torch.equal(rebased[0, :head], torch.arange(267, 255, -1).float())
    assert torch.equal(original[:, head:], rebased[:, head:])
    _, terminal = counterfactual(r, 0, keys, head, position - 1151)
    assert not terminal[:, :head].count_nonzero()


def test_future_keys_masked_and_tau_not_applied_twice():
    r = record(10)
    assert torch.isneginf(bias_at(r, 0, torch.tensor([11]))).all()
    assert tau(8191) == 1
    assert math.isclose(tau(65535), 1 + .1 * math.log(8))
    q, k, v = torch.ones(2, 4), torch.ones(3, 4), torch.ones(3, 4)
    p, out = attention(q, k, v, torch.zeros(2, 3), torch.zeros(2))
    assert torch.allclose(p.exp().sum(-1), torch.ones(2))
    assert torch.allclose(out[:, 0], 3 * math.exp(2) / (1 + 3 * math.exp(2)) * torch.ones(2))
