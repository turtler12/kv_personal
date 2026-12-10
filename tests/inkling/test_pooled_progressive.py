import pytest
import torch
from torch.nn import functional as F

from scripts.inkling_pooled_progressive import PooledProgressiveAux, history_ranges, pooled_attention


def test_history_bins_partition_every_prior_block():
    begin, end = history_ranges(91)
    for block in range(91):
        rows = [i for left, right in zip(begin[block], end[block], strict=True) for i in range(left, right)]
        assert sorted(rows) == list(range(block))


@pytest.mark.parametrize("tokens", [1, 7, 8])
def test_first_block_equals_native_causal_attention(tokens):
    torch.manual_seed(tokens)
    q, k, v = [torch.randn(tokens, 2, 4) for _ in range(3)]
    expected = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True)
    assert torch.allclose(pooled_attention(q, k, v, 8), expected.transpose(0, 1), atol=2e-7, rtol=2e-6)


def test_uniform_keys_preserve_full_prefix_mean_with_count_weighting():
    q = torch.zeros(77, 2, 4)
    v = torch.randn_like(q)
    result = pooled_attention(q, q, v, 8)
    expected = v.cumsum(0) / torch.arange(1, 78)[:, None, None]
    assert torch.allclose(result, expected, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("progressive", [False, True])
def test_model_causality_global_gradient_and_zero_initial_residual(progressive):
    torch.manual_seed(87)
    model = PooledProgressiveAux(
        6, 16, torch.zeros(6), torch.ones(6), torch.ones(8, 8, 2), heads=4, block_size=8, progressive=progressive
    )
    x = torch.randn(37, 6, requires_grad=True)
    h = model.encode(x)
    assert h.shape == (8, 37, 16)
    assert torch.count_nonzero(model.correction(h, 7, 0)) == 0
    # Exercise nonidentity later stages, not just their zero initialization.
    with torch.no_grad():
        for stage in model.stages:
            stage.attn_out.weight.normal_(0, 0.02)
    altered = x.detach().clone()
    altered[13:] += torch.randn_like(altered[13:]) * 10
    before = model.encode(x)
    after = model.encode(altered)
    assert torch.allclose(before[:, :13], after[:, :13], atol=2e-6, rtol=2e-6)
    before[-1, -1].square().sum().backward()
    assert x.grad[0].abs().sum() > 0 and torch.isfinite(x.grad).all()


def test_readout_loss_preserves_native_head_and_suffix_and_backpropagates(monkeypatch):
    from torch import nn

    from scripts import inkling_pooled_readout_fit as fit
    from scripts.inkling_query_grounded_fit import attention

    torch.manual_seed(99)
    truth = torch.randn(8, 16, 1024)
    q = torch.randn(2, 1, 128)
    bias, sinks = torch.zeros(2, 1, 8), torch.zeros(2, 1)
    bias[0, :, 7] = -torch.inf
    _, target = attention(q, truth[:, 2, :128], truth[:, 3, :128], bias, sinks)
    monkeypatch.setattr(fit, "query_data", lambda capture, positions, pick: (q, bias, sinks, target))

    class ZeroResidual(nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = nn.Parameter(torch.zeros(2, 128))

        def encode(self, x):
            return x

        def correction(self, hidden, group, rank):
            return self.delta.expand(len(hidden), 2, 128)

    model = ZeroResidual()
    doc = dict(
        kv=dict(head_length=2, prefix_length=6, y=truth),
        x=torch.zeros(6, 1),
        queries={0: {"visits": {11: {"positions": torch.tensor([6, 7])}}}},
        prior=truth[:6].clone(),
    )
    # Exact BF16 cache inputs reproduce their own teacher distribution.
    doc["kv"]["y"] = doc["kv"]["y"].bfloat16().float()
    doc["prior"] = doc["kv"]["y"][:6].clone()
    _, target = attention(q, doc["kv"]["y"][:, 2, :128], doc["kv"]["y"][:, 3, :128], bias, sinks)
    doc["prior"][:2] += 200
    loss, metrics = fit.readout_loss(model, doc, [8])
    assert loss.abs() < 1e-6 and metrics.abs().max() < 1e-6
    doc["prior"][2:6, 2:4] += 0.25
    loss, metrics = fit.readout_loss(model, doc, [8])
    assert loss > 0 and torch.isfinite(metrics).all()
    loss.backward()
    assert model.delta.grad.abs().sum() > 0 and torch.isfinite(model.delta.grad).all()


def test_progressive_identity_initialization_matches_nonzero_single_stage_predictions():
    torch.manual_seed(19)
    args = (6, 16, torch.zeros(6), torch.ones(6), torch.ones(8, 8, 2))
    single = PooledProgressiveAux(*args, block_size=8, progressive=False)
    deep = PooledProgressiveAux(*args, block_size=8, progressive=True)
    with torch.no_grad():
        single.output.normal_(0, 0.01)
    missing, unexpected = deep.load_state_dict(single.state_dict(), strict=False)
    assert not unexpected and set(missing) == {"stages." + key for key in deep.stages.state_dict()}
    x = torch.randn(27, 6)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        h1, h7 = single.encode(x), deep.encode(x)
        for group in range(1, 8):
            assert torch.equal(single.correction(h1, group, 0), deep.correction(h7, group, 0))
