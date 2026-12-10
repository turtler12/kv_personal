import pytest
import torch

from scripts.inkling_attention_aux_fit import GlobalAttentionAux
from scripts.inkling_progressive_attention import ProgressiveAttentionAux


@pytest.mark.parametrize("anchor", [5, 11, 17])
def test_identity_added_layers_preserve_nonzero_warm_predictions(anchor):
    torch.manual_seed(27)
    args = (12, 16, torch.zeros(12), torch.ones(12), torch.ones(8, 8, 2))
    old = GlobalAttentionAux(*args)
    with torch.no_grad():
        old.output.normal_(0, 0.1)
    new = ProgressiveAttentionAux(*args, anchor=anchor)
    new.initialize_from_single(old.state_dict())
    x = torch.randn(17, 12)
    for amp in [False, True]:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            first, all_layers = old.encode(x), new.encode(x)
            for group in range((anchor + 1) // 6, 8):
                assert torch.equal(first, all_layers[group])
                assert torch.equal(old.correction(first, group, 3), new.correction(all_layers, group, 3))


def test_trained_progressive_stages_remain_causal_and_use_early_context():
    torch.manual_seed(29)
    model = ProgressiveAttentionAux(12, 16, torch.zeros(12), torch.ones(12), torch.ones(8, 8, 2), anchor=5)
    with torch.no_grad():
        for block in model.stages.values():
            block.attn_out.weight.normal_(0, 0.05)
            block.ff[-1].weight.normal_(0, 0.05)
    x = torch.randn(23, 12, requires_grad=True)
    before = model.encode(x)
    changed = x.detach().clone()
    changed[13:] += 100
    assert torch.allclose(before[:, :13], model.encode(changed)[:, :13], rtol=1e-6, atol=1e-6)
    before[-1, -1].square().sum().backward()
    assert x.grad[0].abs().sum() > 0 and torch.isfinite(x.grad).all()
