"""Qwen35Adapter.per_layer_capture on a tiny hybrid: attn_out / hidden of the full-attention layers (shapes, the
o_proj output, the layer output, autograd), the stage-2 layer choice, and the refusals (DeltaNet layer, attn_probs)."""

from __future__ import annotations

import pytest
import torch

from kvt.models.base import Capability, CapabilityError
from kvt.train.batching import per_layer_layers
from tests.models_qwen35.q35_tiny import tiny_adapter

T = 13


@pytest.fixture(scope="module")
def ad(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return tiny_adapter(tmp_path_factory.mktemp("q35plc"))


def test_capture_full_layers(ad) -> None:  # noqa: ANN001
    assert ad.has(Capability.ATTENTION_PROBS)
    layers = per_layer_layers(ad.cache.n_layers, 4)
    assert layers == ad.attn_layers == (3, 7)          # layer_every 4 selects exactly the full-attention layers
    ids = torch.randint(16, 97, (1, T), generator=torch.Generator().manual_seed(0)).to(ad.input_device)
    o_in: dict[int, torch.Tensor] = {}
    pre = [ad._layers()[i].self_attn.o_proj.register_forward_hook(
        lambda _m, _a, out, i=i: o_in.__setitem__(i, out)) for i in layers]
    try:
        with torch.no_grad(), ad.per_layer_capture(layers, attn_out=True, attn_probs=False, hidden=True) as tr:
            out = ad.forward(ids, ad.new_cache(1), position_ids=torch.arange(T)[None], hidden_layers=layers)
    finally:
        for h in pre:
            h.remove()
    d = ad.model.config.hidden_size
    assert sorted(tr.attn_out) == sorted(tr.hidden) == list(layers) and not tr.attn_probs
    for j, i in enumerate(layers):
        assert tr.attn_out[i].shape == (1, T, d) and tr.hidden[i].shape == (1, T, d)
        assert torch.equal(tr.attn_out[i], o_in[i])    # the self_attn output is the o_proj output
        assert torch.equal(tr.hidden[i], out.hidden[j])
    with torch.no_grad():                              # hooks are removed when the block ends
        ad.forward(ids, ad.new_cache(1), position_ids=torch.arange(T)[None])
    assert all(ad._layers()[i].self_attn._forward_hooks == {} for i in layers)


def test_capture_keeps_autograd(ad) -> None:  # noqa: ANN001
    emb = ad.model.model.embed_tokens
    ids = torch.randint(16, 97, (1, T), generator=torch.Generator().manual_seed(1)).to(ad.input_device)
    x = emb(ids).detach().requires_grad_(True)
    hook = emb.register_forward_hook(lambda _m, _a, _o: x)
    try:
        with ad.per_layer_capture((7,), attn_out=True, attn_probs=False, hidden=False) as tr:
            ad.model(input_ids=ids, position_ids=torch.arange(T, device=ids.device)[None], use_cache=False)
    finally:
        hook.remove()
    tr.attn_out[7].float().pow(2).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_refusals(ad) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="not full-attention"):
        ad.per_layer_capture((2, 3), attn_out=True, attn_probs=False, hidden=False)
    with pytest.raises(CapabilityError):
        ad.per_layer_capture((3,), attn_out=True, attn_probs=True, hidden=False)
