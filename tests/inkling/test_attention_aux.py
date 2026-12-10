import pytest
import torch

from scripts.inkling_attention_aux_fit import GlobalAttentionAux


def test_full_attention_is_causal_and_all_past_positions_can_contribute():
    torch.manual_seed(5)
    net = GlobalAttentionAux(12, 16, torch.zeros(12), torch.ones(12), torch.ones(8, 8, 2), heads=4)
    x = torch.randn(32, 12, requires_grad=True)
    h = net.encode(x)
    altered = x.detach().clone()
    altered[17:] += torch.randn_like(altered[17:]) * 50
    assert torch.allclose(h[:17], net.encode(altered)[:17], atol=1e-6, rtol=1e-6)
    h[-1].square().sum().backward()
    assert x.grad[0].abs().sum() > 0
    assert torch.isfinite(x.grad).all()
    assert torch.equal(net.correction(h.detach(), 3, 0), torch.zeros(32, 2, 128))


@pytest.mark.parametrize("anchor", [5, 11, 17])
def test_disk_overlay_preserves_native_opening_and_exact_early_banks(anchor):
    from types import SimpleNamespace

    from kvt_vllm.inkling_attention_aux_map import apply_attention_correction

    tensors = {
        f"target/{rank}/{visit}/{state}": torch.ones(7, 2, dtype=torch.bfloat16)
        for rank in range(2)
        for visit in range(5, 48, 6)
        for state in ("cached_k", "cached_v", "conv_k")
    }
    embeddings = torch.zeros(7, 3)
    arena = SimpleNamespace(
        config={"length": 7, "target": {"identity": {"world": 2}}},
        tensor=lambda key: embeddings if key == "embeddings" else tensors[key],
        buffers={"target/0": torch.empty(1), "target/1": torch.empty(1)},
    )
    net = SimpleNamespace(
        width=128,
        heads=4,
        encode=lambda x: x,
        correction=lambda h, group, rank: torch.full((len(h), 2, 2), float(group + rank)),
    )
    weights = SimpleNamespace(
        w=torch.empty(1),
        exact=tuple(range(5, anchor + 1, 6)),
        anchor=anchor,
        attention=net,
        attention_sha256="pinned",
        attention_recipe={"format": "test"},
    )
    receipt = apply_attention_correction(arena, weights, 2)
    assert receipt["attention_weights_sha256"] == "pinned"
    for key, value in tensors.items():
        _, rank, visit, state = key.split("/")
        assert torch.equal(value[:2], torch.ones_like(value[:2]))
        if int(visit) > anchor and state != "conv_k":
            assert torch.equal(value[2:], torch.full_like(value[2:], 1 + int(visit) // 6 + int(rank)))
        else:
            assert torch.equal(value, torch.ones_like(value))
