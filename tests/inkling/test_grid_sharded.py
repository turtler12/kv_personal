import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_sharded import patch_bank


def test_patch_bank_reference_order_head_and_both_original_inputs():
    torch.manual_seed(7)
    kv = torch.randn(19, 2, 128).bfloat16()
    phi = torch.randn(19, 128)
    key, value = [torch.randn(385, 128) / 40 for _ in range(2)]
    expected = apply_weights(phi, kv, 12, key, value)
    k, v = kv[:, 0].clone(), kv[:, 1].clone()
    patch_bank(k, v, phi, 12, key, value)
    assert torch.equal(k, expected[:, 0]) and torch.equal(v, expected[:, 1])
    assert torch.equal(k[:12], kv[:12, 0]) and torch.equal(v[:12], kv[:12, 1])


def test_zero_key_and_empty_suffix_preserve_bytes():
    kv = torch.randn(12, 2, 128).bfloat16()
    phi = torch.randn(12, 128)
    zero = torch.zeros(385, 128)
    k, v = kv[:, 0].clone(), kv[:, 1].clone()
    patch_bank(k, v, phi, 12, zero, zero)
    assert torch.equal(torch.stack([k, v], 1), kv)
