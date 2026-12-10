import pytest
import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_value_only import ValueOnlyMap


@pytest.mark.parametrize("zero_sign", ["positive", "negative", "mixed"])
@pytest.mark.parametrize("length,head", [(1, 0), (12, 12), (513, 12), (8192, 12)])
def test_value_specialization_preserves_every_output_bit(length, head, zero_sign):
    torch.manual_seed(22)
    tokens = torch.randn(length, 128)
    kv = torch.randn(length, 2, 128).bfloat16()
    kv[::3, 0, :7] = -0.0
    key = torch.zeros(385, 128)
    if zero_sign == "negative":
        key.fill_(-0.0)
        tokens.abs_()
        kv.abs_()
    elif zero_sign == "mixed":
        key = torch.randn_like(key) * 0.0
    value = torch.randn(385, 128) / 32
    expected = apply_weights(tokens, kv, head, key, value)
    actual = ValueOnlyMap(key, value).apply(tokens, kv, head)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(actual[:head].view(torch.int16), kv[:head].view(torch.int16))


def test_reject_nonzero_keys_and_preserve_nonfinite_propagation():
    key = torch.zeros(385, 128)
    value = torch.zeros_like(key)
    key[0, 0] = 1
    with pytest.raises(ValueError):
        ValueOnlyMap(key, value)
    key.zero_()
    mapper = ValueOnlyMap(key, value)
    tokens = torch.zeros(2, 128)
    tokens[0, 0] = float("inf")
    kv = torch.zeros(2, 2, 128, dtype=torch.bfloat16)
    actual = mapper.apply(tokens, kv, 0)
    expected = apply_weights(tokens, kv, 0, key, value)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    assert torch.equal(actual[1].view(torch.int16), expected[1].view(torch.int16))
