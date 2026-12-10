import pytest
import torch

from scripts.inkling_uniform_value_audit import exact


def test_signed_zero_is_not_byte_equal():
    a = torch.tensor([0.0], dtype=torch.bfloat16)
    b = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert torch.equal(a, b)
    assert not exact(a, b)
    assert exact(a, a.clone())


def test_dtype_and_shape_must_match():
    with pytest.raises(AssertionError):
        exact(torch.ones(1, dtype=torch.float32), torch.ones(1, dtype=torch.bfloat16))
    with pytest.raises(AssertionError):
        exact(torch.ones(1, dtype=torch.bfloat16), torch.ones(2, dtype=torch.bfloat16))
