import math

import pytest
import torch

from kvt_vllm.inkling_state_difference import difference


def test_complete_state_error_is_element_weighted():
    value = difference(torch.tensor([2., 4., 0.]), torch.tensor([1., 2., 0.]))
    assert not value['exact'] and value['unequal_elements'] == 2
    assert value['elements'] == value['finite_elements'] == 3
    assert value['squared_error'] == 5 and value['reference_squared_norm'] == 5
    assert value['relative_l2'] == 1 and value['rms_error'] == math.sqrt(5/3)
    assert value['max_absolute_error'] == 2


def test_nonfinite_values_are_explicit_not_zero_error_parity():
    value = difference(torch.tensor([float('nan'), 1.]), torch.tensor([0., 1.]))
    assert not value['exact'] and value['nonfinite_elements'] == 1
    assert value['finite_elements'] == 1 and value['squared_error'] == 0


def test_geometry_and_dtype_are_not_broadcast():
    with pytest.raises(ValueError, match='geometry or dtype'):
        difference(torch.zeros(2), torch.zeros(1))
    with pytest.raises(ValueError, match='geometry or dtype'):
        difference(torch.zeros(2), torch.zeros(2, dtype=torch.bfloat16))
