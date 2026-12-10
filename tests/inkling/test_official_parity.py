import pytest
import torch

from scripts.inkling_official_parity import compare


def test_state_parity_detects_one_changed_bfloat16_value():
    a = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    assert compare(a, a.clone())["exact"]
    b = a.clone()
    b[2, 3] += 1
    result = compare(a, b)
    assert not result["exact"] and result["differing_elements"] == 1
    assert result["max_abs_error"] == 1 and result["squared_error"] == 1
    assert result["actual_sha256"] != result["expected_sha256"]
    with pytest.raises(ValueError, match="geometry"):
        compare(a, b.flatten())
    with pytest.raises(ValueError, match="precision"):
        compare(a, b.float())
