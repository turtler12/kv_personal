"""Small production-forward tests of rank-only initialization equivalence."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest
import torch

from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator


spec = importlib.util.spec_from_file_location("rank128_step0", Path(__file__).with_name("verify_rank128_step0_v1.py"))
assert spec and spec.loader
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def states():
    torch.manual_seed(42)
    geometry = (3, 4, 5, 6)
    old = CacheTranslator(*geometry, rank=64).state_dict()
    new = CacheTranslator(*geometry, rank=128).state_dict()
    old["weight"].normal_()
    old["bias"].normal_()
    for field in old:
        if field not in ("down", "up"):
            new[field] = old[field].clone()
    return old, new, geometry


def test_rank_only_initialization_is_identical():
    old, new, geometry = states()
    result = checker.compare_states(old, new, geometry=geometry)
    assert result["prediction_bit_identical"]
    assert result["prediction_max_abs_difference"] == 0


@pytest.mark.parametrize("field", ["weight", "x_mean", "up"])
def test_changed_initialization_is_rejected(field):
    old, new, geometry = states()
    new = deepcopy(new)
    new[field].flatten()[0] += 1
    with pytest.raises(AssertionError):
        checker.compare_states(old, new, geometry=geometry)
