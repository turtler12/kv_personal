from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


MODULE_PATH = Path(__file__).parents[1] / "benchmark_shared_trunk_speculative.py"
SPEC = importlib.util.spec_from_file_location("benchmark_shared_trunk_speculative", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_accepted_prefix_covers_rejection_and_full_acceptance() -> None:
    assert MODULE.accepted_prefix([1, 2, 3], [1, 9, 3]) == 1
    assert MODULE.accepted_prefix([1, 2, 3], [1, 2, 3]) == 3
    assert MODULE.accepted_prefix([1], [9]) == 0


def test_accepted_prefix_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal length"):
        MODULE.accepted_prefix([1, 2], [1])


def test_causal_mask_respects_absolute_cache_positions() -> None:
    mask = MODULE.causal_mask(2, 3, torch.device("cpu"), torch.float32)
    assert tuple(mask.shape) == (1, 1, 2, 5)
    assert torch.equal(mask[0, 0, 0, :4], torch.zeros(4))
    assert mask[0, 0, 0, 4] < -1e20
    assert torch.equal(mask[0, 0, 1], torch.zeros(5))
