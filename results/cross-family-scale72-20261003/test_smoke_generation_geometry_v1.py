"""Regression checks for valid early EOS versus truncated smoke generation."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('smoke_v4', HERE / 'validate_smoke_v4.py')
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(campaign):
    return json.loads((HERE / 'remote-evidence' / campaign / 'smoke/optimized-8k.json').read_text())


@pytest.mark.parametrize('campaign', ['campaign-v7', 'campaign-v9'])
def test_accepts_real_truncated_and_terminated_smoke(campaign):
    MODULE.require_smoke_generation_geometry(row(campaign))


@pytest.mark.parametrize('field,value', [
    ('final_cache_tokens', 8221),
    ('target_forward_lengths', [15, 1, 1, 1, 1]),
    ('terminated', False),
    ('generated_tokens', [151645]),
])
def test_rejects_wrong_decode_geometry(field, value):
    observed = copy.deepcopy(row('campaign-v9'))
    observed[field] = value
    with pytest.raises(AssertionError):
        MODULE.require_smoke_generation_geometry(observed)
