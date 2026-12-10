import copy

import pytest
import torch

from kvt_vllm.inkling_training import STATES
from scripts.inkling_quarter_readout_overlay import combine


def envelopes(value, n=2050):
    out = []
    signature = [dict(window=None if v % 6 == 5 else 1024) for v in range(48)]
    for rank in range(8):
        states = []
        for visit in range(48):
            groups = {}
            for state in STATES:
                shape = (n, 1, 1) if visit % 6 == 5 and state in STATES[:2] else (3, 1)
                groups[state] = torch.full(shape, value, dtype=torch.bfloat16)
            states.append(dict(kv_start=0 if visit % 6 == 5 else n - 3, conv_start=n - 3, groups=groups))
        out.append(
            dict(
                identity=dict(model="same"),
                prefix_sha256="same-prefix",
                snapshot=dict(signature=signature, prefix_length=n, rank=rank, states=states),
            )
        )
    return out


def test_only_skipped_quarter_global_keys_and_values_change_signed_bits_preserved():
    native, donor = envelopes(-0.0), envelopes(2.0)
    targets, proof = combine(native, donor, 2050, 2)
    assert proof["protected_groups"] == 2176 and proof["protected_heads"] == 128
    assert proof["changed_gap_intervals"] == 128
    for rank in range(8):
        for visit in range(5, 48, 6):
            for state in STATES[:2]:
                tensor = targets[rank]["snapshot"]["states"][visit]["groups"][state]
                assert bool((tensor[2:1026] == 2).all())
                assert bool(torch.signbit(tensor[:2]).all())
                assert bool(torch.signbit(tensor[1026:]).all())
                assert bool(torch.signbit(native[rank]["snapshot"]["states"][visit]["groups"][state]).all())
    assert proof["only_skipped_global_KV_changed"] and proof["signed_bits"]


def test_donor_requires_same_original_prefix_model_and_layout():
    native, donor = envelopes(1.0), envelopes(2.0)
    changed = copy.deepcopy(donor)
    changed[0]["prefix_sha256"] = "unrelated"
    with pytest.raises(AssertionError):
        combine(native, changed, 2050, 2)
    changed = copy.deepcopy(donor)
    changed[0]["snapshot"]["states"][5]["kv_start"] = 1
    with pytest.raises(AssertionError):
        combine(native, changed, 2050, 2)
