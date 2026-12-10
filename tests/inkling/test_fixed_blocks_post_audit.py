import copy

import pytest
import torch

from kvt_vllm.inkling_training import STATES
from scripts.inkling_fixed_blocks_post_audit import compare, converged


def envelope():
    return dict(identity="model", prefix_sha256="prompt", snapshot=dict(
        rank=0, world=8, prefix_length=30, signature="layout",
        states=[dict(kv_start=0, conv_start=27,
                     groups={s: torch.zeros(2, 3, dtype=torch.bfloat16) for s in STATES}) for _ in range(48)]))


def test_signed_zero_is_a_bit_difference():
    a = envelope()
    b = copy.deepcopy(a)
    b["snapshot"]["states"][5]["groups"]["cached_k"][0, 0] = -0.
    result = compare(a, b)
    assert result["compared"] == 288 and result["equal"] == 287
    assert result["differences"] == [dict(visit=5, state="cached_k", different_elements=1, numerically_equal=True)]


def test_original_positions_checked():
    a, b = envelope(), envelope()
    b["snapshot"]["states"][0]["kv_start"] = 1
    with pytest.raises(ValueError, match="positions"):
        compare(a, b)


def test_all_rank_request_convergence():
    block = dict(input_ids_sha256="hash", rank_receipts=[dict(
        rank=r, generation="generation", request_id="request", prefix_length=200,
        prefix_sha256="hash") for r in range(8)])
    assert converged(block)["rank_count"] == 8
    block["rank_receipts"][3]["request_id"] = "other"
    with pytest.raises(ValueError, match="request_id"):
        converged(block)
