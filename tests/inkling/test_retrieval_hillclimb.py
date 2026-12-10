import pytest
import torch

from kvt_vllm.inkling_retrieval_probe import select_positions, swap_kind
from kvt_vllm.inkling_shared_global_mapper import predict
from scripts.inkling_overnight_evaluate import evaluate, receipts
from scripts.inkling_retrieval_panel import correct
from scripts.inkling_shared_global_fit import ORDER, SharedCorrection


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("native_all", 288),
        ("mapped", 0),
        ("native_gk", 8),
        ("native_gv", 8),
        ("native_gkv", 16),
        ("native_local", 80),
        ("native_conv", 192),
        ("native_local_conv", 272),
    ],
)
def test_state_swaps_change_only_intended_groups(arm, expected):
    groups = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
    assert sum(swap_kind(v, g, arm) for v in range(48) for g in groups) == expected


def test_training_sampling_handles_answer_in_native_suffix():
    positions = select_positions(128, [140, 145], 8)
    assert positions.tolist() == sorted(set(positions.tolist()))
    assert positions[0] == 0 and positions[-1] == 127
    assert not correct("135790 or 864209", "135790")
    assert correct("The final answer is 135790.", "135790")


def test_zero_residual_keeps_ridge_and_kv_share_the_input():
    g, r, d = len(ORDER), 3, 9
    model = SharedCorrection(5, 7, g, r)
    x = torch.randn(4, 5)
    loc, inv = torch.zeros(5), torch.ones(5)
    basis = torch.randn(g, d, r)
    scale = torch.ones(1, g, 1)
    assert torch.equal(predict(x, model, loc, inv, basis, scale), torch.zeros(4, g, d))
    with torch.no_grad():
        model.readout.weight.fill_(0.2)
    pred = predict(x, model, loc, inv, basis, scale)
    assert pred.shape == (4, g, d) and (pred[:, ::2] != 0).any() and (pred[:, 1::2] != 0).any()


def test_evaluator_rejects_partial_work_and_duplicate_rank(tmp_path):
    assert not evaluate(tmp_path)["passed"]
    rank = dict(rank=0, prefill_complete=True, native_tokens_observed=4, native_tokens_expected=4, prefix_length=16)
    with pytest.raises(ValueError, match="incomplete TP8"):
        receipts([rank] * 8)
