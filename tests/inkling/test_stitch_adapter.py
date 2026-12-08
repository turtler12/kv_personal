import copy

import pytest
import torch

from kvt_vllm.inkling_stitch_adapter import FORMAT, PredictedBank, expanded, prediction, solve_moments
from scripts.inkling_stitch_learned_screen import merged_cache


def test_streamed_moments_match_direct_ridge_and_residual_fit():
    torch.manual_seed(9)
    x = torch.randn(400, 7)
    center = x.mean(0)
    scale = x.std(0, unbiased=False)
    projection = torch.randn(7, 3) / 7**0.5
    u = expanded(x, center, scale, projection).double()
    truth = u @ torch.randn(11, 16, dtype=torch.float64)
    gram = torch.zeros(11, 11, dtype=torch.float64)
    cross = torch.zeros(11, 16, dtype=torch.float64)
    for a in range(0, len(x), 23):
        gram += u[a : a + 23].T @ u[a : a + 23]
        cross += u[a : a + 23].T @ truth[a : a + 23]
    w, b = solve_moments(gram / len(x), cross / len(x), 7)
    regularizer = torch.eye(8, dtype=torch.float64) * 0.01
    regularizer[-1, -1] = 0
    direct = torch.linalg.solve(u[:, :8].T @ u[:, :8] / len(x) + regularizer, u[:, :8].T @ truth / len(x))
    assert torch.allclose(w.double(), direct, atol=1e-6)
    state = dict(center=center, scale=scale, projection=projection, linear=w, residual=b)
    linear = prediction(x, state, "linear")
    residual = prediction(x, state, "residual")
    assert (residual.double() - truth).square().sum() < (linear.double() - truth).square().sum()


def test_predicted_bank_copies_all_eight_streams_at_original_positions():
    targets = torch.randn(8, 5, 4608).bfloat16()
    record = dict(format=FORMAT, native_target_features=False, positions=torch.arange(5), targets=targets)
    bank = PredictedBank(record)
    for a, b in [(0, 2), (2, 5)]:
        stack = torch.zeros(9, b - a, 4608, dtype=torch.bfloat16)
        blocks, inputs = bank.boundary("replay", torch.arange(a, b), stack, 0, None, 0, b - a, b - a)
        assert blocks == 6 and torch.equal(stack[:7], targets[:7, a:b])
        assert torch.equal(inputs[0], targets[7, a:b])
    assert bank.finish()["lower_prefill_layers_skipped"] == 36
    with pytest.raises(ValueError):
        bank.boundary("replay", torch.arange(5), torch.zeros(9, 5, 4608), 0, None, 0, 5, 5)
    record["native_target_features"] = True
    with pytest.raises(ValueError, match="native teacher"):
        PredictedBank(record)


def test_hybrid_uses_all_six_translated_lower_streams_and_only_upper_native_states():
    groups = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
    base = dict(format="native", runtime="pin", rank=0, world=8, prefix_length=2048, signature=list(range(48)))
    lower = dict(
        base,
        states=[dict(groups={k: torch.full((3,), float(i)) for k in groups}) for i in range(48)],
        translation={"ridge": "verified"},
    )
    upper = dict(base, states=[dict(groups={k: torch.full((3,), float(-i - 1)) for k in groups}) for i in range(48)])
    before = copy.deepcopy(lower)
    merged = merged_cache(lower, upper)
    for visit in range(48):
        expected = lower if visit < 36 else upper
        for name in groups:
            assert torch.equal(merged["states"][visit]["groups"][name], expected["states"][visit]["groups"][name])
            assert torch.equal(lower["states"][visit]["groups"][name], before["states"][visit]["groups"][name])
    upper["prefix_length"] = 1024
    with pytest.raises(ValueError, match="positions"):
        merged_cache(lower, upper)
