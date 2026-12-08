import pytest
import torch

from kvt_vllm.inkling_distilled_pool import correct, pool_rows, token_scores
from kvt_vllm.inkling_routed_timing import route_after_capture


def test_learned_pool_commutes_with_linear_cache_projection():
    torch.manual_seed(53)
    x = torch.randn(51, 5)
    e = torch.randn(51, 3)
    w = torch.randn(8, 16)
    bins = [[2, 10], [10, 49]]
    score = token_scores(x, torch.randn(5))
    before = pool_rows(torch.cat([x, e], 1) @ w, bins, score)
    after = torch.cat([pool_rows(x, bins, score), pool_rows(e, bins, score)], 1) @ w
    torch.testing.assert_close(before, after)
    uniform = token_scores(x, torch.zeros(5))
    torch.testing.assert_close(pool_rows(x, bins, uniform), torch.stack([x[a:b].mean(0) for a, b in bins]))
    params = {"k_gain": torch.zeros(16), "k_bias": torch.zeros(16)}
    torch.testing.assert_close(correct(before, params, "cached_k"), before)


@pytest.mark.parametrize("mass,route", [(0.649, "native_fallback"), (0.65, "transfer")])
def test_routing_threshold_uses_pre_expansion_evidence(mass, route):
    probe = dict(original_ids_sha256="same", head=12, end=524, chunk=256, mass=[[mass, 1 - mass]] * 4)
    job = dict(
        replay={"original_boundary": {"input_ids_sha256": "same"}}, memory={"native_evidence_spans": [[12, 268]]}
    )
    got, stats = route_after_capture(job, probe)
    assert got == route and stats["wide_attention_mass"] == pytest.approx(mass)


def test_replay_competition_preserves_native_mass_and_changes_slot_gradient():
    from scripts.inkling_distilled_pool import loss
    from scripts.inkling_replay_pool_loss import split_prefix, with_replay

    n, stride, dim = 128, 16, 128
    pos = torch.arange(n) * stride
    omitted, replay = split_prefix(pos, "disjoint-training-document")
    assert torch.equal(torch.cat((omitted, replay)).sort().values, torch.arange(n))
    assert len(replay) == len(omitted) == 64
    torch.manual_seed(5)
    keys, values = (torch.randn(n, 8, dim) for _ in range(2))
    row = with_replay(
        dict(feature=keys.flatten(1), cached_k=keys, cached_v=values, true_cached_k=keys, true_cached_v=values),
        torch.zeros(1, 2, 8, dim),
        torch.zeros(8, 2, 3),
        torch.zeros(3, 8),
        torch.zeros(1, 2, 8),
        pos,
        torch.tensor([2048, 2080]),
        2048,
        "disjoint-training-document",
    )
    mass = row["mass"][0, 0, 0]
    torch.testing.assert_close(mass[:32], torch.full((32,), 2 * stride / (n * stride + 1)))
    torch.testing.assert_close(mass[32:-1], torch.full((64,), stride / (n * stride + 1)))
    assert mass[-1].item() == pytest.approx(1 / (n * stride + 1))
    params = {k: torch.zeros(8, dim, requires_grad=True) for k in ("k_gain", "k_bias", "v_gain", "v_bias")}
    params["selector"] = torch.zeros(8 * dim, requires_grad=True)
    objective, kl, readout = loss(row, params)
    objective.backward()
    assert kl > 0 and readout > 0 and params["v_gain"].grad.abs().sum() > 0
