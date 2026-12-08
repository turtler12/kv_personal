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
