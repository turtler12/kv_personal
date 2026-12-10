import torch

from kvt_vllm.inkling_first_projection import reconstruct


def weights():
    projection = torch.zeros(1024, 2304, dtype=torch.bfloat16)
    projection[:, :1024] = torch.eye(1024, dtype=torch.bfloat16)
    return {
        "attn_norm.weight": torch.ones(2304, dtype=torch.bfloat16),
        "attn.wk_dv.weight": projection,
        "attn.wv_dv.weight": projection,
        "attn.k_sconv.weight": torch.ones(1024, 1, 4, dtype=torch.bfloat16),
        "attn.v_sconv.weight": torch.ones(1024, 1, 4, dtype=torch.bfloat16),
    }


def test_first_projection_has_no_future_dependency_and_only_four_token_history():
    x = torch.randn(9, 2304, generator=torch.Generator().manual_seed(8)).bfloat16()
    baseline, _ = reconstruct(x, weights())
    changed = x.clone()
    changed[4] = changed[4] * -1
    actual, _ = reconstruct(changed, weights())
    for key in ("k", "v"):
        assert torch.equal(baseline[key][:4], actual[key][:4])
        assert torch.equal(baseline[key][8:], actual[key][8:])
        assert not torch.equal(baseline[key][4:8], actual[key][4:8])


def test_shapes_dtypes_and_raw_projection_differ_from_convolved_cache():
    x = torch.randn(7, 2304, generator=torch.Generator().manual_seed(9)).bfloat16()
    cache, raw = reconstruct(x, weights())
    for key in ("k", "v"):
        assert cache[key].shape == raw[key].shape == (7, 1024)
        assert cache[key].dtype == raw[key].dtype == torch.bfloat16
        assert not torch.equal(cache[key], raw[key])
    assert cache["k"].float().view(7, 8, 128).norm(dim=-1).max() < 22.8
