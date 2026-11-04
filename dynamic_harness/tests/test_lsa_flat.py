"""CPU tests for the D-LSA flat training-free indexer (lsa_flat.py)."""

import torch

from dynamic_harness import lsa_flat


class FakeModule:
    pass


def run_attn(q, k, v, enabled, **cfg_over):
    old = dict(lsa_flat.CFG)
    lsa_flat.CFG.update(enabled=enabled, **cfg_over)
    try:
        out, _ = lsa_flat.lsa_flat_attention(FakeModule(), q, k, v, None, scaling=q.shape[-1] ** -0.5)
    finally:
        lsa_flat.CFG.clear()
        lsa_flat.CFG.update(old)
    return out


def test_disabled_matches_sdpa():
    torch.manual_seed(0)
    q = torch.randn(1, 4, 64, 32)
    k = torch.randn(1, 2, 64, 32)
    v = torch.randn(1, 2, 64, 32)
    out = run_attn(q, k, v, enabled=False)
    k_r = lsa_flat._repeat_kv(k, 2)
    v_r = lsa_flat._repeat_kv(v, 2)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k_r, v_r, is_causal=True, scale=32 ** -0.5).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5)


def test_full_coverage_matches_dense():
    """With top_p == n_buckets every key is kept -> sparse read == dense attention."""
    torch.manual_seed(1)
    t = 1024
    q = torch.randn(1, 4, t, 32)
    k = torch.randn(1, 2, t, 32)
    v = torch.randn(1, 2, t, 32)
    out = run_attn(q, k, v, enabled=True, sink=4, window=8, top_p=1024,
                   bucket_size=16, bucket_cap=1024, latent_dim=16,
                   calib_tokens=t, qblock=256, kmeans_iters=2)
    k_r = lsa_flat._repeat_kv(k, 2)
    v_r = lsa_flat._repeat_kv(v, 2)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k_r, v_r, is_causal=True, scale=32 ** -0.5).transpose(1, 2)
    assert torch.allclose(out.float(), ref.float(), atol=1e-3), \
        (out.float() - ref.float()).abs().max()


def test_sparse_runs_and_is_finite():
    torch.manual_seed(2)
    t = 4096
    q = torch.randn(1, 4, t, 32)
    k = torch.randn(1, 2, t, 32)
    v = torch.randn(1, 2, t, 32)
    out = run_attn(q, k, v, enabled=True, sink=16, window=64, top_p=4,
                   bucket_size=64, bucket_cap=256, latent_dim=16,
                   calib_tokens=2048, qblock=512, kmeans_iters=3)
    assert torch.isfinite(out).all()
    assert out.shape == (1, t, 4, 32)


def test_early_rows_exact():
    """Rows inside sink+window must equal dense exactly (they keep every causal key)."""
    torch.manual_seed(3)
    t = 2048
    q = torch.randn(1, 2, t, 16)
    k = torch.randn(1, 1, t, 16)
    v = torch.randn(1, 1, t, 16)
    out = run_attn(q, k, v, enabled=True, sink=32, window=256, top_p=2,
                   bucket_size=64, bucket_cap=256, latent_dim=8,
                   calib_tokens=1024, qblock=512, kmeans_iters=2)
    k_r = lsa_flat._repeat_kv(k, 2)
    v_r = lsa_flat._repeat_kv(v, 2)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k_r, v_r, is_causal=True, scale=16 ** -0.5).transpose(1, 2)
    early = 32 + 256  # positions whose whole causal range is kept
    assert torch.allclose(out[:, :early].float(), ref[:, :early].float(), atol=1e-3)
