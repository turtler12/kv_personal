import torch

from kvt_vllm.inkling_prefix_distill import key_stats, logits, prefix_metrics, solve, value_stats


def test_key_normals_match_query_weighted_explicit_design():
    torch.manual_seed(254)
    z = torch.randn(7, 3)
    q = torch.randn(4, 5)
    basis = torch.randn(5, 2)
    teacher = torch.randn(4, 7)
    parent = torch.randn(4, 7)
    a = 0.15
    g, c = key_stats(z, q, teacher, parent, basis, a)
    refg = torch.zeros_like(g)
    refc = torch.zeros_like(c)
    for qq, p, delta in zip(q, teacher.softmax(-1), teacher - parent, strict=True):
        design = (z[:, :, None] * (qq @ basis / 5**0.5)[None, None, :]).flatten(1)
        mz = p @ design
        refg += design.T @ (p[:, None] * design) - (1 - a) * torch.outer(mz, mz)
        refc += design.T @ (p * delta) - (1 - a) * mz * (p @ delta)
    torch.testing.assert_close(g, refg / 4)
    torch.testing.assert_close(c, refc / 4)


def test_value_fit_recovers_retrieved_vectors_and_oracle_ranking():
    torch.manual_seed(891)
    z = torch.randn(26, 4)
    true = torch.randn(4, 8)
    base = torch.randn(26, 8)
    target = base + z @ true
    q = torch.randn(20, 8)
    k = torch.randn(26, 8)
    att = logits(q, k, torch.zeros(20, 26))
    g, c = value_stats(z, att, att, target, base)
    w = solve(g, c, 0)
    torch.testing.assert_close(w, true, atol=1e-4, rtol=1e-4)
    mse, kl, top = prefix_metrics(att, att, target, base + z @ w)
    assert mse < 1e-10 and abs(kl) < 1e-7 and abs(top - 1) < 1e-6
