import torch

from kvt_vllm.inkling_key_geometry import moments, rotate


def test_closed_form_attention_gradient_and_hessian_include_outside_mass():
    torch.manual_seed(11)
    shape = (3, 7)
    old = torch.randn(shape, dtype=torch.float64)
    gold = torch.randn_like(old)
    x = torch.randn(*shape, 4, dtype=torch.float64)
    theta = torch.randn(4, dtype=torch.float64, requires_grad=True)
    outside = torch.randn(3, dtype=torch.float64)

    def objective(t):
        p = old + x @ t
        big = torch.cat([p, outside[:, None]], 1)
        truth = torch.cat([gold, outside[:, None]], 1)
        return -0.5 * (
            (gold.softmax(-1) * p.log_softmax(-1)).sum(-1).mean()
            + (truth.softmax(-1) * big.log_softmax(-1)).sum(-1).mean()
        )

    grad, h = moments(old, gold, x, outside, theta)
    torch.testing.assert_close(grad, torch.autograd.grad(objective(theta), theta)[0])
    torch.testing.assert_close(h, torch.autograd.functional.hessian(objective, theta))


def test_procrustes_recovers_known_rotation():
    torch.manual_seed(203)
    x = torch.randn(60, 8)
    true = torch.linalg.qr(torch.randn(8, 8)).Q
    r = rotate(x.T @ (x @ true))
    torch.testing.assert_close(r, true, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(r.T @ r, torch.eye(8), atol=1e-6, rtol=1e-6)
