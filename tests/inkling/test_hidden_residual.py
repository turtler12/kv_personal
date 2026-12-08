import torch

from scripts.inkling_hidden_residual_fit import factors, residual_gain


def test_hidden_correction_is_low_rank_and_excludes_unhelpful_direction():
    torch.manual_seed(37)
    x = torch.randn(60, 7)
    teacher = torch.randn(7, 2) @ torch.randn(2, 9)
    base = torch.randn(60, 9)
    y = base + x @ teacher
    left, right = factors(x, y - base, rank=2, penalty=1e-4)
    assert left.shape == (7, 2) and right.shape == (2, 9)
    delta = (x @ left) @ right
    assert residual_gain(delta, base, y) > 0.99
    assert residual_gain(-delta, base, y) == 0
    assert (y - base - delta).square().mean() < 1e-4
