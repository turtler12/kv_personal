import torch

from kvt_vllm.inkling_stitch_token_residual import reduced_ridge


def test_reduced_ridge_full_rank_matches_normal_equations():
    x = torch.tensor([[1.0, 2.0], [3.0, -1.0], [0.0, 4.0]], dtype=torch.float64)
    y = torch.tensor([[2.0, 3.0, 4.0], [1.0, 2.0, 1.0], [2.0, -1.0, 3.0]], dtype=torch.float64)
    gram, cross = x.T @ x, x.T @ y
    left, right = reduced_ridge(gram, cross, 2, 0.125)
    assert torch.allclose(left @ right, torch.linalg.solve(gram + 0.125 * torch.eye(2), cross))


def test_one_direction_keeps_dominant_whitened_signal():
    gram = torch.diag(torch.tensor([1.0, 4.0], dtype=torch.float64))
    cross = torch.diag(torch.tensor([4.0, 2.0], dtype=torch.float64))
    left, right = reduced_ridge(gram, cross, 1, 0.0)
    assert torch.allclose(left @ right, torch.diag(torch.tensor([4.0, 0.0], dtype=torch.float64)))
