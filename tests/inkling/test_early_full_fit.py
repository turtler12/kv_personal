import torch

from scripts.inkling_early_full_fit import dual_factor, dual_weights, sample_rows


def test_dual_ridge_matches_primal_for_under_determined_features():
    torch.manual_seed(19)
    features = torch.randn(5, 12)
    target = torch.randn(5, 3)
    actual = dual_weights(features, target, dual_factor(features, 0.01))
    x, y = features.double(), target.double()
    expected = torch.linalg.solve(x.T @ x + torch.eye(12) * 0.01, x.T @ y).float()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_position_sampling_preserves_endpoints_and_unique_order():
    selected = sample_rows(2048, 128)
    assert len(selected) == 128 and selected[0] == 0 and selected[-1] == 2047
    assert (selected[1:] > selected[:-1]).all()
    torch.testing.assert_close(sample_rows(7, 128), torch.arange(7))
