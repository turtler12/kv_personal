import torch

from scripts.inkling_depth_fit import neighbors, ridge_factor
from scripts.inkling_ridge_capture import source_visits


def test_depth_six_never_reads_future_global_visit():
    layout = [{"type": "full" if i % 6 == 5 else "local"} for i in range(48)]
    assert neighbors(layout, 5, 6) == [5, 5]
    assert neighbors(layout, 47, 6) == [5, 5]
    assert neighbors(layout, 46, 6) == [4, 3]
    assert neighbors(layout, 5, 12) == [5, 11]
    assert neighbors(layout, 47, 12) == [11, 5]
    assert all(max(neighbors(layout, i, 12)) < 12 for i in range(48))


def test_full_depth_preserves_original_normalized_float_ties():
    layout = [{"type": "full" if i % 6 == 5 else "local"} for i in range(48)]
    assert neighbors(layout, 2, 48) == [2, 3]
    for visit in range(48):
        assert neighbors(layout, visit, 48) == source_visits(layout, layout, visit)


def test_factor_handles_duplicate_donor_features():
    torch.manual_seed(41)
    x = torch.randn(20, 3)
    x = torch.cat([x, x], 1)
    y = torch.randn(20, 2)
    w = torch.cholesky_solve(x.double().T @ y.double(), ridge_factor(x, 0.01))
    expected = torch.linalg.solve(x.double().T @ x.double() + torch.eye(6) * 0.01, x.double().T @ y.double())
    torch.testing.assert_close(w, expected)
