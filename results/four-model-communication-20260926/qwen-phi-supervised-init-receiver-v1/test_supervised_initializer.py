from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


HERE = Path(__file__).parent


def load_subject():
    path = HERE / "supervised_initializer.py"
    spec = importlib.util.spec_from_file_location(
        "supervised_initializer_under_test", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SUBJECT = load_subject()


def objective(x, y, coefficient, ridge):
    return float(
        (
            (x @ coefficient - y).square().sum() + ridge * coefficient.square().sum()
        ).item()
    )


def test_full_rank_matches_direct_ridge_solution_and_objective() -> None:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn((19, 5), generator=generator, dtype=torch.float64)
    y = torch.randn((19, 4), generator=generator, dtype=torch.float64)
    result = SUBJECT.fit_supervised_reduced_rank_ridge(x, y, rank=4, chunk_rows=3)
    gram = x.T @ x
    ridge = 0.01 * float(gram.diagonal().mean())
    direct = torch.linalg.solve(
        gram + ridge * torch.eye(5, dtype=torch.float64), x.T @ y
    )
    factored = result.encoder.double() @ result.decoder.double()
    assert torch.allclose(factored, direct, rtol=2e-6, atol=2e-6)
    assert result.encoder.dtype == result.decoder.dtype == torch.float32
    assert result.encoder.shape == (5, 4)
    assert result.decoder.shape == (4, 4)
    assert result.diagnostics["full_rank_lower_bound_gap"] == pytest.approx(
        0.0, abs=1e-10
    )
    assert result.diagnostics["postcast_objective"] == pytest.approx(
        objective(x, y, factored, ridge), rel=1e-12, abs=1e-12
    )
    assert result.diagnostics["cholesky_info"] == 0
    assert result.diagnostics["cholesky_relative_residual"] < 1e-12
    assert result.diagnostics["factorization_objective_relative_residual"] < 1e-12


def test_rank_truncation_is_optimal_in_ridge_metric_not_naive_weight_svd() -> None:
    generator = torch.Generator().manual_seed(19)
    scales = torch.tensor([0.05, 0.2, 1.0, 3.0, 12.0], dtype=torch.float64)
    x = torch.randn((41, 5), generator=generator, dtype=torch.float64) * scales
    y = torch.randn((41, 6), generator=generator, dtype=torch.float64)
    result = SUBJECT.fit_supervised_reduced_rank_ridge(x, y, rank=2, chunk_rows=7)
    gram = x.T @ x
    ridge = 0.01 * float(gram.diagonal().mean())
    direct = torch.linalg.solve(
        gram + ridge * torch.eye(5, dtype=torch.float64), x.T @ y
    )
    cholesky = torch.linalg.cholesky(gram + ridge * torch.eye(5, dtype=torch.float64))
    whitened = torch.linalg.solve_triangular(cholesky, x.T @ y, upper=False)
    best_rank_two = float(
        y.square().sum() - torch.linalg.svdvals(whitened)[:2].square().sum()
    )
    left, singular, right = torch.linalg.svd(direct, full_matrices=False)
    naive = (left[:, :2] * singular[:2]) @ right[:2]
    reduced = result.encoder.double() @ result.decoder.double()
    reduced_objective = objective(x, y, reduced, ridge)
    assert reduced_objective == pytest.approx(best_rank_two, rel=1e-9, abs=1e-7)
    assert reduced_objective == pytest.approx(
        result.diagnostics["reduced_rank_closed_form_objective"], rel=1e-9, abs=1e-7
    )
    assert reduced_objective < objective(x, y, naive, ridge) - 1e-5
    assert reduced_objective >= result.diagnostics["full_rank_ridge_objective"] - 1e-8
    assert reduced_objective < result.diagnostics["zero_objective"]


def test_known_low_rank_signal_and_deterministic_factors() -> None:
    generator = torch.Generator().manual_seed(23)
    x = torch.randn((64, 7), generator=generator)
    left = torch.randn((7, 2), generator=generator)
    right = torch.randn((2, 6), generator=generator)
    y = x @ left @ right
    first = SUBJECT.fit_supervised_reduced_rank_ridge(x, y, rank=2, chunk_rows=8)
    second = SUBJECT.fit_supervised_reduced_rank_ridge(x, y, rank=2, chunk_rows=31)
    assert torch.equal(first.encoder, second.encoder)
    assert torch.equal(first.decoder, second.decoder)
    prediction = x @ first.encoder @ first.decoder
    assert float((prediction - y).square().mean()) < 0.01
    assert first.diagnostics["deterministic_sign_rule"] == SUBJECT.SIGN_RULE
    assert first.diagnostics["initialization_train_targets_used"] is True
    assert first.diagnostics["dev_or_validation_targets_used"] is False
    assert first.diagnostics["factors_finite"] is True


def test_chunked_objective_does_not_depend_on_chunk_size() -> None:
    generator = torch.Generator().manual_seed(29)
    x = torch.randn((37, 9), generator=generator)
    y = torch.randn((37, 8), generator=generator)
    small = SUBJECT.fit_supervised_reduced_rank_ridge(x, y, rank=3, chunk_rows=1)
    large = SUBJECT.fit_supervised_reduced_rank_ridge(x, y, rank=3, chunk_rows=1000)
    assert small.diagnostics["reduced_rank_chunked_objective"] == pytest.approx(
        large.diagnostics["reduced_rank_chunked_objective"], rel=1e-12, abs=1e-10
    )
    assert small.diagnostics["postcast_objective"] == pytest.approx(
        large.diagnostics["postcast_objective"], rel=1e-12, abs=1e-10
    )


@pytest.mark.parametrize(
    ("x", "y", "kwargs", "match"),
    [
        (torch.ones(4), torch.ones((4, 2)), {}, "rank-2"),
        (
            torch.ones((4, 2), dtype=torch.int64),
            torch.ones((4, 2)),
            {},
            "float32 or float64",
        ),
        (torch.ones((4, 2)), torch.ones((3, 2)), {}, "row count"),
        (torch.zeros((4, 2)), torch.ones((4, 2)), {"rank": 2}, "ridge scale"),
        (
            torch.ones((4, 2)),
            torch.full((4, 2), float("nan")),
            {"rank": 2},
            "nonfinite",
        ),
        (torch.ones((4, 2)), torch.ones((4, 2)), {"rank": 3}, "outside"),
        (
            torch.ones((4, 2)),
            torch.ones((4, 2)),
            {"rank": 2, "ridge_fraction": 0.1},
            "exactly 0.01",
        ),
        (
            torch.ones((4, 2)),
            torch.ones((4, 2)),
            {"rank": 2, "chunk_rows": 0},
            "positive integer",
        ),
    ],
)
def test_invalid_inputs_fail_closed(x, y, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        SUBJECT.fit_supervised_reduced_rank_ridge(x, y, **kwargs)
