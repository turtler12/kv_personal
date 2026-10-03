from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("solver_probe_under_test", HERE / "solver_probe.py")
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_compare_solvers_distinguishes_corrupt_captured_matrix_from_fresh_reference() -> None:
    latent = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]], dtype=torch.float32
    )
    target = torch.tensor(
        [[1.0, -1.0], [0.5, 2.0], [1.5, 1.0], [2.5, -3.0]], dtype=torch.float32
    )
    ridge = 0.04
    fresh = latent.double().T @ latent.double() + ridge * torch.eye(2, dtype=torch.float64)
    rhs = latent.double().T @ target.double()
    captured = fresh.clone()
    captured[0, 0] = -0.01
    current = torch.linalg.solve(captured, rhs)

    row = probe.compare_solvers(
        captured_matrix=captured,
        captured_rhs=rhs,
        captured_solution=current,
        latent=latent,
        target=target,
        ridge_diagonal=ridge,
        torch=torch,
        include_gpu=False,
    )

    assert row["captured_matrix"]["minimum_eigenvalue"] < 0
    assert row["captured_cpu_cholesky_info"] != 0
    assert row["captured_cpu_cholesky"] is None
    assert row["fresh_float64_matrix"]["minimum_eigenvalue"] >= ridge
    assert row["fresh_float64_matrix"]["cholesky_info"] == 0
    assert row["fresh_cpu_lu"]["relative_equation_residual"] < 1e-12
    assert row["fresh_cpu_lu"]["no_worse_than_zero_with_1e_10_tolerance"] is True
    assert row["fresh_cpu_cholesky"]["relative_equation_residual"] < 1e-12
    assert row["fresh_cpu_lu_cholesky_max_abs_delta"] < 1e-12


def test_compare_solvers_records_stable_current_and_reference_solutions() -> None:
    generator = torch.Generator().manual_seed(2026100103)
    latent = torch.randn(40, 5, generator=generator)
    target = torch.randn(40, 7, generator=generator)
    ridge = 0.4
    matrix32 = latent.T @ latent
    matrix32.diagonal().add_(ridge)
    rhs32 = latent.T @ target
    matrix = matrix32.double()
    rhs = rhs32.double()
    solution = torch.linalg.solve(matrix, rhs)

    row = probe.compare_solvers(
        captured_matrix=matrix,
        captured_rhs=rhs,
        captured_solution=solution,
        latent=latent,
        target=target,
        ridge_diagonal=ridge,
        torch=torch,
        include_gpu=False,
    )

    assert row["captured_matrix"]["cholesky_info"] == 0
    assert row["captured_cpu_cholesky"] is not None
    assert row["captured_cpu_lu"]["relative_equation_residual"] < 1e-12
    assert row["captured_cpu_lu"]["no_worse_than_zero_with_1e_10_tolerance"] is True
    assert row["fresh_cpu_lu"]["normalized_training_mse"] >= 0
    assert math.isfinite(row["fresh_cpu_lu"]["ridge_objective"])


@pytest.mark.parametrize("mutation", ["bad_dtype", "bad_shape", "nonfinite", "zero_ridge"])
def test_compare_solvers_rejects_invalid_evidence(mutation: str) -> None:
    latent = torch.randn(8, 3)
    target = torch.randn(8, 4)
    ridge = 0.08
    matrix = latent.double().T @ latent.double() + ridge * torch.eye(3, dtype=torch.float64)
    rhs = latent.double().T @ target.double()
    solution = torch.linalg.solve(matrix, rhs)
    if mutation == "bad_dtype":
        matrix = matrix.float()
    elif mutation == "bad_shape":
        rhs = rhs[:-1]
    elif mutation == "nonfinite":
        solution[0, 0] = float("nan")
    else:
        ridge = 0.0
    with pytest.raises(ValueError):
        probe.compare_solvers(
            captured_matrix=matrix,
            captured_rhs=rhs,
            captured_solution=solution,
            latent=latent,
            target=target,
            ridge_diagonal=ridge,
            torch=torch,
            include_gpu=False,
        )
