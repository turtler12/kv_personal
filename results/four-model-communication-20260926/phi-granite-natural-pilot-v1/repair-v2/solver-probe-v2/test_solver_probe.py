from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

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


def test_reproduction_mismatches_are_retained_individually() -> None:
    matrix = torch.eye(2, dtype=torch.float64)
    rhs = torch.ones(2, 3, dtype=torch.float64)
    row = probe.reproduction_evidence(
        helper_error={"type": "UnexpectedError", "message": "different"},
        solve_calls=39,
        captured_matrix=matrix,
        captured_rhs=rhs,
        captured_matrix_after=matrix + 0.25,
        captured_rhs_after=rhs,
        reconstructed_matrix=matrix + 0.5,
        reconstructed_rhs=rhs + 0.75,
        teacher_case_ids=["a", "b"],
        declaration_case_ids=["b", "a"],
        expected_case_ids=["a", "b"],
        torch=torch,
    )
    assert row["helper_error_exact"] is False
    assert row["solve_calls_exact_40"] is False
    assert row["matrix_unmodified_by_first_solve"] is False
    assert row["rhs_unmodified_by_first_solve"] is True
    assert row["captured_matrix_exactly_reconstructed"] is False
    assert row["captured_rhs_exactly_reconstructed"] is False
    assert row["captured_matrix_reconstruction_max_abs_delta"] == 0.5
    assert row["captured_rhs_reconstruction_max_abs_delta"] == 0.75
    assert row["teacher_inventory_exact"] is True
    assert row["declaration_inventory_exact"] is False
    assert row["all_original_predicates_exact"] is False


def test_solver_input_safety_requires_finite_exact_geometry() -> None:
    latent = torch.ones(4, 2)
    target = torch.ones(4, 3)
    matrix = torch.eye(2, dtype=torch.float64)
    rhs = torch.ones(2, 3, dtype=torch.float64)
    safe = probe.solver_input_safety(
        captured_matrix=matrix,
        captured_rhs=rhs,
        captured_solution=rhs,
        captured_matrix_after=matrix,
        captured_rhs_after=rhs,
        latent=latent,
        target=target,
        torch=torch,
    )
    assert safe == {
        "all_tensors": True,
        "all_cpu": True,
        "dtypes_exact": True,
        "geometry_safe": True,
        "all_finite": True,
        "safe_for_persistence_and_comparison": True,
    }
    bad_rhs = rhs.clone()
    bad_rhs[0, 0] = float("nan")
    unsafe = probe.solver_input_safety(
        captured_matrix=matrix,
        captured_rhs=bad_rhs,
        captured_solution=rhs,
        captured_matrix_after=matrix,
        captured_rhs_after=rhs,
        latent=latent,
        target=target,
        torch=torch,
    )
    assert unsafe["all_finite"] is False
    assert unsafe["safe_for_persistence_and_comparison"] is False


def test_safe_reproduction_mismatch_persists_all_inputs_then_runs_comparison(
    tmp_path: Path,
) -> None:
    latent = torch.randn(12, 3)
    target = torch.randn(12, 4)
    ridge = 0.12
    reconstructed = latent.T @ latent
    reconstructed.diagonal().add_(ridge)
    reconstructed_rhs = latent.T @ target
    captured = reconstructed.double() + torch.eye(3, dtype=torch.float64) * 0.001
    captured_rhs = reconstructed_rhs.double()
    solution = torch.linalg.solve(captured, captured_rhs)
    report: dict[str, Any] = {}
    compared = probe.run_post_helper_evidence_pipeline(
        output=tmp_path,
        report=report,
        sink={
            "captured_matrix_before": captured,
            "captured_rhs_before": captured_rhs,
            "captured_matrix_after": captured,
            "captured_rhs_after": captured_rhs,
            "captured_solution": solution,
        },
        helper_error={"type": "Different", "message": "retained"},
        solve_calls=1,
        reconstruct=lambda: (latent, target),
        paired_case_ids=["case"],
        declaration_case_ids=["case"],
        expected_case_ids=["case"],
        torch=torch,
        include_gpu=False,
    )
    assert report["input_safety"]["safe_for_persistence_and_comparison"] is True
    assert report["reproduction"]["all_original_predicates_exact"] is False
    assert report["reproduction_mismatch_retained"] is True
    assert report["scientific_comparison_complete"] is True
    assert Path(report["reproduction_evidence_receipt"]["path"]).is_file()
    assert all(Path(row["path"]).is_file() for row in report["captured_tensor_files"].values())
    assert all(
        Path(row["path"]).is_file() for row in report["reconstructed_tensor_files"].values()
    )
    assert compared["fresh_cpu_lu"]["relative_equation_residual"] < 1e-12


def test_unsafe_input_retains_raw_files_evidence_and_cleanup(tmp_path: Path) -> None:
    matrix = torch.eye(2, dtype=torch.float64)
    rhs = torch.ones(2, 2, dtype=torch.float64)
    solution = rhs.clone()
    latent = torch.ones(4, 2)
    target = torch.ones(4, 2)
    target[0, 0] = float("nan")
    report: dict[str, Any] = {}
    with pytest.raises(ValueError, match="nonfinite or geometrically unsafe") as caught:
        probe.run_post_helper_evidence_pipeline(
            output=tmp_path,
            report=report,
            sink={
                "captured_matrix_before": matrix,
                "captured_rhs_before": rhs,
                "captured_matrix_after": matrix,
                "captured_rhs_after": rhs,
                "captured_solution": solution,
            },
            helper_error=None,
            solve_calls=1,
            reconstruct=lambda: (latent, target),
            paired_case_ids=["case"],
            declaration_case_ids=["case"],
            expected_case_ids=["case"],
            torch=torch,
            include_gpu=False,
        )
    error = caught.value
    probe.finalize_report(report, {"strict_zero": True}, error)
    assert report["input_safety"]["safe_for_persistence_and_comparison"] is False
    assert Path(report["captured_evidence_receipt"]["path"]).is_file()
    assert Path(report["precomparison_evidence_receipt"]["path"]).is_file()
    assert all(Path(row["path"]).is_file() for row in report["captured_tensor_files"].values())
    assert all(
        Path(row["path"]).is_file() for row in report["reconstructed_tensor_files"].values()
    )
    assert report["strict_zero_cleanup"] is True
    assert report["probe_complete"] is False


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
