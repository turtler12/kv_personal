from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("solver_backend_under_test", HERE / "solver_backend.py")
assert SPEC is not None and SPEC.loader is not None
backend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backend)


THRESHOLDS = {
    "valid_backward_error_max": 1e-10,
    "failed_backward_error_min": 1e-6,
    "solution_relative_difference_max": 1e-10,
}


def _system() -> tuple[Any, Any, Any]:
    matrix = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    rhs = torch.tensor([[1.0, 2.0, -1.0], [2.0, -1.0, 4.0]], dtype=torch.float64)
    solution = torch.linalg.solve(matrix, rhs)
    return matrix, rhs, solution


def test_pipeline_persists_evidence_before_trials_and_compares_layouts(
    tmp_path: Path,
) -> None:
    matrix, rhs, original = _system()

    def cuda_solve(left: Any, right: Any) -> tuple[Any, float]:
        value = torch.linalg.solve(left, right)
        return value, backend.torch_backward_error(left, value, right, torch)

    def cuda_residual(left: Any, value: Any, right: Any) -> float:
        return backend.torch_backward_error(left, value, right, torch)

    output = tmp_path / "run"
    result = backend.run_backend_pipeline(
        output=output,
        matrix=matrix,
        rhs=rhs,
        original=original,
        input_bindings={"matrix": {}, "rhs": {}, "original_solution": {}},
        thresholds=THRESHOLDS,
        torch=torch,
        np=np,
        cuda_solver=cuda_solve,
        cuda_residual=cuda_residual,
        expected_matrix_shape=(2, 2),
        expected_rhs_shape=(2, 3),
    )

    assert (output / "input-evidence.json").is_file()
    assert result["classification"] == "BACKEND_DIAGNOSIS_INCONCLUSIVE"
    assert result["trials"]["numpy_c"]["numpy_independent_backward_error"] < 1e-15
    assert result["trials"]["numpy_f"]["rhs_f_contiguous"] is True
    assert result["trials"]["numpy_c"]["relative_difference_to_numpy_f"] == 0
    assert result["trials"]["numpy_c"]["relative_difference_to_cuda_fp64"] == 0
    for name in ("torch_cpu_8", "torch_cpu_1", "numpy_c", "numpy_f", "cuda_fp64"):
        assert Path(result["trials"][name]["binding"]["path"]).is_file()
        assert result["trials"][name]["gpu_independent_backward_error"] < 1e-15


def test_pipeline_retains_input_receipt_when_system_is_unsafe(tmp_path: Path) -> None:
    matrix, rhs, original = _system()
    matrix[0, 0] = float("nan")
    output = tmp_path / "unsafe"
    with pytest.raises(ValueError, match="unsafe"):
        backend.run_backend_pipeline(
            output=output,
            matrix=matrix,
            rhs=rhs,
            original=original,
            input_bindings={"matrix": {}, "rhs": {}, "original_solution": {}},
            thresholds=THRESHOLDS,
            torch=torch,
            np=np,
            expected_matrix_shape=(2, 2),
            expected_rhs_shape=(2, 3),
        )
    evidence = json.loads((output / "input-evidence.json").read_text())
    assert evidence["system"]["geometry_dtype_finite_exact"] is False
    assert not list(output.glob("*-solution.pt"))


def test_classification_supports_cpu_torch_backend_failure() -> None:
    trials = {
        "torch_cpu_8": {"numpy_independent_backward_error": 0.04},
        "torch_cpu_1": {"numpy_independent_backward_error": 0.03},
        "numpy_c": {
            "numpy_independent_backward_error": 1e-16,
            "relative_difference_to_numpy_f": 1e-16,
            "relative_difference_to_cuda_fp64": 1e-16,
        },
        "numpy_f": {"numpy_independent_backward_error": 1e-16},
        "cuda_fp64": {"numpy_independent_backward_error": 1e-16},
    }
    classification, failed = backend.classify_backend_evidence(trials, THRESHOLDS)
    assert classification == "CPU_TORCH_BACKEND_FAILURE_SUPPORTED"
    assert failed == []


def test_classification_distinguishes_thread_specific_and_layout_failure() -> None:
    common = {
        "torch_cpu_8": {"numpy_independent_backward_error": 0.04},
        "torch_cpu_1": {"numpy_independent_backward_error": 1e-16},
        "numpy_c": {
            "numpy_independent_backward_error": 1e-16,
            "relative_difference_to_numpy_f": 1e-16,
            "relative_difference_to_cuda_fp64": 1e-16,
        },
        "numpy_f": {"numpy_independent_backward_error": 1e-16},
        "cuda_fp64": {"numpy_independent_backward_error": 1e-16},
    }
    assert backend.classify_backend_evidence(common, THRESHOLDS)[0] == "CPU_TORCH_THREADING_SPECIFIC"
    common["torch_cpu_1"]["numpy_independent_backward_error"] = 0.03
    common["numpy_c"]["relative_difference_to_numpy_f"] = 0.1
    assert backend.classify_backend_evidence(common, THRESHOLDS)[0] == "RHS_LAYOUT_SPECIFIC"


@pytest.mark.parametrize("mutation", ["dtype", "shape", "nonfinite", "indefinite"])
def test_validate_exact_system_rejects_mutations(mutation: str) -> None:
    matrix = torch.eye(256, dtype=torch.float64)
    rhs = torch.ones((256, 2048), dtype=torch.float64)
    solution = rhs.clone()
    if mutation == "dtype":
        rhs = rhs.float()
    elif mutation == "shape":
        solution = solution[:, :-1]
    elif mutation == "nonfinite":
        rhs[0, 0] = float("inf")
    else:
        matrix[0, 0] = -1.0
    row = backend.validate_exact_system(matrix, rhs, solution, torch)
    if mutation == "indefinite":
        assert row["geometry_dtype_finite_exact"] is True
        assert row["positive_definite"] is False
    else:
        assert row["geometry_dtype_finite_exact"] is False
