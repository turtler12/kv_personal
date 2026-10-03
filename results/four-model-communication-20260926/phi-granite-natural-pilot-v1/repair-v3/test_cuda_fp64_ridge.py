from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load() -> Any:
    name = "phi_granite_cuda_fp64_ridge"
    spec = importlib.util.spec_from_file_location(name, HERE / "cuda_fp64_ridge.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dimensions = {"target_layers": 2}
        self.register_buffer("selected", torch.tensor([0, 1]))
        self.register_buffer("x_mean", torch.zeros(2, 1, 4))
        self.register_buffer("x_scale", torch.ones(2, 1, 4))
        self.register_buffer("y_mean", torch.zeros(2, 1, 1))
        self.register_buffer("y_scale", torch.ones(2, 1, 1))
        self.encoder = torch.nn.Parameter(torch.ones(2, 4, 1))
        self.decoder = torch.nn.Parameter(torch.zeros(2, 1, 1))


def proof(repair: Any, reports: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "phi-granite-fresh-adapter-initialization/v1",
        "cases": 16,
        "training_only": True,
        "seed": 2026100103,
        "dimensions": repair.EXPECTED_DIMENSIONS,
        "ridge": 0.01,
        "maximum_tokens": 16_384,
        "runtime_io_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "reports": reports,
        "case_ids": [f"train-{index}" for index in range(16)],
    }


def summary(shape: list[int], dtype: str, device: str) -> dict[str, Any]:
    return {
        "shape": shape,
        "dtype": dtype,
        "device": device,
        "maximum_absolute_value": 1.0,
        "sha256": "a" * 64,
    }


def layer(repair: Any, index: int) -> dict[str, Any]:
    row = {
        "layer": index,
        "source_layer": round(index * 31 / 39),
        "rows": repair.EXPECTED_ROWS,
        "ridge": 0.01,
        "ridge_diagonal": 0.01 * repair.EXPECTED_ROWS,
        "gram_float32": summary([256, 256], "torch.float32", "cpu"),
        "rhs_float32": summary([256, 2048], "torch.float32", "cpu"),
        "gram": summary([256, 256], "torch.float64", "cuda"),
        "rhs": summary([256, 2048], "torch.float64", "cuda"),
        "coefficient_fp64": summary([256, 2048], "torch.float64", "cuda"),
        "backward_error": 1e-14,
        "backward_error_maximum": repair.BACKWARD_ERROR_MAX,
        "backward_error_pass": True,
        "regularized_training_objective": 1.0,
        "zero_coefficient_training_objective": 2.0,
        "objective_to_zero_ratio": 0.5,
        "objective_no_worse_than_zero_with_1e_10_tolerance": True,
        "coefficient_fp32": summary([256, 2048], "torch.float32", "cpu"),
        "postcast_normalized_mse": 1.0,
        "postcast_report_finite": True,
    }
    if index == 0:
        row["gram"]["sha256"] = repair.LAYER0_GRAM_FP64_SHA256
        row["rhs"]["sha256"] = repair.LAYER0_RHS_FP64_SHA256
    return row


def test_backward_error_accepts_exact_solution_and_rejects_bad_one() -> None:
    repair = load()
    matrix = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    rhs = torch.tensor([[2.0], [1.0]], dtype=torch.float64)
    exact = torch.linalg.solve(matrix, rhs)
    assert repair.backward_error(matrix, exact, rhs, torch) < 1e-15
    assert repair.backward_error(matrix, torch.zeros_like(exact), rhs, torch) == 1.0


def test_regularized_objective_guard_accepts_fit_and_rejects_broken_solution() -> None:
    repair = load()
    latent = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    target = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    valid = repair._objective_guard(
        latent, target, torch.tensor([[0.9]], dtype=torch.float64), ridge_diagonal=0.1
    )
    assert valid["objective_no_worse_than_zero_with_1e_10_tolerance"] is True
    with pytest.raises(repair.CudaFp64RidgeError, match="worse than the zero"):
        repair._objective_guard(
            latent,
            target,
            torch.tensor([[100.0]], dtype=torch.float64),
            ridge_diagonal=0.1,
        )


def test_exact_system_matches_frozen_float32_operation_order() -> None:
    repair = load()
    latent = torch.tensor([[1.25, -0.5], [0.75, 2.0]], dtype=torch.float32)
    target = torch.tensor([[2.0], [-1.0]], dtype=torch.float32)
    expected_gram = latent.T @ latent
    expected_gram.diagonal().add_(0.02)
    expected_rhs = latent.T @ target
    gram, rhs = repair._exact_original_system(
        latent, target, ridge_diagonal=0.02
    )
    assert gram.dtype == rhs.dtype == torch.float32
    assert torch.equal(gram, expected_gram)
    assert torch.equal(rhs, expected_rhs)


def test_initializer_preserves_sampling_and_records_every_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repair = load()
    observed: list[tuple[tuple[int, ...], tuple[int, ...], float]] = []

    def cpu_reference(
        latent: Any,
        target: Any,
        *,
        ridge_diagonal: float,
        torch: Any,
        layer: int,
        emit: Any,
    ) -> tuple[Any, dict[str, Any]]:
        latent64, target64 = latent.double(), target.double()
        matrix = latent64.T @ latent64
        matrix.diagonal().add_(ridge_diagonal)
        rhs = latent64.T @ target64
        coefficient = torch.linalg.solve(matrix, rhs)
        coefficient32 = coefficient.float()
        mse = float((latent64 @ coefficient32.double() - target64).square().mean())
        assert layer == len(observed)
        emit({"layer": layer, "stage": "test"})
        observed.append((tuple(latent.shape), tuple(target.shape), ridge_diagonal))
        return coefficient32, {
            "gram": {},
            "rhs": {},
            "coefficient_fp64": {},
            "backward_error": repair.backward_error(matrix, coefficient, rhs, torch),
            "backward_error_maximum": repair.BACKWARD_ERROR_MAX,
            "backward_error_pass": True,
            "regularized_training_objective": 0.0,
            "zero_coefficient_training_objective": 1.0,
            "objective_to_zero_ratio": 0.0,
            "objective_no_worse_than_zero_with_1e_10_tolerance": True,
            "coefficient_fp32": {},
            "postcast_normalized_mse": mse,
            "postcast_report_finite": True,
        }

    monkeypatch.setattr(repair, "_solve_cuda_fp64", cpu_reference)
    adapter = TinyAdapter()
    source = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    target = torch.tensor([[[1.0], [2.0], [3.0]], [[2.0], [1.0], [0.0]]])
    reports, diagnostics = repair.initialize_cuda_fp64(
        adapter,
        [{"source": source, "target": target}],
        torch=torch,
        evidence_sink=lambda _row: None,
    )
    assert observed == [((3, 1), (3, 1), 0.03), ((3, 1), (3, 1), 0.03)]
    assert [row["layer"] for row in reports] == [0, 1]
    assert [row["source_layer"] for row in diagnostics] == [0, 1]
    assert all(math.isfinite(row["normalized_mse"]) for row in reports)
    assert torch.isfinite(adapter.decoder).all()


def test_validation_record_requires_all_40_guarded_layers(tmp_path: Path) -> None:
    repair = load()
    reports = [
        {"layer": index, "rows": repair.EXPECTED_ROWS, "normalized_mse": 1.0}
        for index in range(40)
    ]
    layers = [layer(repair, index) for index in range(40)]
    record = repair.validation_record(
        {"layers": layers, "reports": reports}, proof(repair, reports)
    )
    assert record["layer_count"] == 40
    assert record["training_performed"] is False
    assert record["optimizer_created"] is False
    assert record["dev_accessed"] is False
    path = tmp_path / "validation.json"
    repair.write_validation(path, record)
    assert json.loads(path.read_text()) == record


@pytest.mark.parametrize(
    "mutation",
    ["missing", "backward", "objective", "postcast", "reports", "contract"],
)
def test_validation_record_fails_closed(mutation: str) -> None:
    repair = load()
    reports = [
        {"layer": index, "rows": repair.EXPECTED_ROWS, "normalized_mse": 1.0}
        for index in range(40)
    ]
    layers = [layer(repair, index) for index in range(40)]
    proof_reports = reports
    if mutation == "missing":
        layers.pop()
    elif mutation == "backward":
        layers[7]["backward_error"] = 1e-4
    elif mutation == "objective":
        layers[6]["objective_no_worse_than_zero_with_1e_10_tolerance"] = False
    elif mutation == "postcast":
        layers[8]["postcast_report_finite"] = False
    else:
        proof_reports = [*reports[:-1], {**reports[-1], "normalized_mse": 2.0}]
    initialization = proof(repair, proof_reports)
    if mutation == "contract":
        initialization["seed"] = 7
    with pytest.raises(repair.CudaFp64RidgeError, match="all-layer"):
        repair.validation_record(
            {"layers": layers, "reports": reports}, initialization
        )


def test_cuda_solver_refuses_cpu_only_runtime() -> None:
    repair = load()
    if torch.cuda.is_available():
        pytest.skip("CPU-only guard is specific to local verification")
    with pytest.raises(repair.CudaFp64RidgeError, match="CUDA is required"):
        repair._solve_cuda_fp64(
            torch.ones(2, 1),
            torch.ones(2, 1),
            ridge_diagonal=0.02,
            torch=torch,
            layer=0,
            emit=lambda _row: None,
        )


def test_production_gate_persists_failure_before_raise(tmp_path: Path) -> None:
    repair = load()
    sys.modules["cuda_fp64_ridge"] = repair
    name = "phi_granite_validate_repair"
    spec = importlib.util.spec_from_file_location(name, HERE / "validate_repair.py")
    assert spec is not None and spec.loader is not None
    validation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validation)
    journal = validation.DurableJournal(tmp_path / "layer-evidence.jsonl")
    with pytest.raises(repair.CudaFp64RidgeError, match="forced numeric failure"):
        repair._gate(
            False,
            "forced numeric failure",
            {"layer": 7, "stage": "cuda_fp64_solve", "backward_error": "Infinity"},
            journal.emit,
        )
    journal.close()
    assert json.loads((tmp_path / "layer-evidence.jsonl").read_text()) == {
        "layer": 7,
        "stage": "cuda_fp64_solve",
        "backward_error": "Infinity",
    }
    assert journal.binding()["events"] == 1
