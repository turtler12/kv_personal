"""Additive CUDA-FP64 ridge initializer for the frozen Phi-to-Granite adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any


BACKWARD_ERROR_MAX = 1e-10
EXPECTED_ROWS = 7_715
LAYER0_GRAM_FP64_SHA256 = "8e60a5463ebbf00b7946701a65f079db4d276c0d5349cc3c99569e769c5e0d20"
LAYER0_RHS_FP64_SHA256 = "4e0d063a8d57253383f6728d0be5b9e8281eadd5faa7299a146972b55058ac93"
REPORT_SCHEMA = "phi-granite-cuda-fp64-ridge-validation/v1"
EXPECTED_DIMENSIONS = {
    "source_layers": 32,
    "source_width": 6144,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}


class CudaFp64RidgeError(RuntimeError):
    """The guarded CUDA solve or its evidence failed validation."""


def _finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise CudaFp64RidgeError(f"{label} is nonfinite")
    return result


def _tensor_digest(value: Any) -> str:
    cpu = value.detach().cpu().contiguous()
    digest = hashlib.sha256(
        json.dumps(
            {"shape": list(cpu.shape), "dtype": str(cpu.dtype)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def _tensor_summary(value: Any, torch: Any) -> dict[str, Any]:
    if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
        raise CudaFp64RidgeError("ridge tensor must be finite")
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": value.device.type,
        "maximum_absolute_value": _finite(value.abs().max().item(), "tensor maximum"),
        "sha256": _tensor_digest(value),
    }


def _raw_tensor_summary(value: Any, torch: Any) -> dict[str, Any]:
    finite = isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all())
    return {
        "shape": list(value.shape) if isinstance(value, torch.Tensor) else None,
        "dtype": str(value.dtype) if isinstance(value, torch.Tensor) else None,
        "device": value.device.type if isinstance(value, torch.Tensor) else None,
        "finite": finite,
        "maximum_absolute_value": (
            _finite(value.abs().max().item(), "tensor maximum") if finite else None
        ),
        "sha256": _tensor_digest(value) if finite else None,
    }


def _gate(
    condition: bool,
    message: str,
    evidence: Mapping[str, Any],
    emit: Callable[[Mapping[str, Any]], None],
) -> None:
    emit(dict(evidence))
    if not condition:
        raise CudaFp64RidgeError(message)


def backward_error(matrix: Any, solution: Any, rhs: Any, torch: Any) -> float:
    """Return the normwise backward error for ``matrix @ solution = rhs``."""

    residual = torch.linalg.vector_norm(matrix @ solution - rhs)
    denominator = (
        torch.linalg.vector_norm(matrix) * torch.linalg.vector_norm(solution)
        + torch.linalg.vector_norm(rhs)
    )
    denominator_value = _finite(denominator.item(), "backward-error denominator")
    residual_value = _finite(residual.item(), "solve residual")
    if denominator_value == 0.0:
        return 0.0 if residual_value == 0.0 else math.inf
    return _finite(residual_value / denominator_value, "backward error")


def _objective_guard(
    latent: Any,
    target: Any,
    coefficient: Any,
    *,
    ridge_diagonal: float,
) -> dict[str, Any]:
    residual = latent @ coefficient - target
    regularized = _finite(
        (residual.square().sum() + ridge_diagonal * coefficient.square().sum()).item(),
        "regularized TRAIN objective",
    )
    zero = _finite(target.square().sum().item(), "zero-coefficient TRAIN objective")
    if regularized > zero * (1.0 + 1e-10):
        raise CudaFp64RidgeError(
            "CUDA FP64 ridge objective is worse than the zero coefficient"
        )
    return {
        "regularized_training_objective": regularized,
        "zero_coefficient_training_objective": zero,
        "objective_to_zero_ratio": regularized / zero if zero > 0.0 else 0.0,
        "objective_no_worse_than_zero_with_1e_10_tolerance": True,
    }


def _exact_original_system(
    latent: Any, target: Any, *, ridge_diagonal: float
) -> tuple[Any, Any]:
    """Reproduce the frozen initializer's float32 Gram/RHS operations exactly."""

    gram = latent.T @ latent
    gram.diagonal().add_(ridge_diagonal)
    rhs = latent.T @ target
    return gram, rhs


def _solve_cuda_fp64(
    latent: Any,
    target: Any,
    *,
    ridge_diagonal: float,
    torch: Any,
    layer: int,
    emit: Callable[[Mapping[str, Any]], None],
) -> tuple[Any, dict[str, Any]]:
    if not torch.cuda.is_available():
        raise CudaFp64RidgeError("CUDA is required for the guarded FP64 ridge solve")
    device = torch.device("cuda:0")
    gram32 = rhs32 = matrix = rhs = coefficient = None
    gpu_latent = gpu_target = None
    try:
        gram32, rhs32 = _exact_original_system(
            latent, target, ridge_diagonal=ridge_diagonal
        )
        matrix = gram32.to(device=device, dtype=torch.float64)
        rhs = rhs32.to(device=device, dtype=torch.float64)
        system_finite = bool(torch.isfinite(matrix).all()) and bool(torch.isfinite(rhs).all())
        gram32_record = _raw_tensor_summary(gram32, torch)
        rhs32_record = _raw_tensor_summary(rhs32, torch)
        matrix_record = _raw_tensor_summary(matrix, torch)
        rhs_record = _raw_tensor_summary(rhs, torch)
        layer0_exact = layer != 0 or (
            matrix_record["sha256"] == LAYER0_GRAM_FP64_SHA256
            and rhs_record["sha256"] == LAYER0_RHS_FP64_SHA256
        )
        _gate(
            system_finite and layer0_exact,
            "original float32 Gram/RHS is nonfinite or layer-0 binding changed",
            {
                "layer": layer,
                "stage": "exact_original_system",
                "gram_float32": gram32_record,
                "rhs_float32": rhs32_record,
                "gram_cuda_fp64": matrix_record,
                "rhs_cuda_fp64": rhs_record,
                "layer0_persisted_system_hashes_match": layer0_exact,
            },
            emit,
        )
        coefficient = torch.linalg.solve(matrix, rhs)
        coefficient_finite = bool(torch.isfinite(coefficient).all())
        error = backward_error(matrix, coefficient, rhs, torch) if coefficient_finite else math.inf
        _gate(
            coefficient_finite and error <= BACKWARD_ERROR_MAX,
            f"CUDA FP64 solve is invalid or backward error exceeds {BACKWARD_ERROR_MAX}",
            {
                "layer": layer,
                "stage": "cuda_fp64_solve",
                "coefficient_fp64": _raw_tensor_summary(coefficient, torch),
                "backward_error": error if math.isfinite(error) else "Infinity",
                "backward_error_maximum": BACKWARD_ERROR_MAX,
            },
            emit,
        )
        coefficient32 = coefficient.to(device="cpu", dtype=torch.float32)
        coefficient32_finite = bool(torch.isfinite(coefficient32).all())
        gpu_latent = latent.to(device=device, dtype=torch.float64)
        gpu_target = target.to(device=device, dtype=torch.float64)
        objective_error: str | None = None
        try:
            objective = _objective_guard(
                gpu_latent,
                gpu_target,
                coefficient,
                ridge_diagonal=ridge_diagonal,
            )
        except CudaFp64RidgeError as error_value:
            objective_error = str(error_value)
            objective = {
                "regularized_training_objective": None,
                "zero_coefficient_training_objective": None,
                "objective_to_zero_ratio": None,
                "objective_no_worse_than_zero_with_1e_10_tolerance": False,
            }
        residual32 = latent @ coefficient32 - target
        mse32 = residual32.square().mean()
        mse32_finite = bool(torch.isfinite(mse32))
        normalized_mse = float(mse32.item()) if mse32_finite else math.inf
        _gate(
            coefficient32_finite and objective_error is None and mse32_finite,
            objective_error or "post-cast coefficient or original float32 report is nonfinite",
            {
                "layer": layer,
                "stage": "postcast_and_objective",
                "coefficient_fp32": _raw_tensor_summary(coefficient32, torch),
                **objective,
                "original_float32_normalized_mse": (
                    normalized_mse if mse32_finite else "Infinity"
                ),
                "original_float32_report_finite": mse32_finite,
                "objective_error": objective_error,
            },
            emit,
        )
        evidence = {
            "gram_float32": _tensor_summary(gram32, torch),
            "rhs_float32": _tensor_summary(rhs32, torch),
            "gram": _tensor_summary(matrix, torch),
            "rhs": _tensor_summary(rhs, torch),
            "coefficient_fp64": _tensor_summary(coefficient, torch),
            "backward_error": error,
            "backward_error_maximum": BACKWARD_ERROR_MAX,
            "backward_error_pass": True,
            **objective,
            "coefficient_fp32": _tensor_summary(coefficient32, torch),
            "postcast_normalized_mse": normalized_mse,
            "postcast_report_finite": True,
        }
        return coefficient32, evidence
    finally:
        del gram32, rhs32, gpu_latent, gpu_target, matrix, rhs, coefficient
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def initialize_cuda_fp64(
    adapter: Any,
    captures: Sequence[Mapping[str, Any]],
    *,
    torch: Any,
    ridge: float = 0.01,
    maximum_tokens: int = 16_384,
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the frozen initializer with only Gram/RHS/solve moved to CUDA FP64."""

    if not captures or ridge <= 0 or maximum_tokens < 2:
        raise ValueError("initialization requires captures, positive ridge and >=2 tokens")
    reports: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    emit = evidence_sink if evidence_sink is not None else lambda _row: None
    expected_layers = int(adapter.dimensions["target_layers"])
    with torch.no_grad():
        for target_layer, source_layer in enumerate(adapter.selected.tolist()):
            xs, ys = [], []
            per_document = max(1, maximum_tokens // len(captures))
            for capture in captures:
                source, target = capture["source"], capture["target"]
                if source.shape[1] != target.shape[1]:
                    raise ValueError("training capture must already use target token positions")
                indices = torch.linspace(
                    0, source.shape[1] - 1, min(per_document, source.shape[1])
                ).long()
                xs.append(
                    torch.cat((source[source_layer, indices], source[0, indices]), -1)
                )
                ys.append(target[target_layer, indices])
            x, y = torch.cat(xs).float(), torch.cat(ys).float()
            if x.device.type != "cpu" or y.device.type != "cpu" or x.shape[0] < 2:
                raise CudaFp64RidgeError("aligned initializer rows must be CPU with >=2 rows")
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
                raise CudaFp64RidgeError("aligned initializer rows are nonfinite")
            xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            xscale = x.std(0, keepdim=True).clamp_min(0.01)
            yscale = y.std(0, keepdim=True).clamp_min(0.01)
            x, y = (x - xm) / xscale, (y - ym) / yscale
            latent = x @ adapter.encoder[target_layer]
            coefficient, solve = _solve_cuda_fp64(
                latent,
                y,
                ridge_diagonal=ridge * x.shape[0],
                torch=torch,
                layer=target_layer,
                emit=emit,
            )
            adapter.decoder[target_layer].copy_(coefficient)
            adapter.x_mean[target_layer].copy_(xm)
            adapter.x_scale[target_layer].copy_(xscale)
            adapter.y_mean[target_layer].copy_(ym)
            adapter.y_scale[target_layer].copy_(yscale)
            report = {
                "layer": target_layer,
                "rows": int(x.shape[0]),
                "normalized_mse": solve["postcast_normalized_mse"],
            }
            reports.append(report)
            diagnostics.append(
                {
                    "layer": target_layer,
                    "source_layer": int(source_layer),
                    "rows": int(x.shape[0]),
                    "ridge": ridge,
                    "ridge_diagonal": ridge * int(x.shape[0]),
                    **solve,
                }
            )
            del xs, ys, x, y, xm, ym, xscale, yscale, latent, coefficient
    if len(reports) != expected_layers or len(diagnostics) != expected_layers:
        raise CudaFp64RidgeError("CUDA FP64 initializer did not cover every target layer")
    return reports, diagnostics


def repaired_adapter_class(
    base_class: Any,
    torch: Any,
    diagnostics_sink: dict[str, Any],
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> Any:
    """Return a drop-in adapter class for the unchanged fresh-init helper."""

    class CudaFp64Adapter(base_class):
        def initialize(
            self,
            captures: Sequence[Mapping[str, Any]],
            *,
            ridge: float = 0.01,
            maximum_tokens: int = 16_384,
        ) -> list[dict[str, Any]]:
            reports, layers = initialize_cuda_fp64(
                self,
                captures,
                torch=torch,
                ridge=ridge,
                maximum_tokens=maximum_tokens,
                evidence_sink=evidence_sink,
            )
            diagnostics_sink["layers"] = layers
            diagnostics_sink["reports"] = reports
            return reports

    CudaFp64Adapter.__name__ = "CudaFp64PositionAwareAdapter"
    return CudaFp64Adapter


def _summary_valid(
    value: Any, *, shape: list[int], dtype: str, device: str
) -> bool:
    if not isinstance(value, Mapping) or set(value) != {
        "shape", "dtype", "device", "maximum_absolute_value", "sha256"
    }:
        return False
    maximum, digest = value.get("maximum_absolute_value"), value.get("sha256")
    return (
        value.get("shape") == shape
        and value.get("dtype") == dtype
        and value.get("device") == device
        and isinstance(maximum, (int, float))
        and not isinstance(maximum, bool)
        and math.isfinite(float(maximum))
        and float(maximum) >= 0.0
        and isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
    )


def _layer_valid(row: Any, index: int) -> bool:
    if not isinstance(row, Mapping) or set(row) != {
        "layer", "source_layer", "rows", "ridge", "ridge_diagonal",
        "gram_float32", "rhs_float32", "gram", "rhs", "coefficient_fp64", "backward_error",
        "backward_error_maximum", "backward_error_pass",
        "regularized_training_objective", "zero_coefficient_training_objective",
        "objective_to_zero_ratio",
        "objective_no_worse_than_zero_with_1e_10_tolerance",
        "coefficient_fp32", "postcast_normalized_mse", "postcast_report_finite",
    }:
        return False
    numeric = [
        row.get("backward_error"),
        row.get("regularized_training_objective"),
        row.get("zero_coefficient_training_objective"),
        row.get("objective_to_zero_ratio"),
        row.get("postcast_normalized_mse"),
    ]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
        for value in numeric
    ):
        return False
    regularized = float(row["regularized_training_objective"])
    zero = float(row["zero_coefficient_training_objective"])
    expected_ratio = regularized / zero if zero > 0.0 else 0.0
    return (
        row.get("layer") == index
        and row.get("source_layer") == round(index * 31 / 39)
        and row.get("rows") == EXPECTED_ROWS
        and row.get("ridge") == 0.01
        and row.get("ridge_diagonal") == 0.01 * EXPECTED_ROWS
        and _summary_valid(
            row.get("gram_float32"),
            shape=[256, 256],
            dtype="torch.float32",
            device="cpu",
        )
        and _summary_valid(
            row.get("rhs_float32"),
            shape=[256, 2048],
            dtype="torch.float32",
            device="cpu",
        )
        and _summary_valid(
            row.get("gram"), shape=[256, 256], dtype="torch.float64", device="cuda"
        )
        and _summary_valid(
            row.get("rhs"), shape=[256, 2048], dtype="torch.float64", device="cuda"
        )
        and _summary_valid(
            row.get("coefficient_fp64"),
            shape=[256, 2048],
            dtype="torch.float64",
            device="cuda",
        )
        and _summary_valid(
            row.get("coefficient_fp32"),
            shape=[256, 2048],
            dtype="torch.float32",
            device="cpu",
        )
        and float(row["backward_error"]) <= BACKWARD_ERROR_MAX
        and row.get("backward_error_maximum") == BACKWARD_ERROR_MAX
        and row.get("backward_error_pass") is True
        and regularized <= zero * (1.0 + 1e-10)
        and math.isclose(
            float(row["objective_to_zero_ratio"]), expected_ratio, rel_tol=1e-15
        )
        and row.get("objective_no_worse_than_zero_with_1e_10_tolerance") is True
        and row.get("postcast_report_finite") is True
        and (
            index != 0
            or (
                row["gram"]["sha256"] == LAYER0_GRAM_FP64_SHA256
                and row["rhs"]["sha256"] == LAYER0_RHS_FP64_SHA256
            )
        )
    )


def _report_valid(row: Any, index: int) -> bool:
    if not isinstance(row, Mapping) or set(row) != {"layer", "rows", "normalized_mse"}:
        return False
    mse = row.get("normalized_mse")
    return (
        row.get("layer") == index
        and row.get("rows") == EXPECTED_ROWS
        and isinstance(mse, (int, float))
        and not isinstance(mse, bool)
        and math.isfinite(float(mse))
        and float(mse) >= 0.0
    )


def validation_record(
    diagnostics: Mapping[str, Any],
    initialization_proof: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the persistable no-update validation record after helper success."""

    layers = diagnostics.get("layers")
    reports = diagnostics.get("reports")
    proof_contract = {
        "schema": initialization_proof.get("schema"),
        "cases": initialization_proof.get("cases"),
        "training_only": initialization_proof.get("training_only"),
        "seed": initialization_proof.get("seed"),
        "dimensions": initialization_proof.get("dimensions"),
        "ridge": initialization_proof.get("ridge"),
        "maximum_tokens": initialization_proof.get("maximum_tokens"),
        "runtime_io_performed": initialization_proof.get("runtime_io_performed"),
        "quality_certified": initialization_proof.get("quality_certified"),
        "promotion_allowed": initialization_proof.get("promotion_allowed"),
    }
    expected_contract = {
        "schema": "phi-granite-fresh-adapter-initialization/v1",
        "cases": 16,
        "training_only": True,
        "seed": 2026100103,
        "dimensions": EXPECTED_DIMENSIONS,
        "ridge": 0.01,
        "maximum_tokens": 16_384,
        "runtime_io_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    case_ids = initialization_proof.get("case_ids")
    if (
        proof_contract != expected_contract
        or not isinstance(case_ids, list)
        or len(case_ids) != 16
        or any(not isinstance(case_id, str) or not case_id for case_id in case_ids)
        or len(set(case_ids)) != 16
        or not isinstance(layers, list)
        or len(layers) != 40
        or any(not _layer_valid(row, index) for index, row in enumerate(layers))
        or not isinstance(reports, list)
        or len(reports) != 40
        or any(not _report_valid(row, index) for index, row in enumerate(reports))
        or reports != initialization_proof.get("reports")
    ):
        raise CudaFp64RidgeError("all-layer CUDA FP64 validation evidence is incomplete")
    return {
        "schema": REPORT_SCHEMA,
        "solver": "torch.linalg.solve/cuda/fp64",
        "layers": layers,
        "reports": reports,
        "layer_count": 40,
        "all_backward_errors_at_most_1e-10": True,
        "all_regularized_training_objectives_no_worse_than_zero": True,
        "all_postcast_coefficients_and_reports_finite": True,
        "initialization_contract": proof_contract,
        "initialization_case_ids": case_ids,
        "training_performed": False,
        "optimizer_created": False,
        "dev_accessed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }


def write_validation(path: Path, record: Mapping[str, Any]) -> None:
    """Persist an all-layer validation record without tensor payloads."""

    with path.open("x") as stream:
        json.dump(dict(record), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


__all__ = [
    "BACKWARD_ERROR_MAX",
    "CudaFp64RidgeError",
    "backward_error",
    "initialize_cuda_fp64",
    "repaired_adapter_class",
    "validation_record",
    "write_validation",
]
