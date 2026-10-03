"""One-layer TRAIN-only probe of the failed Phi-to-Granite ridge solve."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence


SCHEMA = "phi-granite-initializer-solver-probe/v2"
REPORT_SCHEMA = "phi-granite-initializer-solver-probe-report/v2"
V1_PROTOCOL_SHA256 = "36abe7bac70d883a6a8ff2e10b2857e5c7033cdd31e772c37a03a97f31dade42"
GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
PROTECTED_PID = 68068
OUTPUT_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v2/"
    "solver-probe-v2/run-v2"
)
RIDGE = 0.01
MAXIMUM_TOKENS = 16_384
INITIALIZATION_CASES = 16


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError(f"bound file changed: {path}")
    return path


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _tensor_sha256(value: Any) -> str:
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


def _tensor_record(value: Any, torch: Any) -> dict[str, Any]:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite": bool(torch.isfinite(value).all()),
        "maximum_absolute_value": _finite(
            value.detach().abs().max().cpu().item(), "tensor maximum"
        ),
        "sha256": _tensor_sha256(value),
    }


def reproduction_evidence(
    *,
    helper_error: Mapping[str, Any] | None,
    solve_calls: int,
    captured_matrix: Any,
    captured_rhs: Any,
    captured_matrix_after: Any,
    captured_rhs_after: Any,
    reconstructed_matrix: Any,
    reconstructed_rhs: Any,
    teacher_case_ids: Sequence[str],
    declaration_case_ids: Sequence[str],
    expected_case_ids: Sequence[str],
    torch: Any,
) -> dict[str, Any]:
    """Retain every former compound-guard predicate and its numerical delta."""

    tensors = (
        captured_matrix,
        captured_rhs,
        captured_matrix_after,
        captured_rhs_after,
        reconstructed_matrix,
        reconstructed_rhs,
    )
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise ValueError("reproduction evidence requires all solve tensors")
    matrix_unmodified = torch.equal(captured_matrix, captured_matrix_after)
    rhs_unmodified = torch.equal(captured_rhs, captured_rhs_after)
    matrix_exact = torch.equal(captured_matrix, reconstructed_matrix)
    rhs_exact = torch.equal(captured_rhs, reconstructed_rhs)
    matrix_delta = _finite(
        (captured_matrix - reconstructed_matrix).abs().max().item(),
        "captured/reconstructed matrix delta",
    )
    rhs_delta = _finite(
        (captured_rhs - reconstructed_rhs).abs().max().item(),
        "captured/reconstructed RHS delta",
    )
    result = {
        "expected_helper_error": {
            "type": "FreshAdapterInitError",
            "message": "ridge initialization report changed",
        },
        "observed_helper_error": dict(helper_error) if helper_error is not None else None,
        "helper_error_exact": helper_error
        == {
            "type": "FreshAdapterInitError",
            "message": "ridge initialization report changed",
        },
        "solve_calls": solve_calls,
        "solve_calls_exact_40": solve_calls == 40,
        "matrix_unmodified_by_first_solve": matrix_unmodified,
        "rhs_unmodified_by_first_solve": rhs_unmodified,
        "solve_inputs_unmodified": matrix_unmodified and rhs_unmodified,
        "captured_matrix_exactly_reconstructed": matrix_exact,
        "captured_rhs_exactly_reconstructed": rhs_exact,
        "exact_captured_inputs_reconstructed": matrix_exact and rhs_exact,
        "captured_matrix_reconstruction_max_abs_delta": matrix_delta,
        "captured_rhs_reconstruction_max_abs_delta": rhs_delta,
        "teacher_case_ids": list(teacher_case_ids),
        "teacher_count": len(teacher_case_ids),
        "teacher_inventory_exact": list(teacher_case_ids) == list(expected_case_ids),
        "declaration_case_ids": list(declaration_case_ids),
        "declaration_count": len(declaration_case_ids),
        "declaration_inventory_exact": list(declaration_case_ids)
        == list(expected_case_ids),
        "expected_case_ids": list(expected_case_ids),
    }
    result["all_original_predicates_exact"] = all(
        result[key] is True
        for key in (
            "helper_error_exact",
            "solve_calls_exact_40",
            "solve_inputs_unmodified",
            "exact_captured_inputs_reconstructed",
            "teacher_inventory_exact",
            "declaration_inventory_exact",
        )
    )
    return result


def solver_input_safety(
    *,
    captured_matrix: Any,
    captured_rhs: Any,
    captured_solution: Any,
    captured_matrix_after: Any,
    captured_rhs_after: Any,
    latent: Any,
    target: Any,
    torch: Any,
) -> dict[str, Any]:
    values = {
        "captured_matrix": captured_matrix,
        "captured_rhs": captured_rhs,
        "captured_solution": captured_solution,
        "captured_matrix_after": captured_matrix_after,
        "captured_rhs_after": captured_rhs_after,
        "latent": latent,
        "target": target,
    }
    tensors = all(isinstance(value, torch.Tensor) for value in values.values())
    cpu = tensors and all(value.device.type == "cpu" for value in values.values())
    dtypes = tensors and all(
        value.dtype == (torch.float32 if name in {"latent", "target"} else torch.float64)
        for name, value in values.items()
    )
    geometry = tensors and (
        captured_matrix.ndim == 2
        and captured_matrix.shape[0] == captured_matrix.shape[1] == latent.shape[1]
        and tuple(captured_matrix_after.shape) == tuple(captured_matrix.shape)
        and tuple(captured_rhs.shape) == (latent.shape[1], target.shape[1])
        and tuple(captured_rhs_after.shape) == tuple(captured_rhs.shape)
        and tuple(captured_solution.shape) == tuple(captured_rhs.shape)
        and latent.ndim == target.ndim == 2
        and latent.shape[0] == target.shape[0]
    )
    finite = tensors and all(bool(torch.isfinite(value).all()) for value in values.values())
    return {
        "all_tensors": tensors,
        "all_cpu": cpu,
        "dtypes_exact": dtypes,
        "geometry_safe": geometry,
        "all_finite": finite,
        "safe_for_persistence_and_comparison": tensors and cpu and dtypes and geometry and finite,
    }


def _relative_equation_residual(matrix: Any, coefficient: Any, rhs: Any, torch: Any) -> float:
    numerator = torch.linalg.vector_norm(matrix @ coefficient - rhs).double()
    denominator = (
        torch.linalg.vector_norm(matrix).double()
        * torch.linalg.vector_norm(coefficient).double()
        + torch.linalg.vector_norm(rhs).double()
    )
    if float(denominator.item()) == 0:
        return 0.0 if float(numerator.item()) == 0 else math.inf
    return _finite((numerator / denominator).cpu().item(), "relative equation residual")


def _solution_record(
    matrix: Any,
    rhs: Any,
    coefficient: Any,
    latent: Any,
    target: Any,
    ridge_diagonal: float,
    torch: Any,
) -> dict[str, Any]:
    prediction = latent @ coefficient
    residual = prediction - target
    residual_square = residual.double().square().sum()
    coefficient_square = coefficient.double().square().sum()
    ridge_objective = _finite(
        (residual_square + ridge_diagonal * coefficient_square).cpu().item(),
        "ridge objective",
    )
    zero_objective = _finite(target.double().square().sum().cpu().item(), "zero objective")
    return {
        "coefficient": _tensor_record(coefficient, torch),
        "relative_equation_residual": _relative_equation_residual(
            matrix, coefficient, rhs, torch
        ),
        "normalized_training_mse": _finite(
            residual.double().square().mean().cpu().item(), "training MSE"
        ),
        "ridge_objective": ridge_objective,
        "zero_coefficient_objective": zero_objective,
        "ridge_objective_to_zero_ratio": (
            ridge_objective / zero_objective if zero_objective > 0 else None
        ),
        "no_worse_than_zero_with_1e_10_tolerance": (
            ridge_objective <= zero_objective * (1.0 + 1e-10) + 1e-12
        ),
    }


def _matrix_record(matrix: Any, torch: Any) -> dict[str, Any]:
    symmetric = (matrix + matrix.T) / 2.0
    eigenvalues = torch.linalg.eigvalsh(symmetric.double())
    singular_values = torch.linalg.svdvals(matrix.double())
    minimum_eigenvalue = _finite(eigenvalues[0].cpu().item(), "minimum eigenvalue")
    maximum_eigenvalue = _finite(eigenvalues[-1].cpu().item(), "maximum eigenvalue")
    minimum_singular = _finite(singular_values[-1].cpu().item(), "minimum singular value")
    maximum_singular = _finite(singular_values[0].cpu().item(), "maximum singular value")
    cholesky, info = torch.linalg.cholesky_ex(symmetric.double(), check_errors=False)
    del cholesky
    return {
        **_tensor_record(matrix, torch),
        "maximum_symmetry_error": _finite(
            (matrix - matrix.T).abs().max().cpu().item(), "symmetry error"
        ),
        "minimum_eigenvalue": minimum_eigenvalue,
        "maximum_eigenvalue": maximum_eigenvalue,
        "negative_eigenvalues": int((eigenvalues < 0).sum().cpu().item()),
        "minimum_singular_value": minimum_singular,
        "maximum_singular_value": maximum_singular,
        "condition_number_2": (
            maximum_singular / minimum_singular if minimum_singular > 0 else None
        ),
        "cholesky_info": int(info.cpu().item()),
    }


def compare_solvers(
    *,
    captured_matrix: Any,
    captured_rhs: Any,
    captured_solution: Any,
    latent: Any,
    target: Any,
    ridge_diagonal: float,
    torch: Any,
    include_gpu: bool,
) -> dict[str, Any]:
    """Compare the exact intercepted solve with fresh float64 references."""

    if (
        captured_matrix.device.type != "cpu"
        or captured_rhs.device.type != "cpu"
        or captured_solution.device.type != "cpu"
        or latent.device.type != "cpu"
        or target.device.type != "cpu"
        or captured_matrix.dtype != torch.float64
        or captured_rhs.dtype != torch.float64
        or captured_solution.dtype != torch.float64
        or latent.dtype != torch.float32
        or target.dtype != torch.float32
        or tuple(captured_matrix.shape) != (latent.shape[1], latent.shape[1])
        or tuple(captured_rhs.shape) != (latent.shape[1], target.shape[1])
        or tuple(captured_solution.shape) != tuple(captured_rhs.shape)
        or latent.shape[0] != target.shape[0]
        or ridge_diagonal <= 0
    ):
        raise ValueError("solver probe tensor geometry or dtype changed")
    tensors = (captured_matrix, captured_rhs, captured_solution, latent, target)
    if any(not bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError("solver probe tensors must be finite")

    latent64 = latent.double()
    target64 = target.double()
    identity = torch.eye(latent.shape[1], dtype=torch.float64)
    fresh_matrix = latent64.T @ latent64 + ridge_diagonal * identity
    fresh_rhs = latent64.T @ target64
    cpu_lu = torch.linalg.solve(fresh_matrix, fresh_rhs)
    cholesky, info = torch.linalg.cholesky_ex(fresh_matrix, check_errors=False)
    if int(info.item()) != 0:
        raise ValueError("fresh CPU float64 ridge matrix is not positive definite")
    cpu_cholesky = torch.cholesky_solve(fresh_rhs, cholesky)
    current_cholesky, current_info = torch.linalg.cholesky_ex(
        (captured_matrix + captured_matrix.T) / 2.0, check_errors=False
    )
    current_cholesky_record = None
    if int(current_info.item()) == 0:
        current_solution = torch.cholesky_solve(captured_rhs, current_cholesky)
        current_cholesky_record = _solution_record(
            captured_matrix,
            captured_rhs,
            current_solution,
            latent64,
            target64,
            ridge_diagonal,
            torch,
        )
        del current_solution

    result: dict[str, Any] = {
        "ridge_diagonal": ridge_diagonal,
        "captured_matrix": _matrix_record(captured_matrix, torch),
        "captured_rhs": _tensor_record(captured_rhs, torch),
        "fresh_float64_matrix": _matrix_record(fresh_matrix, torch),
        "fresh_float64_rhs": _tensor_record(fresh_rhs, torch),
        "captured_cpu_lu": _solution_record(
            captured_matrix,
            captured_rhs,
            captured_solution,
            latent64,
            target64,
            ridge_diagonal,
            torch,
        ),
        "captured_cpu_cholesky": current_cholesky_record,
        "captured_cpu_cholesky_info": int(current_info.item()),
        "fresh_cpu_lu": _solution_record(
            fresh_matrix,
            fresh_rhs,
            cpu_lu,
            latent64,
            target64,
            ridge_diagonal,
            torch,
        ),
        "fresh_cpu_cholesky": _solution_record(
            fresh_matrix,
            fresh_rhs,
            cpu_cholesky,
            latent64,
            target64,
            ridge_diagonal,
            torch,
        ),
        "fresh_cpu_lu_cholesky_max_abs_delta": _finite(
            (cpu_lu - cpu_cholesky).abs().max().item(), "CPU solver delta"
        ),
    }
    if include_gpu:
        device = torch.device("cuda:0")
        gpu_latent = latent64.to(device)
        gpu_target = target64.to(device)
        gpu_identity = identity.to(device)
        gpu_matrix = gpu_latent.T @ gpu_latent + ridge_diagonal * gpu_identity
        gpu_rhs = gpu_latent.T @ gpu_target
        gpu_solution = torch.linalg.solve(gpu_matrix, gpu_rhs)
        gpu_cpu = gpu_solution.cpu()
        result["fresh_gpu_float64"] = {
            "matrix": _matrix_record(gpu_matrix.cpu(), torch),
            "rhs": _tensor_record(gpu_rhs.cpu(), torch),
            "solution": _solution_record(
                gpu_matrix.cpu(),
                gpu_rhs.cpu(),
                gpu_cpu,
                latent64,
                target64,
                ridge_diagonal,
                torch,
            ),
            "cpu_lu_max_abs_delta": _finite(
                (gpu_cpu - cpu_lu).abs().max().item(), "CPU/GPU coefficient delta"
            ),
            "cpu_matrix_max_abs_delta": _finite(
                (gpu_matrix.cpu() - fresh_matrix).abs().max().item(),
                "CPU/GPU matrix delta",
            ),
            "cpu_rhs_max_abs_delta": _finite(
                (gpu_rhs.cpu() - fresh_rhs).abs().max().item(), "CPU/GPU RHS delta"
            ),
        }
        del (
            gpu_latent,
            gpu_target,
            gpu_identity,
            gpu_matrix,
            gpu_rhs,
            gpu_solution,
            gpu_cpu,
        )
    del (
        latent64,
        target64,
        identity,
        fresh_matrix,
        fresh_rhs,
        cpu_lu,
        cholesky,
        cpu_cholesky,
        current_cholesky,
    )
    return result


def _save_tensor(path: Path, value: Any, torch: Any) -> dict[str, Any]:
    with path.open("xb") as stream:
        torch.save(value.detach().cpu(), stream)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def persist_tensor_inventory(
    output: Path, inventory: Mapping[str, Any], torch: Any
) -> dict[str, Any]:
    """Durably retain every available tensor before interpreting its validity."""

    bindings: dict[str, Any] = {}
    for name, value in inventory.items():
        if isinstance(value, torch.Tensor):
            bindings[name] = _save_tensor(output / f"layer0-{name}.pt", value, torch)
        else:
            bindings[name] = {"persisted": False, "observed_type": type(value).__name__}
    return bindings


def write_evidence_receipt(output: Path, name: str, value: Mapping[str, Any]) -> dict[str, Any]:
    path = output / name
    write(path, dict(value))
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def finalize_report(
    report: dict[str, Any], cleanup: Mapping[str, Any] | None, primary: BaseException | None
) -> None:
    report["cleanup"] = dict(cleanup) if cleanup is not None else None
    report["strict_zero_cleanup"] = cleanup is not None and cleanup.get("strict_zero") is True
    report["probe_complete"] = (
        primary is None
        and report["strict_zero_cleanup"] is True
        and report.get("reusable_numerical_inputs_persisted") is True
        and report.get("scientific_comparison_complete") is True
        and report.get("teacher_count") == 16
        and report.get("alternative_coefficient_copied_to_adapter") is False
    )


def run_post_helper_evidence_pipeline(
    *,
    output: Path,
    report: dict[str, Any],
    sink: Mapping[str, Any],
    helper_error: Mapping[str, Any] | None,
    solve_calls: int,
    reconstruct: Callable[[], tuple[Any, Any]],
    paired_case_ids: Sequence[str],
    declaration_case_ids: Sequence[str],
    expected_case_ids: Sequence[str],
    torch: Any,
    include_gpu: bool,
    state_manifest: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Persist raw evidence first, then interpret and compare safe finite inputs."""

    capture_keys = {
        key: key in sink
        for key in (
            "captured_matrix_before",
            "captured_rhs_before",
            "captured_matrix_after",
            "captured_rhs_after",
            "captured_solution",
        )
    }
    captured_inventory = {
        "captured-matrix-before": sink.get("captured_matrix_before"),
        "captured-rhs-before": sink.get("captured_rhs_before"),
        "captured-matrix-after": sink.get("captured_matrix_after"),
        "captured-rhs-after": sink.get("captured_rhs_after"),
        "original-solution": sink.get("captured_solution"),
    }
    captured_bindings = persist_tensor_inventory(output, captured_inventory, torch)
    report.update(
        {
            "capture_keys_present": capture_keys,
            "all_capture_keys_present": all(capture_keys.values()),
            "captured_tensor_files": captured_bindings,
            "helper_error": dict(helper_error) if helper_error is not None else None,
            "solve_calls": solve_calls,
            "paired_case_ids": list(paired_case_ids),
            "declaration_case_ids": list(declaration_case_ids),
        }
    )
    report["captured_evidence_receipt"] = write_evidence_receipt(
        output,
        "captured-evidence.json",
        {
            "helper_error": report["helper_error"],
            "solve_calls": solve_calls,
            "capture_keys_present": capture_keys,
            "paired_case_ids": list(paired_case_ids),
            "declaration_case_ids": list(declaration_case_ids),
            "expected_case_ids": list(expected_case_ids),
            "captured_tensor_files": captured_bindings,
        },
    )
    if not all(capture_keys.values()):
        raise ValueError("first solve tensors are incomplete; predicate evidence retained")

    captured_matrix = sink["captured_matrix_before"]
    captured_rhs = sink["captured_rhs_before"]
    captured_matrix_after = sink["captured_matrix_after"]
    captured_rhs_after = sink["captured_rhs_after"]
    captured_solution = sink["captured_solution"]
    latent, target = reconstruct()
    fp32_matrix = latent.T @ latent
    ridge_diagonal = RIDGE * latent.shape[0]
    fp32_matrix.diagonal().add_(ridge_diagonal)
    fp32_rhs = latent.T @ target
    reconstructed_bindings = persist_tensor_inventory(
        output,
        {
            "latent": latent,
            "target": target,
            "reconstructed-matrix": fp32_matrix.double(),
            "reconstructed-rhs": fp32_rhs.double(),
        },
        torch,
    )
    report["reconstructed_tensor_files"] = reconstructed_bindings
    input_safety = solver_input_safety(
        captured_matrix=captured_matrix,
        captured_rhs=captured_rhs,
        captured_solution=captured_solution,
        captured_matrix_after=captured_matrix_after,
        captured_rhs_after=captured_rhs_after,
        latent=latent,
        target=target,
        torch=torch,
    )
    report["input_safety"] = input_safety
    report["precomparison_evidence_receipt"] = write_evidence_receipt(
        output,
        "precomparison-evidence.json",
        {
            "captured_tensor_files": captured_bindings,
            "reconstructed_tensor_files": reconstructed_bindings,
            "input_safety": input_safety,
        },
    )
    if input_safety["safe_for_persistence_and_comparison"] is not True:
        raise ValueError("captured solver inputs are nonfinite or geometrically unsafe")

    reproduction = reproduction_evidence(
        helper_error=helper_error,
        solve_calls=solve_calls,
        captured_matrix=captured_matrix,
        captured_rhs=captured_rhs,
        captured_matrix_after=captured_matrix_after,
        captured_rhs_after=captured_rhs_after,
        reconstructed_matrix=fp32_matrix.double(),
        reconstructed_rhs=fp32_rhs.double(),
        teacher_case_ids=paired_case_ids,
        declaration_case_ids=declaration_case_ids,
        expected_case_ids=expected_case_ids,
        torch=torch,
    )
    report["reproduction_evidence_receipt"] = write_evidence_receipt(
        output,
        "reproduction-evidence.json",
        {
            "reproduction": reproduction,
            "captured_tensor_files": captured_bindings,
            "reconstructed_tensor_files": reconstructed_bindings,
            "input_safety": input_safety,
        },
    )
    report.update(
        {
            "reproduction": reproduction,
            "original_reproduction_exact": reproduction["all_original_predicates_exact"],
            "reproduction_mismatch_retained": not reproduction[
                "all_original_predicates_exact"
            ],
            "layer": 0,
            "rows": int(latent.shape[0]),
            "latent": _tensor_record(latent, torch),
            "target": _tensor_record(target, torch),
            "captured_matrix": _tensor_record(captured_matrix, torch),
            "captured_rhs": _tensor_record(captured_rhs, torch),
            "captured_solution": _tensor_record(captured_solution, torch),
            "reusable_numerical_inputs_persisted": True,
        }
    )
    state_before = state_manifest() if state_manifest is not None else None
    solver_evidence = compare_solvers(
        captured_matrix=captured_matrix,
        captured_rhs=captured_rhs,
        captured_solution=captured_solution,
        latent=latent,
        target=target,
        ridge_diagonal=ridge_diagonal,
        torch=torch,
        include_gpu=include_gpu,
    )
    state_after = state_manifest() if state_manifest is not None else None
    if state_manifest is not None and state_before != state_after:
        raise ValueError("reference solvers changed the original fitted adapter")
    if state_manifest is not None:
        report["adapter_manifest_before_references"] = state_before
        report["adapter_manifest_after_references"] = state_after
    report["solver_evidence"] = solver_evidence
    report["scientific_comparison_complete"] = True
    return solver_evidence


def _validate_protocol(
    path: Path, expected_sha256: str, diagnose: Any
) -> tuple[dict[str, Any], Path, Path]:
    if sha(path) != expected_sha256:
        raise ValueError("solver probe protocol changed")
    protocol = json.loads(path.read_text())
    required_false = (
        "training_authorized",
        "dev_access_allowed",
        "quality_certified",
        "promotion_allowed",
    )
    if (
        protocol.get("schema") != SCHEMA
        or protocol.get("seed") != 2026100103
        or protocol.get("timeout_seconds") != 600
        or any(protocol.get(key) is not False for key in required_false)
        or protocol.get("source_manifest_sha256") != diagnose.SOURCE_MANIFEST_SHA256
        or protocol.get("cuda", {}).get("gpu_uuid") != GPU_UUID
        or protocol.get("cuda", {}).get("protected_pid") != PROTECTED_PID
        or set(protocol.get("code", {})) != {"solver_probe", "diagnose_initializer"}
        or diagnose.check(protocol["code"]["solver_probe"]).resolve()
        != Path(__file__).resolve()
        or diagnose.check(protocol["code"]["diagnose_initializer"]).resolve()
        != Path(diagnose.__file__).resolve()
    ):
        raise ValueError("solver probe contract changed")
    v1_protocol = diagnose.check(protocol["v1_protocol"])
    if protocol["v1_protocol"]["sha256"] != V1_PROTOCOL_SHA256:
        raise ValueError("v1 protocol binding changed")
    captures = diagnose.check(protocol["source_captures_index"])
    output = Path(protocol["output_root"])
    if output != OUTPUT_ROOT or output.exists() or output.is_symlink():
        raise ValueError("solver output must be the exact new path")
    return protocol, v1_protocol, captures


def _layer_zero(adapter: Any, pairs: Sequence[Mapping[str, Any]], torch: Any) -> tuple[Any, Any]:
    xs, ys = [], []
    per_document = MAXIMUM_TOKENS // INITIALIZATION_CASES
    source_layer = int(adapter.selected[0].item())
    for pair in pairs:
        source, target = pair["source"], pair["target"]
        indices = torch.linspace(
            0, source.shape[1] - 1, min(per_document, source.shape[1])
        ).long()
        xs.append(torch.cat((source[source_layer, indices], source[0, indices]), -1))
        ys.append(target[0, indices])
    raw_x, raw_y = torch.cat(xs).float(), torch.cat(ys).float()
    x = (raw_x - adapter.x_mean[0]) / adapter.x_scale[0]
    y = (raw_y - adapter.y_mean[0]) / adapter.y_scale[0]
    return x @ adapter.encoder[0], y


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "dev_accessed": False,
    }
    output: Path | None = None
    lock = None
    runtime = None
    torch = None
    primary: BaseException | None = None
    cleanup = None
    started = time.monotonic()

    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("solver probe exceeded 600 seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    try:
        if sha(args.protocol) != args.protocol_sha256:
            raise ValueError("solver probe protocol changed")
        bootstrap = json.loads(args.protocol.read_text())
        diagnose_path = check(bootstrap["code"]["diagnose_initializer"])
        sys.path.insert(0, str(diagnose_path.parent))
        diagnose = importlib.import_module("diagnose_initializer")
        protocol, v1_path, captures_path = _validate_protocol(
            args.protocol, args.protocol_sha256, diagnose
        )
        output = Path(protocol["output_root"])
        output.mkdir(parents=True)
        v1_raw = json.loads(v1_path.read_text())
        for record in [*v1_raw["code"].values(), v1_raw["manifest"], v1_raw["data"], v1_raw["plan"]]:
            diagnose.check(record)
        v1_code_root = diagnose.check(v1_raw["code"]["driver"]).parent
        sys.path.insert(0, str(v1_code_root))
        pilot = importlib.import_module("pilot_driver")
        v1_protocol, payload = pilot.validate(v1_path, V1_PROTOCOL_SHA256)
        if (
            protocol.get("data_sha256") != v1_protocol["data"]["sha256"]
            or protocol.get("initialization_ids_sha256")
            != payload["initialization_ids_sha256"]
        ):
            raise ValueError("solver probe data binding changed")
        source = diagnose.verify_source_evidence(
            protocol, v1_protocol, payload, captures_path, pilot
        )
        captures = source.pop("captures")
        failed = diagnose.verify_failed_attempt(protocol)
        guard = importlib.import_module("resource_guard")
        if protocol["cuda"] != v1_protocol["cuda"] or protocol["runtime_versions"] != v1_protocol["runtime_versions"]:
            raise ValueError("solver runtime contract differs from v1")
        if {key: importlib.metadata.version(key) for key in guard.VERSIONS} != guard.VERSIONS:
            raise ValueError("runtime package versions changed")
        setattr(guard, "ROOT", output)
        lock = Path(protocol["lock"]["path"]).open("r+")
        stat = os.fstat(lock.fileno())
        if protocol["lock"] != v1_protocol["lock"] or (stat.st_dev, stat.st_ino) != (
            protocol["lock"]["device"], protocol["lock"]["inode"]
        ):
            raise ValueError("persistent lock binding changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission = guard.resources(protocol, admission=True)
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": GPU_UUID,
                "USE_TF": "0",
                "USE_FLAX": "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        import torch as loaded_torch
        import transformers

        torch = loaded_torch
        rendering = importlib.import_module("mesh_rendering")
        roster = importlib.import_module("roster_runtime")
        fresh = importlib.import_module("fresh_adapter_init")
        adapter_module = importlib.import_module("mesh_adapter")
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / total, 0
        )
        torch.manual_seed(2026100103)
        manifest = json.loads(pilot.check(v1_protocol["manifest"]).read_text())
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, manifest, "granite", "cuda:0"
        )
        model_before = roster.parameter_manifest(torch, runtime.model)
        progress: list[dict[str, Any]] = []

        def monitor(row: Mapping[str, Any]) -> None:
            progress.append(
                {"progress": dict(row), "resources": guard.resources(protocol, admission=False)}
            )

        pairs, declarations = pilot._initialization_pairs(
            runtime, payload, captures, torch, monitor
        )
        sink: dict[str, Any] = {}

        class CapturingAdapter(adapter_module.PositionAwareAdapter):
            def __init__(self, *values: Any, **keywords: Any) -> None:
                super().__init__(*values, **keywords)
                sink["adapter"] = self

        original_solve = torch.linalg.solve
        solve_calls = 0

        def intercepted_solve(matrix: Any, rhs: Any, *values: Any, **keywords: Any) -> Any:
            nonlocal solve_calls
            solve_calls += 1
            if solve_calls == 1:
                sink["captured_matrix_before"] = matrix.detach().cpu().clone()
                sink["captured_rhs_before"] = rhs.detach().cpu().clone()
            result = original_solve(matrix, rhs, *values, **keywords)
            if solve_calls == 1:
                sink["captured_matrix_after"] = matrix.detach().cpu().clone()
                sink["captured_rhs_after"] = rhs.detach().cpu().clone()
                sink["captured_solution"] = result.detach().cpu().clone()
            return result

        helper_error = None
        torch.linalg.solve = intercepted_solve
        try:
            fresh.init_from_paired_captures(
                pairs,
                predeclared=declarations,
                training_case_ids=payload["training_ids"],
                adapter_class=CapturingAdapter,
                rendering=rendering,
                torch=torch,
                seed=2026100103,
            )
        except BaseException as error:
            helper_error = {"type": type(error).__name__, "message": str(error)}
            traceback.clear_frames(error.__traceback__)
        finally:
            torch.linalg.solve = original_solve
        paired_case_ids = [str(pair.get("case_id", "")) for pair in pairs]
        declaration_case_ids = [str(row.get("case_id", "")) for row in declarations]
        report.update(
            {
                "protocol_sha256": args.protocol_sha256,
                "v1_protocol_sha256": V1_PROTOCOL_SHA256,
                "source_reuse": source,
                "failed_attempt": failed,
                "admission": admission,
                "initialization_case_ids": payload["initialization_ids"],
                "teacher_progress": progress,
                "teacher_count": len(progress),
                "paired_case_ids": paired_case_ids,
                "declaration_case_ids": declaration_case_ids,
                "helper_error": helper_error,
                "solve_calls": solve_calls,
                "alternative_coefficient_copied_to_adapter": False,
            }
        )
        adapter = sink.get("adapter")
        roster_module = roster
        evidence_context = {"adapter": adapter, "pairs": pairs}

        def reconstruct_layer_zero() -> tuple[Any, Any]:
            return _layer_zero(
                evidence_context["adapter"], evidence_context["pairs"], torch
            )

        def adapter_manifest() -> Any:
            return roster_module.parameter_manifest(torch, evidence_context["adapter"])

        solver_evidence = run_post_helper_evidence_pipeline(
            output=output,
            report=report,
            sink=sink,
            helper_error=helper_error,
            solve_calls=solve_calls,
            reconstruct=reconstruct_layer_zero,
            paired_case_ids=paired_case_ids,
            declaration_case_ids=declaration_case_ids,
            expected_case_ids=payload["initialization_ids"],
            torch=torch,
            include_gpu=True,
            state_manifest=adapter_manifest,
        )
        model_after = roster.parameter_manifest(torch, runtime.model)
        if model_before != model_after or model_before.get("finite") is not True:
            raise ValueError("frozen Granite model changed")
        report.update(
            {
                "granite_frozen": True,
                "elapsed_seconds_before_cleanup": time.monotonic() - started,
            }
        )
        del solver_evidence, reconstruct_layer_zero, adapter_manifest
        evidence_context.clear()
        adapter = None
        pairs = None
        declarations = None
        signal.alarm(0)
    except BaseException as error:
        primary = error
        report["execution_error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        traceback.clear_frames(error.__traceback__)
    finally:
        signal.alarm(0)
        if torch is not None:
            try:
                roster = sys.modules.get("roster_runtime")
                if roster is not None:
                    cleanup = roster._final_cleanup(torch, runtime)
            except BaseException as error:
                report["cleanup_error"] = {"type": type(error).__name__, "message": str(error)}
                if primary is None:
                    primary = error
        report["elapsed_seconds"] = time.monotonic() - started
        finalize_report(report, cleanup, primary)
        if lock is not None:
            lock.close()
        if output is not None:
            write(output / "solver-probe-report.json", report)
    return 0 if report.get("probe_complete") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
