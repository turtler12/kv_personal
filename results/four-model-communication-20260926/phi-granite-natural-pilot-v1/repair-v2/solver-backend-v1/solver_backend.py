"""Backend comparison on the exact persisted Phi-to-Granite ridge system."""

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
import platform
import sys
import time
import traceback
from typing import Any, Callable, Mapping


PROTOCOL_SCHEMA = "phi-granite-solver-backend-protocol/v1"
REPORT_SCHEMA = "phi-granite-solver-backend-report/v1"
OUTPUT_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v2/"
    "solver-backend-v1/run-v1"
)
GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
V2_REPORT_SHA256 = "13c361658e36be8a8b9c71cf4b59f7f98f4c444e81079330bfbba459206863f5"
INPUT_BINDINGS = {
    "matrix": {
        "bytes": 525865,
        "sha256": "5f7435a307fe2f41153e170db3bb0604dcef72b0faaa75e37c1238812ff97b52",
    },
    "rhs": {
        "bytes": 4195881,
        "sha256": "a1b9f5989478b66ec28122312473c431efce7f18e58c36a0ba388ab42f4fff5e",
    },
    "original_solution": {
        "bytes": 4195881,
        "sha256": "b9ee13734587c9271c3c4592f7b77fc4857622e9774ed5f7e0023ec0be4993dc",
    },
}
THREAD_COUNTS = (8, 1)
EXPECTED_THRESHOLDS = {
    "valid_backward_error_max": 1e-10,
    "failed_backward_error_min": 1e-6,
    "solution_relative_difference_max": 1e-10,
}
EXPECTED_CUDA = {
    "allocator_limit_bytes": 47244640256,
    "device": "cuda:0",
    "disk_reserve_bytes": 32212254720,
    "gpu_uuid": GPU_UUID,
    "minimum_free_bytes": 53687091200,
    "minimum_host_available_bytes": 68719476736,
    "process_ceiling_bytes": 46170898432,
    "process_rss_ceiling_bytes": 68719476736,
    "protected_pid": 68068,
}
EXPECTED_RUNTIME_VERSIONS = {
    "MarkupSafe": "2.0.1",
    "jinja2": "3.1.6",
    "tokenizers": "0.22.2",
    "torch": "2.7.0",
    "transformers": "4.57.3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _binding(record: Mapping[str, Any], *, expected: Mapping[str, Any] | None = None) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha256(path) != record["sha256"]
    ):
        raise ValueError(f"bound file changed: {path}")
    if expected is not None and {
        "bytes": record["bytes"],
        "sha256": record["sha256"],
    } != dict(expected):
        raise ValueError(f"unexpected frozen input binding: {path}")
    return path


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
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    )
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def _tensor_record(value: Any, torch: Any) -> dict[str, Any]:
    finite = bool(torch.isfinite(value).all())
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": value.device.type,
        "contiguous": bool(value.is_contiguous()),
        "finite": finite,
        "maximum_absolute_value": (
            _finite(value.abs().max().item(), "tensor maximum") if finite else None
        ),
        "sha256": _tensor_sha256(value),
    }


def _save_tensor(path: Path, value: Any, torch: Any) -> dict[str, Any]:
    with path.open("xb") as stream:
        torch.save(value.detach().cpu().contiguous(), stream)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def numpy_backward_error(matrix: Any, solution: Any, rhs: Any, np: Any) -> float:
    residual = np.linalg.norm(matrix @ solution - rhs)
    denominator = np.linalg.norm(matrix) * np.linalg.norm(solution) + np.linalg.norm(rhs)
    if denominator == 0:
        return 0.0 if residual == 0 else math.inf
    return _finite(residual / denominator, "NumPy backward error")


def torch_backward_error(matrix: Any, solution: Any, rhs: Any, torch: Any) -> float:
    residual = torch.linalg.vector_norm(matrix @ solution - rhs)
    denominator = (
        torch.linalg.vector_norm(matrix) * torch.linalg.vector_norm(solution)
        + torch.linalg.vector_norm(rhs)
    )
    if float(denominator.item()) == 0:
        return 0.0 if float(residual.item()) == 0 else math.inf
    return _finite((residual / denominator).item(), "torch backward error")


def _solution_metrics(solution: Any, matrix_np: Any, rhs_np: Any, np: Any, torch: Any) -> dict[str, Any]:
    solution_np = solution.detach().cpu().contiguous().numpy()
    return {
        "tensor": _tensor_record(solution, torch),
        "numpy_independent_backward_error": numpy_backward_error(
            matrix_np, solution_np, rhs_np, np
        ),
    }


def _relative_solution_difference(left: Any, right: Any, np: Any) -> float:
    denominator = max(float(np.linalg.norm(left)), float(np.linalg.norm(right)), 1.0)
    return _finite(np.linalg.norm(left - right) / denominator, "relative solution difference")


def classify_backend_evidence(
    trials: Mapping[str, Mapping[str, Any]], thresholds: Mapping[str, Any]
) -> tuple[str, list[str]]:
    valid_max = float(thresholds["valid_backward_error_max"])
    failed_min = float(thresholds["failed_backward_error_min"])
    agreement_max = float(thresholds["solution_relative_difference_max"])
    def metric(row: str, field: str = "numpy_independent_backward_error") -> float | None:
        value = trials.get(row, {}).get(field)
        return float(value) if isinstance(value, (int, float)) else None

    numpy_c_error = metric("numpy_c")
    numpy_f_error = metric("numpy_f")
    gpu_error = metric("cuda_fp64")
    torch_8_error = metric("torch_cpu_8")
    torch_1_error = metric("torch_cpu_1")
    layout_delta = metric("numpy_c", "relative_difference_to_numpy_f")
    gpu_delta = metric("numpy_c", "relative_difference_to_cuda_fp64")
    checks = {
        "numpy_c_valid": numpy_c_error is not None and numpy_c_error <= valid_max,
        "numpy_f_valid": numpy_f_error is not None and numpy_f_error <= valid_max,
        "gpu_valid": gpu_error is not None and gpu_error <= valid_max,
        "torch_8_failed": torch_8_error is not None and torch_8_error >= failed_min,
        "torch_1_failed": torch_1_error is not None and torch_1_error >= failed_min,
        "torch_1_valid": torch_1_error is not None and torch_1_error <= valid_max,
        "numpy_layout_agrees": layout_delta is not None and layout_delta <= agreement_max,
        "numpy_gpu_agree": gpu_delta is not None and gpu_delta <= agreement_max,
    }
    if (
        checks["numpy_c_valid"]
        and checks["numpy_f_valid"]
        and checks["gpu_valid"]
        and checks["numpy_layout_agrees"]
        and checks["numpy_gpu_agree"]
        and checks["torch_8_failed"]
        and checks["torch_1_failed"]
    ):
        return "CPU_TORCH_BACKEND_FAILURE_SUPPORTED", []
    if checks["torch_8_failed"] and checks["torch_1_valid"]:
        return "CPU_TORCH_THREADING_SPECIFIC", []
    if checks["numpy_c_valid"] and checks["numpy_f_valid"] and not checks["numpy_layout_agrees"]:
        return "RHS_LAYOUT_SPECIFIC", []
    return "BACKEND_DIAGNOSIS_INCONCLUSIVE", [
        name for name, passed in checks.items() if not passed
    ]


def validate_exact_system(
    matrix: Any,
    rhs: Any,
    original: Any,
    torch: Any,
    *,
    expected_matrix_shape: tuple[int, int] = (256, 256),
    expected_rhs_shape: tuple[int, int] = (256, 2048),
) -> dict[str, Any]:
    tensors = (matrix, rhs, original)
    valid = (
        all(isinstance(value, torch.Tensor) for value in tensors)
        and all(value.device.type == "cpu" for value in tensors)
        and all(value.dtype == torch.float64 for value in tensors)
        and tuple(matrix.shape) == expected_matrix_shape
        and tuple(rhs.shape) == expected_rhs_shape
        and tuple(original.shape) == tuple(rhs.shape)
        and all(bool(torch.isfinite(value).all()) for value in tensors)
    )
    record = {
        "matrix": _tensor_record(matrix, torch),
        "rhs": _tensor_record(rhs, torch),
        "original_solution": _tensor_record(original, torch),
        "geometry_dtype_finite_exact": valid,
    }
    if not valid:
        return record
    symmetry_error = _finite((matrix - matrix.T).abs().max().item(), "symmetry error")
    eigenvalues = torch.linalg.eigvalsh(matrix)
    record.update(
        {
            "maximum_symmetry_error": symmetry_error,
            "minimum_eigenvalue": _finite(eigenvalues[0].item(), "minimum eigenvalue"),
            "maximum_eigenvalue": _finite(eigenvalues[-1].item(), "maximum eigenvalue"),
            "positive_definite": bool(eigenvalues[0].item() > 0),
        }
    )
    return record


def run_backend_pipeline(
    *,
    output: Path,
    matrix: Any,
    rhs: Any,
    original: Any,
    input_bindings: Mapping[str, Any],
    thresholds: Mapping[str, Any],
    torch: Any,
    np: Any,
    cuda_solver: Callable[[Any, Any], tuple[Any, float]] | None = None,
    cuda_residual: Callable[[Any, Any, Any], float] | None = None,
    expected_matrix_shape: tuple[int, int] = (256, 256),
    expected_rhs_shape: tuple[int, int] = (256, 2048),
) -> dict[str, Any]:
    """Persist input evidence, run all backends, and retain every returned solution."""

    output.mkdir(parents=False, exist_ok=False)
    system = validate_exact_system(
        matrix,
        rhs,
        original,
        torch,
        expected_matrix_shape=expected_matrix_shape,
        expected_rhs_shape=expected_rhs_shape,
    )
    evidence = {
        "schema": "phi-granite-solver-backend-input-evidence/v1",
        "source_bindings": dict(input_bindings),
        "system": system,
        "v2_reconstruction_limitation": (
            "V2 reconstructed unaligned L/Y with 7152 rows and ridge 71.52; the "
            "captured original system used 7715 rows and ridge 77.15. This probe "
            "therefore makes no fit-MSE or ridge-objective claim."
        ),
    }
    evidence_binding = _write_new(output / "input-evidence.json", evidence)
    if system["geometry_dtype_finite_exact"] is not True or system.get("positive_definite") is not True:
        raise ValueError("persisted original system is unsafe")

    matrix_np = np.array(matrix.numpy(), dtype=np.float64, order="C", copy=True)
    rhs_c = np.array(rhs.numpy(), dtype=np.float64, order="C", copy=True)
    rhs_f = np.array(rhs.numpy(), dtype=np.float64, order="F", copy=True)
    original_metrics = _solution_metrics(original, matrix_np, rhs_c, np, torch)
    trials: dict[str, dict[str, Any]] = {"original_cpu_lu": original_metrics}
    solution_arrays: dict[str, Any] = {
        "original_cpu_lu": original.detach().cpu().numpy().copy()
    }
    old_threads = torch.get_num_threads()
    try:
        for threads in THREAD_COUNTS:
            name = f"torch_cpu_{threads}"
            started = time.monotonic()
            try:
                torch.set_num_threads(threads)
                solution = torch.linalg.solve(matrix.clone(), rhs.clone())
                trials[name] = {
                    **_solution_metrics(solution, matrix_np, rhs_c, np, torch),
                    "requested_threads": threads,
                    "observed_threads": torch.get_num_threads(),
                    "elapsed_seconds": time.monotonic() - started,
                    "binding": _save_tensor(output / f"{name}-solution.pt", solution, torch),
                }
                solution_arrays[name] = solution.detach().cpu().numpy().copy()
                del solution
            except BaseException as error:
                trials[name] = {
                    "error": {"type": type(error).__name__, "message": str(error)},
                    "requested_threads": threads,
                    "elapsed_seconds": time.monotonic() - started,
                }
                traceback.clear_frames(error.__traceback__)
    finally:
        torch.set_num_threads(old_threads)

    for name, values in (("numpy_c", rhs_c), ("numpy_f", rhs_f)):
        started = time.monotonic()
        try:
            solution_np = np.linalg.solve(matrix_np, values)
            solution = torch.from_numpy(np.ascontiguousarray(solution_np))
            trials[name] = {
                **_solution_metrics(solution, matrix_np, rhs_c, np, torch),
                "rhs_c_contiguous": bool(values.flags.c_contiguous),
                "rhs_f_contiguous": bool(values.flags.f_contiguous),
                "elapsed_seconds": time.monotonic() - started,
                "binding": _save_tensor(output / f"{name}-solution.pt", solution, torch),
            }
            solution_arrays[name] = np.array(solution_np, copy=True)
        except BaseException as error:
            trials[name] = {
                "error": {"type": type(error).__name__, "message": str(error)},
                "elapsed_seconds": time.monotonic() - started,
            }
            traceback.clear_frames(error.__traceback__)

    if cuda_solver is not None:
        started = time.monotonic()
        try:
            gpu_solution, gpu_error = cuda_solver(matrix, rhs)
            trials["cuda_fp64"] = {
                **_solution_metrics(gpu_solution, matrix_np, rhs_c, np, torch),
                "gpu_independent_backward_error": _finite(
                    gpu_error, "GPU independent backward error"
                ),
                "elapsed_seconds": time.monotonic() - started,
                "binding": _save_tensor(
                    output / "cuda_fp64-solution.pt", gpu_solution, torch
                ),
            }
            solution_arrays["cuda_fp64"] = gpu_solution.detach().cpu().numpy().copy()
        except BaseException as error:
            trials["cuda_fp64"] = {
                "error": {"type": type(error).__name__, "message": str(error)},
                "elapsed_seconds": time.monotonic() - started,
            }
            traceback.clear_frames(error.__traceback__)
    if "numpy_c" in solution_arrays and "numpy_f" in solution_arrays:
        trials["numpy_c"]["relative_difference_to_numpy_f"] = _relative_solution_difference(
            solution_arrays["numpy_c"], solution_arrays["numpy_f"], np
        )
    if "numpy_c" in solution_arrays and "cuda_fp64" in solution_arrays:
        trials["numpy_c"]["relative_difference_to_cuda_fp64"] = _relative_solution_difference(
            solution_arrays["numpy_c"], solution_arrays["cuda_fp64"], np
        )
    if cuda_residual is not None:
        for name, solution_array in solution_arrays.items():
            trials[name]["gpu_independent_backward_error"] = _finite(
                cuda_residual(matrix, torch.from_numpy(solution_array), rhs),
                f"{name} GPU backward error",
            )
    classification, failed_checks = classify_backend_evidence(trials, thresholds)
    return {
        "input_evidence": evidence_binding,
        "trials": trials,
        "classification": classification,
        "failed_checks": failed_checks,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "dev_accessed": False,
    }


def _validate_protocol(
    path: Path, expected_sha256: str
) -> tuple[dict[str, Any], dict[str, Path], Path]:
    if sha256(path) != expected_sha256:
        raise ValueError("solver backend protocol changed")
    protocol = json.loads(path.read_text())
    required_false = ("training_authorized", "dev_access_allowed", "quality_certified", "promotion_allowed")
    if (
        protocol.get("schema") != PROTOCOL_SCHEMA
        or any(protocol.get(key) is not False for key in required_false)
        or protocol.get("cuda") != EXPECTED_CUDA
        or protocol.get("runtime", {}).get("cpu_threads") != [8, 1]
        or protocol.get("runtime", {}).get("timeout_seconds") != 120
        or protocol.get("runtime_versions") != EXPECTED_RUNTIME_VERSIONS
        or protocol.get("thresholds") != EXPECTED_THRESHOLDS
        or set(protocol.get("inputs", {})) != set(INPUT_BINDINGS)
        or set(protocol.get("code", {})) != {"solver_backend", "resource_guard"}
    ):
        raise ValueError("solver backend contract changed")
    if _binding(protocol["code"]["solver_backend"]).resolve() != Path(__file__).resolve():
        raise ValueError("solver backend code binding changed")
    guard_path = _binding(protocol["code"]["resource_guard"])
    if protocol["source_report"].get("sha256") != V2_REPORT_SHA256:
        raise ValueError("V2 source report binding changed")
    _binding(protocol["source_report"])
    paths = {
        name: _binding(protocol["inputs"][name], expected=INPUT_BINDINGS[name])
        for name in INPUT_BINDINGS
    }
    output = Path(protocol["output_root"])
    if output != OUTPUT_ROOT or output.exists() or output.is_symlink():
        raise ValueError("solver backend output path changed")
    if set(protocol.get("lock", {})) != {"path", "device", "inode"}:
        raise ValueError("persistent lock binding changed")
    return protocol, paths, guard_path


def _cuda_solver(torch: Any) -> Callable[[Any, Any], tuple[Any, float]]:
    def solve(matrix: Any, rhs: Any) -> tuple[Any, float]:
        device = torch.device("cuda:0")
        gpu_matrix = matrix.to(device)
        gpu_rhs = rhs.to(device)
        gpu_solution = torch.linalg.solve(gpu_matrix, gpu_rhs)
        error = torch_backward_error(gpu_matrix, gpu_solution, gpu_rhs, torch)
        result = gpu_solution.cpu()
        del gpu_matrix, gpu_rhs, gpu_solution
        torch.cuda.synchronize()
        return result, error

    return solve


def _cuda_residual(torch: Any) -> Callable[[Any, Any, Any], float]:
    def residual(matrix: Any, solution: Any, rhs: Any) -> float:
        device = torch.device("cuda:0")
        gpu_matrix = matrix.to(device)
        gpu_solution = solution.to(device)
        gpu_rhs = rhs.to(device)
        result = torch_backward_error(gpu_matrix, gpu_solution, gpu_rhs, torch)
        del gpu_matrix, gpu_solution, gpu_rhs
        torch.cuda.synchronize()
        return result

    return residual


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
    torch = None
    cleanup: dict[str, Any] | None = None
    try:
        protocol, paths, guard_path = _validate_protocol(args.protocol, args.protocol_sha256)
        output = Path(protocol["output_root"])
        sys.path.insert(0, str(guard_path.parent))
        guard = importlib.import_module("resource_guard")
        guard_file = getattr(guard, "__file__", None)
        if guard_file is None or Path(guard_file).resolve() != guard_path.resolve():
            raise ValueError("resource guard import changed")
        if getattr(guard, "VERSIONS", None) != EXPECTED_RUNTIME_VERSIONS:
            raise ValueError("resource guard runtime versions changed")
        if {
            name: importlib.metadata.version(name) for name in EXPECTED_RUNTIME_VERSIONS
        } != EXPECTED_RUNTIME_VERSIONS:
            raise ValueError("installed runtime versions changed")
        setattr(guard, "ROOT", output.parent)
        lock = Path(protocol["lock"]["path"]).open("r+")
        stat = os.fstat(lock.fileno())
        if (stat.st_dev, stat.st_ino) != (
            protocol["lock"]["device"],
            protocol["lock"]["inode"],
        ):
            raise ValueError("persistent lock identity changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission = guard.resources(protocol, admission=True)
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": GPU_UUID,
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "USE_TF": "0",
                "USE_FLAX": "0",
            }
        )
        import numpy as np
        import torch as loaded_torch

        torch = loaded_torch
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / total, 0
        )

        matrix = torch.load(paths["matrix"], map_location="cpu", weights_only=True)
        rhs = torch.load(paths["rhs"], map_location="cpu", weights_only=True)
        original = torch.load(
            paths["original_solution"], map_location="cpu", weights_only=True
        )
        result = run_backend_pipeline(
            output=output,
            matrix=matrix,
            rhs=rhs,
            original=original,
            input_bindings=protocol["inputs"],
            thresholds=protocol["thresholds"],
            torch=torch,
            np=np,
            cuda_solver=_cuda_solver(torch),
            cuda_residual=_cuda_residual(torch),
        )
        report.update(result)
        report.update(
            {
                "protocol_sha256": args.protocol_sha256,
                "runtime": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "numpy": np.__version__,
                },
                "admission": admission,
                "source_files_unchanged": all(
                    sha256(paths[name]) == protocol["inputs"][name]["sha256"]
                    for name in paths
                ),
                "probe_complete": True,
            }
        )
    except BaseException as error:
        report["execution_error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        report["probe_complete"] = False
        traceback.clear_frames(error.__traceback__)
    finally:
        if torch is not None:
            try:
                torch.cuda.synchronize()
                clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
                if clear_workspaces is not None:
                    clear_workspaces()
                torch.cuda.empty_cache()
                cleanup = {
                    "allocated_bytes": int(torch.cuda.memory_allocated()),
                    "reserved_bytes": int(torch.cuda.memory_reserved()),
                }
                cleanup["strict_zero"] = (
                    cleanup["allocated_bytes"] == 0 and cleanup["reserved_bytes"] == 0
                )
            except BaseException as error:
                cleanup = {
                    "strict_zero": False,
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
        report["cleanup"] = cleanup
        report["strict_zero_cleanup"] = cleanup is not None and cleanup.get("strict_zero") is True
        report["probe_complete"] = (
            report.get("probe_complete") is True
            and report["strict_zero_cleanup"] is True
        )
        if lock is not None:
            lock.close()
    if output is not None and output.is_dir():
        _write_new(output / "solver-backend-report.json", report)
    return 0 if report.get("probe_complete") is True else 1


if __name__ == "__main__":
    sys.exit(main())
