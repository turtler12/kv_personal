"""One-case observability diagnostic for the native Qwen keynorm mismatch.

The parent experiment and its fixed tolerances remain unchanged.  This script
only records CPU formula, CUDA formula, and installed-module replay errors for
the exact third historical TRAIN case.  It never loads a target sample, fits a
probe, or produces a scientific classification.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any, Mapping


PARENT_PROTOCOL_SHA256 = "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d"
PARENT_DRIVER_SHA256 = "0524bb387c2eb714dcce31cbb2c088e08284b44bac3d9d5fd494c49fc1a4f08e"
CAPTURE_SHA256 = "62d9ee71ea51414d0b44ad9c8a6b3ba0bd8f26efb42ab021a4f40e520f0d60dc"
FEATURE_SHA256 = "b9dfdfe388e4cffbe638488aaa8845c9d1cb109be16c566d34b8a3bb44b60415"
INSTALLED_NORMALIZATION_SHA256 = "8d21181f1b22d84e20c853c53cd9feb252293eab51be16197a1ed81ecbf5c6a3"
NORMALIZATION_CLASS_SHA256 = "a6be7f34ad2c3c57d911aec05e654a3791345ac50bfbedbaf7bd9b39f2ad485b"
CASE_ID = "wikitext-train-635bd8c8432dfb031abedebf"
NRMSE_LIMIT = 0.002
MAXIMUM_LIMIT = 0.01
RMS_FLOOR = 1e-8
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
_ACTIVE_LOCK: Any | None = None


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def tensor_sha(value: Any) -> str:
    tensor = value.detach().cpu().contiguous()
    header = f"{tensor.dtype}|{list(tensor.shape)}".encode()
    return hashlib.sha256(header + b"\0" + tensor.numpy().tobytes()).hexdigest()


def write(path: Path, value: Mapping[str, Any]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _load_parent(code_root: Path) -> Any:
    driver_path = code_root / "multi_source_probe.py"
    capture_path = code_root / "source_rms_capture.py"
    feature_path = code_root / "pre_keynorm_features.py"
    if (
        sha256(driver_path) != PARENT_DRIVER_SHA256
        or sha256(capture_path) != CAPTURE_SHA256
        or sha256(feature_path) != FEATURE_SHA256
    ):
        raise ValueError("parent scientific code changed")
    sys.path.insert(0, str(code_root))
    spec = importlib.util.spec_from_file_location("frozen_pre_keynorm_parent", driver_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("parent driver import failed")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_parent(
    parent: Any,
    protocol_path: Path,
    protocol_sha256: str,
    failure_path: Path,
    failure_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if protocol_sha256 != PARENT_PROTOCOL_SHA256 or sha256(protocol_path) != protocol_sha256:
        raise ValueError("parent protocol changed")
    protocol = json.loads(protocol_path.read_text())
    parent.validate_protocol(protocol, protocol_path, protocol_sha256)
    if sha256(failure_path) != failure_sha256:
        raise ValueError("parent failure changed")
    failure = json.loads(failure_path.read_text())
    if (
        failure.get("error_type") not in {"PreKeyNormFeatureError", "RuntimeError"}
        or "native keynorm" not in str(failure.get("error", "")).lower()
        or failure.get("protocol_sha256") != protocol_sha256
    ):
        raise ValueError("parent failure contract changed")
    return protocol, failure


def layer_metrics(observed: Any, reference: Any, torch: Any) -> dict[str, Any]:
    if observed.shape != reference.shape or observed.ndim < 2 or observed.shape[0] != 36:
        raise ValueError("diagnostic comparison geometry changed")
    rows = []
    for layer in range(36):
        actual = observed[layer].float().cpu()
        expected = reference[layer].float().cpu()
        if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
            raise ValueError("diagnostic comparison is nonfinite")
        difference = actual - expected
        reference_rms = max(float(expected.square().mean().sqrt()), RMS_FLOOR)
        nrmse = float(difference.square().mean().sqrt()) / reference_rms
        maximum = float(difference.abs().max()) / reference_rms
        rows.append(
            {
                "layer": layer,
                "reference_rms": reference_rms,
                "observed_rms": float(actual.square().mean().sqrt()),
                "difference_rms": float(difference.square().mean().sqrt()),
                "maximum_absolute_error": float(difference.abs().max()),
                "normalized_rms_error": nrmse,
                "maximum_absolute_error_over_reference_rms": maximum,
                "observed_sha256": tensor_sha(observed[layer]),
                "reference_sha256": tensor_sha(reference[layer]),
                "bit_identical": bool(torch.equal(observed[layer].cpu(), reference[layer].cpu())),
                "nrmse_passed": nrmse <= NRMSE_LIMIT,
                "maximum_passed": maximum <= MAXIMUM_LIMIT,
                "passed": nrmse <= NRMSE_LIMIT and maximum <= MAXIMUM_LIMIT,
            }
        )
    return {
        "layers": rows,
        "maximum_normalized_rms_error": max(row["normalized_rms_error"] for row in rows),
        "maximum_absolute_error_over_reference_rms": max(
            row["maximum_absolute_error_over_reference_rms"] for row in rows
        ),
        "failing_layers": [row["layer"] for row in rows if row["passed"] is not True],
        "nrmse_limit": NRMSE_LIMIT,
        "maximum_absolute_over_reference_rms_limit": MAXIMUM_LIMIT,
        "reference_rms_floor": RMS_FLOOR,
        "passed": all(row["passed"] is True for row in rows),
    }


def formula_evidence(captured: Any, modules: list[Any], torch: Any) -> dict[str, Any]:
    pre_cpu = captured.pre_key
    post_cpu = captured.post_key
    gamma_cpu = captured.gamma
    epsilon = float(captured.epsilon)
    if (
        tuple(pre_cpu.shape[0:1]) != (36,)
        or post_cpu.shape != pre_cpu.shape
        or tuple(gamma_cpu.shape) != (36, 128)
        or pre_cpu.dtype != torch.float16
        or post_cpu.dtype != torch.float16
        or gamma_cpu.dtype != torch.float16
        or len(modules) != 36
    ):
        raise ValueError("native keynorm diagnostic boundary changed")

    cpu32 = pre_cpu.float()
    cpu_variance = cpu32.pow(2).mean(-1, keepdim=True)
    cpu_formula = (cpu32 * torch.rsqrt(cpu_variance + epsilon)).to(torch.float16)
    cpu_formula = cpu_formula * gamma_cpu[:, None, None, :]

    pre_gpu = pre_cpu.cuda()
    gamma_gpu = gamma_cpu.cuda()
    gpu32 = pre_gpu.float()
    gpu_variance = gpu32.pow(2).mean(-1, keepdim=True)
    normalized_gpu = gpu32 * torch.rsqrt(gpu_variance + epsilon)
    gpu_formula = normalized_gpu.to(torch.float16)
    gpu_formula = (gpu_formula * gamma_gpu[:, None, None, :]).cpu()
    gamma_before_cast = (
        normalized_gpu * gamma_gpu.float()[:, None, None, :]
    ).to(torch.float16).cpu()
    with torch.no_grad():
        module_replay = torch.stack(
            [
                module(pre_gpu[layer].unsqueeze(0))[0].detach().cpu()
                for layer, module in enumerate(modules)
            ]
        )
        direct_forward = torch.stack(
            [
                type(module).forward(module, pre_gpu[layer].unsqueeze(0))[0].detach().cpu()
                for layer, module in enumerate(modules)
            ]
        )
    raw_roundtrip = pre_gpu.cpu()
    gamma_roundtrip = gamma_gpu.cpu()
    result = {
        "schema": "qwen-pre-keynorm-native-formula-observability/v1",
        "dtypes": {
            "pre_key": str(pre_cpu.dtype),
            "post_key": str(post_cpu.dtype),
            "gamma": str(gamma_cpu.dtype),
            "cpu_formula": str(cpu_formula.dtype),
            "gpu_formula": str(gpu_formula.dtype),
            "module_replay": str(module_replay.dtype),
        },
        "shapes": {
            "pre_key": list(pre_cpu.shape),
            "post_key": list(post_cpu.shape),
            "gamma": list(gamma_cpu.shape),
            "native_hook_input_per_layer": [1, int(pre_cpu.shape[1]), 8, 128],
            "module_replay_input_per_layer": [1, int(pre_cpu.shape[1]), 8, 128],
        },
        "layout": {
            "captured_pre_key_stride": list(pre_cpu.stride()),
            "replay_layer_input_stride": list(pre_gpu[0].unsqueeze(0).stride()),
            "replay_layer_input_contiguous": bool(pre_gpu[0].unsqueeze(0).is_contiguous()),
            "batch_dimension_restored": True,
        },
        "epsilon": epsilon,
        "cpu_formula_vs_hook": layer_metrics(cpu_formula, post_cpu, torch),
        "gpu_formula_vs_hook": layer_metrics(gpu_formula, post_cpu, torch),
        "installed_module_vs_hook": layer_metrics(module_replay, post_cpu, torch),
        "direct_python_forward_vs_hook": layer_metrics(direct_forward, post_cpu, torch),
        "actual_dispatch_vs_direct_python_forward": layer_metrics(
            module_replay, direct_forward, torch
        ),
        "alternate_gamma_before_cast_vs_hook": layer_metrics(
            gamma_before_cast, post_cpu, torch
        ),
        "cpu_formula_vs_gpu_formula": layer_metrics(cpu_formula, gpu_formula, torch),
        "gpu_formula_vs_installed_module": layer_metrics(gpu_formula, module_replay, torch),
        "raw_cpu_gpu_roundtrip": layer_metrics(raw_roundtrip, pre_cpu, torch),
        "gamma_cpu_gpu_roundtrip": layer_metrics(gamma_roundtrip, gamma_cpu, torch),
        "variance_cpu_vs_gpu": layer_metrics(cpu_variance, gpu_variance.cpu(), torch),
        "thresholds_changed": False,
        "interpretation_is_descriptive_only": True,
        **FLAGS,
    }
    del pre_gpu, gamma_gpu, gpu32, gpu_variance, normalized_gpu
    del gpu_formula, gamma_before_cast, module_replay, direct_forward
    return result


def execute(
    code_root: Path,
    protocol_path: Path,
    protocol_sha256: str,
    failure_path: Path,
    failure_sha256: str,
    installed_normalization_path: Path,
    installed_normalization_sha256: str,
    output: Path,
) -> dict[str, Any]:
    global _ACTIVE_LOCK
    parent = _load_parent(code_root)
    protocol, failure = validate_parent(
        parent, protocol_path, protocol_sha256, failure_path, failure_sha256
    )
    if (
        installed_normalization_sha256 != INSTALLED_NORMALIZATION_SHA256
        or sha256(installed_normalization_path) != installed_normalization_sha256
    ):
        raise ValueError("installed normalization evidence changed")
    installed_normalization = json.loads(installed_normalization_path.read_text())
    if installed_normalization.get("class_sha256") != NORMALIZATION_CLASS_SHA256:
        raise ValueError("installed normalization class changed")
    lock = parent._acquire(protocol)
    _ACTIVE_LOCK = lock
    admission = parent._admit(protocol)
    import torch
    import transformers

    torch.set_num_threads(8)
    torch.manual_seed(2026100214)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["cuda"]["allocator_limit_bytes"] / total_memory
    )
    output.mkdir(parents=True, exist_ok=False)
    write(output / "RUN.json", {
        "schema": "qwen-pre-keynorm-parity-diagnostic/v1",
        "protocol_sha256": protocol_sha256, "pid": os.getpid(), **FLAGS,
    })
    write(output / "admission.json", {
        "schema": "qwen-pre-keynorm-parity-diagnostic-admission/v1",
        **admission,
        **FLAGS,
    })
    transfer = importlib.import_module("transfer_runtime")
    roster = importlib.import_module("roster_runtime")
    architectures = importlib.import_module("mesh_architectures")
    rendering = importlib.import_module("mesh_rendering")
    hooks_api = importlib.import_module("source_rms_capture")
    payload = json.loads(parent.check(protocol["inputs"]["cases"]).read_text())
    cases = payload["edges"]["qwen3_to_phi3"]["cases"]
    if len(cases) != 128 or cases[2]["case_id"] != CASE_ID:
        raise ValueError("exact third-case contract changed")
    case = cases[2]
    source_physical = json.loads(
        parent.check(protocol["inputs"]["source_physical_completion"]).read_text()
    )
    source_records = {row["path"]: row for row in source_physical["source_records"]}
    source_declaration = case["capture"]["file"]
    source_input = parent._identity(
        source_declaration, source_records[source_declaration["path"]]
    )
    runtime = None
    try:
        roster_manifest = json.loads(parent.check(protocol["inputs"]["roster_manifest"]).read_text())
        runtime = transfer.SourceRuntime(
            torch, transformers, rendering, roster_manifest, "qwen3", protocol["cuda"]["device"]
        )
        model_before = roster.parameter_manifest(torch, runtime.model)
        resources = [parent._resource(protocol, torch, "source-model-loaded")]
        capture = torch.load(Path(source_input["path"]), map_location="cpu", weights_only=True)
        saved = capture["source"].detach().cpu()
        rendered = parent._checked_render(runtime, case)
        hooks = hooks_api.KeyNormHooks(torch)
        hooks.install(runtime.model)
        try:
            cache = transfer.prefix_cache(runtime, rendered, "pre-keynorm-parity-diagnostic")
            fresh = architectures.cache_to_content(cache, runtime.model).detach().cpu()
            captured = hooks.finish()
        finally:
            hooks.close()
        key_width = fresh.shape[-1] // 2
        fresh_key = fresh[..., :key_width].reshape(36, fresh.shape[1], 8, 128)
        saved_key = saved[..., :key_width].reshape(36, saved.shape[1], 8, 128)
        fresh_value = fresh[..., key_width:]
        saved_value = saved[..., key_width:]
        modules = [layer.self_attn.k_norm for layer in runtime.model.model.layers]
        module_class = type(modules[0])
        module_source = inspect.getsource(module_class)
        if hashlib.sha256(module_source.encode()).hexdigest() != NORMALIZATION_CLASS_SHA256:
            raise ValueError("live normalization class differs from installed evidence")
        evidence = formula_evidence(captured, modules, torch)
        evidence["fresh_historical_key"] = layer_metrics(fresh_key, saved_key, torch)
        evidence["fresh_historical_value"] = layer_metrics(fresh_value, saved_value, torch)
        if len(runtime.trace) != 1:
            raise ValueError("source forward trace count changed")
        source_input_ids_sha256 = runtime.trace[0].get("input_ids_sha256")
        if source_input_ids_sha256 != canonical([case["source_render"]["prefix_ids"]]):
            raise ValueError("third-case source input IDs changed")
        evidence["module"] = {
            "module": module_class.__module__,
            "qualname": module_class.__qualname__,
            "source_sha256": hashlib.sha256(module_source.encode()).hexdigest(),
            "source": module_source,
            "forward_module": module_class.forward.__module__,
            "forward_qualname": module_class.forward.__qualname__,
            "forward_source_sha256": hashlib.sha256(
                inspect.getsource(module_class.forward).encode()
            ).hexdigest(),
            "forward_has_wrapped": hasattr(module_class.forward, "__wrapped__"),
            "direct_forward_invoked": True,
            "direct_forward_bypasses_module_call_hooks": True,
            "hub_kernel_bypass_proven": False,
            "hub_kernel_bypass_capability_missing": True,
            "kernels_package_available": importlib.util.find_spec("kernels") is not None,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_runtime_version": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(0),
        }
        resources.append(parent._resource(protocol, torch, "third-case-complete"))
        model_after = roster.parameter_manifest(torch, runtime.model)
        if model_before != model_after:
            raise RuntimeError("source model changed during diagnostic")
        write(output / "model-before.json", model_before)
        write(output / "model-after.json", model_after)
        del modules, captured, cache, fresh, saved, capture
        del fresh_key, saved_key, fresh_value, saved_value
        gc.collect()
    except BaseException as error:
        primary = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        secondary = parent._cleanup_after_source_failure(
            torch, roster, runtime, output, error, primary
        )
        runtime = None
        if secondary is not None:
            raise error from secondary
        raise
    cleanup = parent._cleanup_model(torch, roster, runtime)
    runtime = None
    write(output / "source-cleanup.json", cleanup)
    result = {
        "schema": "qwen-pre-keynorm-parity-diagnostic/v1",
        "case_index": 2,
        "case_id": CASE_ID,
        "article_sha256": case["article_sha256"],
        "source_input": source_input,
        "source_input_ids_sha256": source_input_ids_sha256,
        "parent_protocol": _binding(protocol_path),
        "parent_failure": _binding(failure_path),
        "installed_normalization": _binding(installed_normalization_path),
        "parent_failure_record": failure,
        "evidence": evidence,
        "admission": _binding(output / "admission.json"),
        "resources": resources,
        "model_before": _binding(output / "model-before.json"),
        "model_after": _binding(output / "model-after.json"),
        "source_cleanup": _binding(output / "source-cleanup.json"),
        "source_model_loaded": True,
        "target_model_loaded": False,
        "target_sample_loaded": False,
        "fit_performed": False,
        "classification_performed": False,
        "thresholds_changed": False,
        **FLAGS,
    }
    write(output / "diagnostic-report.json", result)
    write(output / "WORK-COMPLETE.json", {
        "schema": "qwen-pre-keynorm-parity-diagnostic/v1",
        "result": _binding(output / "diagnostic-report.json"),
        "source_cleanup": _binding(output / "source-cleanup.json"),
        "exit_status": 0,
        **FLAGS,
    })
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    _ACTIVE_LOCK = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--parent-protocol", type=Path, required=True)
    parser.add_argument("--parent-protocol-sha256", required=True)
    parser.add_argument("--parent-failure", type=Path, required=True)
    parser.add_argument("--parent-failure-sha256", required=True)
    parser.add_argument("--installed-normalization", type=Path, required=True)
    parser.add_argument("--installed-normalization-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        execute(
            args.code_root, args.parent_protocol, args.parent_protocol_sha256,
            args.parent_failure, args.parent_failure_sha256,
            args.installed_normalization, args.installed_normalization_sha256, args.output,
        )
    except BaseException as error:
        args.output.mkdir(parents=True, exist_ok=True)
        if not (args.output / "FAILED.json").exists():
            write(args.output / "FAILED.json", {
                "error_type": type(error).__name__, "error": str(error),
                "traceback": traceback.format_exc(), **FLAGS,
            })
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        raise
    finally:
        global _ACTIVE_LOCK
        if _ACTIVE_LOCK is not None:
            fcntl.flock(_ACTIVE_LOCK.fileno(), fcntl.LOCK_UN)
            _ACTIVE_LOCK.close()
            _ACTIVE_LOCK = None


if __name__ == "__main__":
    main()
