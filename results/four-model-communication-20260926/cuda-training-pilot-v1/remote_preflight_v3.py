#!/usr/bin/env python3
"""Read-only remote prerequisite audit for the reviewed CUDA pilot candidate."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import ModuleType
from typing import Any, Mapping


PROTOCOL_SHA256 = "c113f64831323290d7ea2994130461adbe3d06d0bd7a3315f3c40527b9fa3da0"
DRIVER_SHA256 = "19c04f740343e1eaa30659db16bacefc249cdd3219bf17ee923adf854dffcc2d"
EXPECTED_TORCH_PREFIX = "2.7."
EXPECTED_CUDA_RUNTIME = "12.8"
EXPECTED_TRANSFORMERS = "4.57.3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(name: str, path: Path) -> ModuleType:
    if name in sys.modules:
        raise RuntimeError(f"module collision before preflight import: {name}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _lifecycle_paths(output: Path) -> dict[str, str]:
    root = output.parent
    return {
        "output_directory": str(output),
        "dispatch": str(root / "cuda-v2-dispatch.json"),
        "monitor_log": str(root / "cuda-v2-monitor.log"),
        "driver_log": str(root / "cuda-v2.log"),
        "launch": str(root / "cuda-v2-launch.json"),
        "exit": str(root / "cuda-v2-exit.json"),
    }


def _assert_absent(paths: Mapping[str, str]) -> None:
    present = [name for name, value in paths.items() if Path(value).exists()]
    if present:
        raise RuntimeError(f"future CUDA lifecycle paths already exist: {present}")


def _model_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    models = manifest.get("models")
    if not isinstance(models, Mapping):
        raise RuntimeError("runtime manifest model block is missing")
    result: dict[str, Any] = {}
    for alias in ("qwen3", "phi3"):
        row = models.get(alias)
        if not isinstance(row, Mapping):
            raise RuntimeError(f"runtime manifest model is missing: {alias}")
        path = Path(str(row.get("path", "")))
        config = path / "config.json"
        if not config.is_file():
            raise RuntimeError(f"validated model config disappeared: {alias}")
        result[alias] = {
            "identity": row.get("identity"),
            "path": str(path),
            "config": _record(config),
        }
    return result


def _package_hashes(device: ModuleType) -> dict[str, str]:
    spec = importlib.util.find_spec("transformers")
    roots = None if spec is None else spec.submodule_search_locations
    if not roots:
        raise RuntimeError("transformers package is unavailable")
    root = Path(next(iter(roots)))
    observed = {
        "cache_utils": _sha256(root / "cache_utils.py"),
        "modeling_phi3": _sha256(root / "models" / "phi3" / "modeling_phi3.py"),
        "modeling_qwen3": _sha256(root / "models" / "qwen3" / "modeling_qwen3.py"),
    }
    expected = {
        "cache_utils": device.CACHE_UTILS_SHA256,
        "modeling_phi3": device.MODELING_PHI3_SHA256,
        "modeling_qwen3": device.MODELING_QWEN3_SHA256,
    }
    if observed != expected or importlib.metadata.version("transformers") != EXPECTED_TRANSFORMERS:
        raise RuntimeError("reviewed Transformers package implementation differs")
    return observed


def _optimizer_keys(value: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if "optim" in str(key).lower():
                found.append(name)
            if isinstance(child, Mapping):
                found.extend(_optimizer_keys(child, name))
    return found


def run(protocol_path: Path, receipt_path: Path) -> dict[str, Any]:
    if "torch" in sys.modules or "transformers" in sys.modules:
        raise RuntimeError("Torch/Transformers was imported before preflight validation")
    if not protocol_path.is_file() or _sha256(protocol_path) != PROTOCOL_SHA256:
        raise RuntimeError("protocol differs from reviewed candidate-v7")
    protocol = json.loads(protocol_path.read_text())
    if not isinstance(protocol, dict):
        raise RuntimeError("protocol is not an object")
    driver_record = protocol.get("code_files", {}).get("pilot_driver.py")
    if (not isinstance(driver_record, dict)
            or driver_record.get("sha256") != DRIVER_SHA256):
        raise RuntimeError("protocol pilot driver binding changed")
    driver_path = Path(str(driver_record.get("path", "")))
    if (not driver_path.is_file() or driver_path.stat().st_size != driver_record.get("bytes")
            or _sha256(driver_path) != DRIVER_SHA256):
        raise RuntimeError("pilot_driver_v4.py differs before import")

    driver = _load("pilot_preflight_driver_v4", driver_path)
    validated = driver.validate(protocol_path, None)
    if validated != protocol or "torch" in sys.modules or "transformers" in sys.modules:
        raise RuntimeError("driver validate-only changed protocol or imported ML packages")
    pre_import = {
        "driver_validate": True,
        "torch_imported": False,
        "transformers_imported": False,
        "bound_code": len(protocol["code_files"]),
        "bound_core": len(protocol["core_files"]),
    }

    base = driver.load(
        "pilot_preflight_base_driver", Path(protocol["bindings"]["base_driver"]["path"])
    )
    _api, base_plan, base_review, original, device = base._validated_context(
        Path(protocol["bindings"]["base_plan"]["path"]),
        Path(protocol["bindings"]["base_review"]["path"]),
    )
    if "torch" in sys.modules or "transformers" in sys.modules:
        raise RuntimeError("base validation imported ML packages")
    plan = driver.runtime_plan(base_plan, protocol)
    output = Path(protocol["output"])
    lifecycle = _lifecycle_paths(output)
    _assert_absent(lifecycle)
    if receipt_path.exists() or not receipt_path.parent.is_dir():
        raise FileExistsError("receipt must be a new file in an existing directory")
    if receipt_path.resolve().is_relative_to(output.resolve()):
        raise RuntimeError("preflight receipt must remain outside cuda-v2")

    lock = original._acquire_lock(plan)
    lock_stat = os.fstat(lock.fileno())
    lock_evidence = {
        "path": plan["lock"]["path"],
        "device": lock_stat.st_dev,
        "inode": lock_stat.st_ino,
        "expected_device": plan["lock"]["device"],
        "expected_inode": plan["lock"]["inode"],
        "nonblocking_acquired": True,
        "released": False,
    }
    try:
        admission = device.admission(plan, output, allow_self=False)
        runtime_config, runtime_manifest = device._validate_runtime_views(plan)
    finally:
        lock.close()
        lock_evidence["released"] = True
    _assert_absent(lifecycle)

    disk_root = output.parent
    disk = shutil.disk_usage(disk_root)
    model_summary = _model_summary(runtime_manifest)
    torch = importlib.import_module("torch")
    torch_version = str(torch.__version__)
    torch_cuda_runtime = str(torch.version.cuda)
    if (not torch_version.startswith(EXPECTED_TORCH_PREFIX)
            or torch_cuda_runtime != EXPECTED_CUDA_RUNTIME
            or torch.cuda.is_initialized()):
        raise RuntimeError("reviewed Torch 2.7/CUDA12.8 CPU preflight runtime differs")
    implementation_hashes = _package_hashes(device)
    core = driver._load_frozen_core(original, original.CORE_ORDER, protocol["core_files"])
    imported_core_names = sorted(core)

    checkpoint_path = Path(protocol["arguments"]["checkpoint"])
    checkpoint_binding = _record(checkpoint_path)
    planned_checkpoint = plan.get("bindings", {}).get("checkpoint")
    if (not isinstance(planned_checkpoint, Mapping)
            or checkpoint_binding["path"] != str(Path(str(planned_checkpoint.get("path"))).resolve())
            or checkpoint_binding["sha256"] != planned_checkpoint.get("sha256")
            or checkpoint_binding["sha256"] != driver.PARENT_CHECKPOINT_SHA
            or ("bytes" in planned_checkpoint
                and checkpoint_binding["bytes"] != planned_checkpoint.get("bytes"))):
        raise RuntimeError("step-4608 checkpoint binding differs")
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    if not isinstance(checkpoint, Mapping):
        raise RuntimeError("trusted checkpoint is not a mapping")
    optimizer_keys = _optimizer_keys(checkpoint)
    if (optimizer_keys or checkpoint.get("schema") != "mesh-directed-adapter/v2"
            or checkpoint.get("step") != 4608
            or checkpoint.get("quality_certified") is not False):
        raise RuntimeError(
            f"trusted checkpoint metadata or optimizer-state contract changed: {optimizer_keys}"
        )
    checkpoint_summary = {
        **checkpoint_binding,
        "top_level_keys": sorted(str(key) for key in checkpoint),
        "optimizer_keys": optimizer_keys,
        "loaded_map_location": "cpu",
    }
    del checkpoint
    if torch.cuda.is_initialized():
        raise RuntimeError("preflight initialized CUDA")
    _assert_absent(lifecycle)

    return {
        "schema": "cuda-training-pilot-remote-preflight/v3",
        "protocol": _record(protocol_path),
        "driver": _record(driver_path),
        "pre_import_validation": pre_import,
        "frozen_core_cpu_import": {"module_names": imported_core_names, "count": len(core), "validated_file_count": len(protocol["core_files"]), "sized_bindings_revalidated": True},
        "base_environment": {
            "plan_schema": base_plan.get("schema"),
            "review_verdict": base_review.get("verdict"),
            "runtime_plan_sha256": plan["plan_sha256"],
            "device": plan["device"],
            "attention": plan["attention"],
        },
        "lock": lock_evidence,
        "admission": admission,
        "disk": {
            "path": str(disk_root),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "required_free_bytes": plan["cuda"]["disk_bytes"],
        },
        "runtime_views": {
            "config_binding": plan["runtime_views"]["config"],
            "manifest_binding": plan["runtime_views"]["manifest"],
            "config_arguments_manifest": runtime_config["arguments"]["manifest"],
            "models": model_summary,
        },
        "packages": {
            "torch": torch_version,
            "torch_cuda_runtime": torch_cuda_runtime,
            "transformers": importlib.metadata.version("transformers"),
            "implementation_sha256": implementation_hashes,
            "cuda_initialized": bool(torch.cuda.is_initialized()),
        },
        "checkpoint": checkpoint_summary,
        "artifact_bindings": {
            "bindings": protocol["bindings"],
            "code_files": protocol["code_files"],
            "core_files": protocol["core_files"],
        },
        "future_lifecycle_paths": {
            "paths": lifecycle,
            "all_absent_before_and_after": True,
        },
        "gpu_experiment_started": False,
        "model_weights_loaded": False,
        "output_created": False,
        "quality_certified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new JSON receipt outside the future cuda-v2 output")
    args = parser.parse_args()
    receipt = run(args.protocol, args.output)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({
        "schema": receipt["schema"],
        "protocol_sha256": receipt["protocol"]["sha256"],
        "runtime_plan_sha256": receipt["base_environment"]["runtime_plan_sha256"],
        "lock_released": receipt["lock"]["released"],
        "cuda_initialized": receipt["packages"]["cuda_initialized"],
        "future_paths_absent": receipt["future_lifecycle_paths"]["all_absent_before_and_after"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
