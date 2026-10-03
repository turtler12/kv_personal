"""TRAIN-only H100 validation driver for the CUDA-FP64 ridge repair."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Mapping

import cuda_fp64_ridge
import validate_repair


SCHEMA = "phi-granite-cuda-fp64-ridge-protocol/v1"
REPORT_SCHEMA = "phi-granite-cuda-fp64-ridge-run/v1"
V1_PROTOCOL_SHA256 = "36abe7bac70d883a6a8ff2e10b2857e5c7033cdd31e772c37a03a97f31dade42"
SOURCE_MANIFEST_SHA256 = (
    "3edd13708ee84df04d58f4b6da88a75da0afc9d73298379107ff6cdf44e4416d"
)
GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
PROTECTED_PID = 68068
TIMEOUT_SECONDS = 600


def validate_protocol(path: Path, expected_sha256: str, diagnostic: Any) -> tuple[dict[str, Any], Path, Path]:
    if diagnostic.sha(path) != expected_sha256:
        raise ValueError("repair protocol changed")
    protocol = json.loads(path.read_text())
    expected_code = {"repair_driver", "cuda_fp64_ridge", "validate_repair", "diagnose_initializer"}
    if (
        protocol.get("schema") != SCHEMA
        or protocol.get("seed") != 2026100103
        or protocol.get("timeout_seconds") != TIMEOUT_SECONDS
        or set(protocol.get("code", {})) != expected_code
        or protocol.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
        or protocol.get("expected_layers") != 40
        or protocol.get("expected_rows_per_layer") != cuda_fp64_ridge.EXPECTED_ROWS
        or protocol.get("backward_error_maximum") != cuda_fp64_ridge.BACKWARD_ERROR_MAX
        or protocol.get("ridge") != 0.01
        or protocol.get("maximum_tokens") != 16_384
        or protocol.get("cuda", {}).get("gpu_uuid") != GPU_UUID
        or protocol.get("cuda", {}).get("protected_pid") != PROTECTED_PID
        or protocol.get("training_authorized") is not False
        or protocol.get("optimizer_allowed") is not False
        or protocol.get("dev_access_allowed") is not False
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
    ):
        raise ValueError("repair protocol contract changed")
    active = {
        "repair_driver": Path(__file__),
        "cuda_fp64_ridge": Path(cuda_fp64_ridge.__file__),
        "validate_repair": Path(validate_repair.__file__),
        "diagnose_initializer": Path(diagnostic.__file__),
    }
    for name, local in active.items():
        if diagnostic.check(protocol["code"][name]).resolve() != local.resolve():
            raise ValueError(f"active {name} is not bound")
    v1_protocol = diagnostic.check(protocol["v1_protocol"])
    captures = diagnostic.check(protocol["source_captures_index"])
    if protocol["v1_protocol"]["sha256"] != V1_PROTOCOL_SHA256:
        raise ValueError("v1 protocol binding changed")
    failed_root = Path(protocol["failed_run_root"])
    expected_root = Path(json.loads(v1_protocol.read_text())["output_root"]) / "run-v1"
    if (
        failed_root.resolve() != expected_root.resolve()
        or captures.resolve() != (failed_root / "source/captures.json").resolve()
    ):
        raise ValueError("failed run or source index path changed")
    output = Path(protocol["output_root"])
    if not output.is_absolute() or output.exists() or output.is_symlink():
        raise ValueError("repair output must be a new absolute path")
    return protocol, v1_protocol, captures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "training_performed": False,
        "optimizer_created": False,
        "dev_accessed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    output: Path | None = None
    lock = None
    runtime = adapter = pairs = None
    diagnostic = None
    torch = None
    cleanup: Mapping[str, Any] | None = None
    primary: BaseException | None = None
    started = time.monotonic()

    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"repair validation exceeded {TIMEOUT_SECONDS} seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(TIMEOUT_SECONDS)
    try:
        repair_root = Path(__file__).resolve().parent
        diagnostic_path = repair_root / "diagnose_initializer.py"
        spec = importlib.util.spec_from_file_location("diagnose_initializer", diagnostic_path)
        if spec is None or spec.loader is None:
            raise ImportError("bound diagnostic helper cannot be loaded")
        diagnostic = importlib.util.module_from_spec(spec)
        sys.modules["diagnose_initializer"] = diagnostic
        spec.loader.exec_module(diagnostic)
        protocol, v1_path, captures_path = validate_protocol(
            args.protocol, args.protocol_sha256, diagnostic
        )
        output = Path(protocol["output_root"])
        output.mkdir()
        report["protocol_sha256"] = args.protocol_sha256
        v1_raw = json.loads(v1_path.read_text())
        for record in [
            *v1_raw["code"].values(), v1_raw["manifest"], v1_raw["data"], v1_raw["plan"]
        ]:
            diagnostic.check(record)
        code_root = diagnostic.check(v1_raw["code"]["driver"]).parent
        sys.path.insert(0, str(code_root))
        pilot = importlib.import_module("pilot_driver")
        v1_protocol, payload = pilot.validate(v1_path, V1_PROTOCOL_SHA256)
        if (
            protocol.get("data_sha256") != v1_protocol["data"]["sha256"]
            or protocol.get("initialization_ids_sha256")
            != payload["initialization_ids_sha256"]
        ):
            raise ValueError("repair data binding changed")
        source = diagnostic.verify_source_evidence(
            protocol, v1_protocol, payload, captures_path, pilot
        )
        captures = source.pop("captures")
        report["source_reuse"] = source
        report["failed_attempt"] = diagnostic.verify_failed_attempt(protocol)

        guard = importlib.import_module("resource_guard")
        if (
            protocol["cuda"] != v1_protocol["cuda"]
            or protocol["runtime_versions"] != v1_protocol["runtime_versions"]
            or {key: importlib.metadata.version(key) for key in guard.VERSIONS}
            != guard.VERSIONS
        ):
            raise ValueError("repair runtime contract differs from v1")
        setattr(guard, "ROOT", output)
        lock_path = Path(protocol["lock"]["path"])
        lock = lock_path.open("r+")
        stat = os.fstat(lock.fileno())
        if protocol["lock"] != v1_protocol["lock"] or (stat.st_dev, stat.st_ino) != (
            protocol["lock"]["device"], protocol["lock"]["inode"]
        ):
            raise ValueError("persistent lock binding changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        report["admission"] = guard.resources(protocol, admission=True)
        os.environ.update({
            "CUDA_VISIBLE_DEVICES": GPU_UUID,
            "USE_TF": "0",
            "USE_FLAX": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        })
        import torch as loaded_torch
        import transformers  # type: ignore[reportMissingImports]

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

        def teacher_monitor(row: Mapping[str, Any]) -> None:
            progress.append({
                "progress": dict(row),
                "resources": guard.resources(protocol, admission=False),
            })

        pairs, declarations = pilot._initialization_pairs(
            runtime, payload, captures, torch, teacher_monitor
        )
        adapter, validation = validate_repair.validate_all_layers(
            pairs,
            predeclared=declarations,
            training_case_ids=payload["training_ids"],
            output=output / "all-layer-validation.json",
            fresh=fresh,
            adapter_class=adapter_module.PositionAwareAdapter,
            rendering=rendering,
            torch=torch,
            seed=2026100103,
        )
        adapter_manifest = roster.parameter_manifest(torch, adapter)
        model_after = roster.parameter_manifest(torch, runtime.model)
        if model_before != model_after or model_before.get("finite") is not True:
            raise ValueError("frozen Granite model changed")
        source_after = diagnostic.verify_source_evidence(
            protocol, v1_protocol, payload, captures_path, pilot
        )
        source_after.pop("captures")
        if source_after != source:
            raise ValueError("source evidence changed during repair validation")
        if (
            len(progress) != 16
            or [row.get("progress") for row in progress]
            != [
                {"stage": "initialization_teacher", "completed": index, "total": 16}
                for index in range(1, 17)
            ]
        ):
            raise ValueError("teacher progress changed")
        report.update({
            "validation": validation,
            "teacher_progress": progress,
            "teacher_count": len(progress),
            "declaration_case_ids": [row["case_id"] for row in declarations],
            "adapter_parameter_manifest": adapter_manifest,
            "granite_parameter_manifest": model_before,
            "granite_frozen": True,
            "source_files_unchanged": True,
            "elapsed_seconds_before_cleanup": time.monotonic() - started,
        })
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
        del adapter, pairs
        if torch is not None:
            try:
                roster = sys.modules.get("roster_runtime")
                if roster is not None:
                    cleanup = roster._final_cleanup(torch, runtime)
            except BaseException as error:
                report["cleanup_error"] = {"type": type(error).__name__, "message": str(error)}
                if primary is None:
                    primary = error
        report["cleanup"] = dict(cleanup) if cleanup is not None else None
        report["strict_zero_cleanup"] = cleanup is not None and cleanup.get("strict_zero") is True
        report["elapsed_seconds"] = time.monotonic() - started
        report["validation_complete"] = (
            primary is None
            and report["strict_zero_cleanup"] is True
            and report.get("validation", {}).get("layer_count") == 40
            and report.get("teacher_count") == 16
            and report.get("source_files_unchanged") is True
        )
        if lock is not None:
            lock.close()
        if output is not None and diagnostic is not None:
            diagnostic.write(output / "repair-validation-report.json", report)
    return 0 if report.get("validation_complete") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
