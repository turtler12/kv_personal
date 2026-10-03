#!/usr/bin/env python3
"""Stdlib-only CUDA supervisor for the frozen counterfactual diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Protocol, Sequence, cast


HERE = Path(__file__).resolve().parent
PLAN_MODULE = HERE / "cuda_plan.py"
STAGES = frozenset({"source", "recipient"})
_CREATED_STAGE_OUTPUTS: set[Path] = set()


class CudaDriverError(RuntimeError):
    """A fail-closed CUDA driver validation or execution error."""


class _LockHandle(Protocol):
    def fileno(self) -> int: ...

    def close(self) -> None: ...


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CudaDriverError(f"cannot read {label}: {error}") from error
    if not isinstance(value, dict):
        raise CudaDriverError(f"{label} must be an object")
    return value


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    # Exclusive creation is intentional: terminal and provenance records are
    # immutable evidence. A prior path must never be replaced, even after a
    # retry or a second process racing this writer.
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CudaDriverError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def _plan_api() -> ModuleType:
    """Load the sibling stdlib-only plan validator before any ML imports."""
    return _load_module("counterfactual_cuda_plan", PLAN_MODULE)


def _additive_module(plan: Mapping[str, Any], name: str) -> ModuleType:
    records = plan.get("additive_files")
    record = records.get(f"{name}.py") if isinstance(records, dict) else None
    if not isinstance(record, dict):
        raise CudaDriverError(f"missing additive binding: {name}.py")
    path_value = record.get("path")
    expected = record.get("sha256")
    expected_bytes = record.get("bytes")
    if (
        not isinstance(path_value, str)
        or not isinstance(expected, str)
        or isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
    ):
        raise CudaDriverError(f"invalid additive binding: {name}.py")
    path = Path(path_value)
    if (
        not path.is_file()
        or path.stat().st_size != expected_bytes
        or _file_sha256(path) != expected
    ):
        raise CudaDriverError(f"additive binding changed: {name}.py")
    resolved = path.resolve()
    occupied = sys.modules.get(name)
    if occupied is not None:
        occupied_path = Path(str(getattr(occupied, "__file__", ""))).resolve()
        if occupied_path != resolved:
            raise CudaDriverError(f"additive module collision: {name}")
        module = occupied
    else:
        # cuda_stages imports cuda_device by this canonical name. The module is
        # hash-bound above before it becomes available to that import.
        module = _load_module(name, resolved)
    if _file_sha256(path) != expected:
        raise CudaDriverError(f"additive binding changed during import: {name}.py")
    return module


def _validated_context(
    plan_path: Path, review_path: Path
) -> tuple[ModuleType, dict[str, Any], dict[str, Any], ModuleType, ModuleType]:
    plan_api = _plan_api()
    validate = getattr(plan_api, "validate_plan", None)
    validate_review = getattr(plan_api, "validate_review", None)
    load_driver = getattr(plan_api, "load_driver", None)
    if not callable(validate):
        raise CudaDriverError("cuda_plan.validate_plan missing")
    if not callable(validate_review):
        raise CudaDriverError("cuda_plan.validate_review missing")
    if not callable(load_driver):
        raise CudaDriverError("cuda_plan.load_driver missing")
    plan = validate(plan_path, verify_models=True, verify_environment=True)
    if not isinstance(plan, dict):
        raise CudaDriverError("cuda_plan.validate_plan returned invalid plan")
    driver_record = plan.get("additive_files", {}).get("cuda_driver.py")
    if (
        not isinstance(driver_record, dict)
        or Path(str(driver_record.get("path", ""))).resolve()
        != Path(__file__).resolve()
    ):
        raise CudaDriverError("active CUDA driver differs from plan binding")
    review = validate_review(plan, review_path)
    if not isinstance(review, dict):
        raise CudaDriverError("cuda_plan.validate_review returned invalid review")
    original = load_driver(plan)
    if not isinstance(original, ModuleType):
        raise CudaDriverError("cuda_plan.load_driver returned invalid module")
    device = _additive_module(plan, "cuda_device")
    configure_environment = getattr(device, "configure_environment", None)
    if not callable(configure_environment):
        raise CudaDriverError("cuda_device.configure_environment missing")
    configure_environment(plan)
    return plan_api, plan, review, original, device


def _require_lock(original: ModuleType, plan: Mapping[str, Any], lock_fd: int) -> dict[str, int]:
    validator = getattr(original, "_validate_lock_fd", None)
    if not callable(validator):
        raise CudaDriverError("frozen lock validator missing")
    value = validator(plan, lock_fd)
    if not isinstance(value, dict):
        raise CudaDriverError("frozen lock validator returned invalid evidence")
    return value


def run_internal_stage(
    stage: str,
    *,
    plan_path: Path,
    review_path: Path,
    output: Path,
    lock_fd: int,
) -> dict[str, Any]:
    """Run one isolated source or recipient stage after all pre-import gates."""
    if stage not in STAGES:
        raise CudaDriverError(f"unknown stage: {stage}")
    plan_api, plan, _review, original, device = _validated_context(
        plan_path, review_path
    )
    lock = _require_lock(original, plan, lock_fd)
    admission = getattr(device, "admission", None)
    configure_torch = getattr(device, "configure_torch", None)
    if not callable(admission) or not callable(configure_torch):
        raise CudaDriverError("cuda_device admission/configuration API missing")
    admission_evidence = admission(plan, output, allow_self=False)
    if output.exists():
        raise CudaDriverError(f"stage output exists: {output}")
    output.mkdir(parents=True)
    _CREATED_STAGE_OUTPUTS.add(output.resolve())
    _write_new(
        output / "STARTUP.json",
        {"schema": "counterfactual-cuda-stage-startup/v1", "stage": stage,
         "pid": os.getpid(), "plan_sha256": plan["plan_sha256"],
         "lock": lock, "admission": admission_evidence,
         "started_unix": time.time(), "quality_certified": False},
    )
    torch_evidence = configure_torch(plan)

    # Torch and Transformers may first become reachable below this point.
    helpers = original.load_bound_helpers(plan)
    core = original.load_frozen_core(plan)
    read_bundle = getattr(plan_api, "read_bundle", None)
    if not callable(read_bundle):
        raise CudaDriverError("cuda_plan.read_bundle missing")
    bundle = read_bundle(plan, helpers["scorer"])
    if not isinstance(bundle, tuple) or len(bundle) != 3:
        raise CudaDriverError("cuda_plan.read_bundle returned invalid bundle")
    _write_new(
        output / "RUN.json",
        {
            "schema": "counterfactual-logit-cuda-stage-run/v1",
            "stage": stage,
            "pid": os.getpid(),
            "plan_sha256": plan["plan_sha256"],
            "quality_certified": False,
            "promotion_allowed": False,
            "lock": lock,
            "admission": admission_evidence,
            "torch": torch_evidence,
            "started_unix": time.time(),
        },
    )
    original_stages = original._load_bound_modules(
        ("runtime_stages",), plan["bindings"]
    )["runtime_stages"]
    if sys.modules.get("runtime_stages") is not original_stages:
        raise CudaDriverError("frozen runtime_stages import identity changed")
    cuda_stages = _additive_module(plan, "cuda_stages")
    runner = getattr(cuda_stages, "run_stage", None)
    if not callable(runner):
        raise CudaDriverError("cuda_stages.run_stage missing")
    result = runner(stage, output, plan, core, bundle)
    if not isinstance(result, dict):
        raise CudaDriverError("cuda_stages.run_stage returned invalid result")
    return {
        **result,
        "driver": {
            "stage": stage,
            "pid": os.getpid(),
            "plan_sha256": plan["plan_sha256"],
            "lock": lock,
        },
    }


def _launch_stage(
    stage: str,
    *,
    plan_path: Path,
    review_path: Path,
    run_output: Path,
    lock_fd: int,
    plan_sha256: str,
) -> dict[str, Any]:
    stage_output = run_output / stage
    log_path = run_output / f"stage-{stage}.log"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--plan",
        str(plan_path),
        "--review",
        str(review_path),
        "--output",
        str(stage_output),
        "--lock-fd",
        str(lock_fd),
    ]
    started = time.time()
    with log_path.open("x") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock_fd,),
            text=True,
        )
        code = process.wait()
    record = {
        "schema": "counterfactual-logit-stage-exit/v1",
        "stage": stage,
        "pid": process.pid,
        "started_unix": started,
        "finished_unix": time.time(),
        "exit_code": code,
        "log_path": str(log_path.resolve()),
        "output_path": str(stage_output.resolve()),
        "plan_sha256": plan_sha256,
    }
    _write_new(run_output / f"stage-{stage}-result.json", record)
    if code:
        raise CudaDriverError(f"{stage} stage exited {code}; see {log_path}")
    result = _read(stage_output / "result.json", f"{stage} result")
    terminal = {
        **record,
        "result_sha256": hashlib.sha256(
            (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest(),
    }
    _write_new(run_output / f"{stage}-DONE.json", terminal)
    return record


def _require_completed_source(
    run_output: Path, plan: Mapping[str, Any]
) -> dict[str, Any]:
    """Mirror the frozen recipient's stdlib source-exit gate before it launches."""
    terminal = _read(run_output / "source-DONE.json", "source completion")
    exited = _read(run_output / "stage-source-result.json", "source exit")
    result = _read(run_output / "source/result.json", "source result")
    result_sha = hashlib.sha256(
        (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    if (
        terminal.get("result_sha256") != result_sha
        or any(terminal.get(key) != value for key, value in exited.items())
        or exited.get("stage") != "source"
        or exited.get("exit_code") != 0
        or exited.get("plan_sha256") != plan.get("plan_sha256")
        or Path(str(exited.get("output_path", ""))).resolve()
        != (run_output / "source").resolve()
        or result.get("driver", {}).get("plan_sha256") != plan.get("plan_sha256")
        or result.get("driver", {}).get("pid") != exited.get("pid")
        or result.get("driver", {}).get("stage") != "source"
    ):
        raise CudaDriverError("source result/exit provenance mismatch")
    pid = exited.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        raise CudaDriverError("invalid source process ID")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise CudaDriverError("source process has not exited")
    manifest_value = result.get("manifest")
    manifest_sha = result.get("manifest_sha256")
    if not isinstance(manifest_value, str) or not isinstance(manifest_sha, str):
        raise CudaDriverError("source manifest provenance missing")
    manifest = Path(manifest_value)
    if (
        manifest.resolve() != (run_output / "source/sources/manifest.json").resolve()
        or not manifest.is_file()
        or _file_sha256(manifest) != manifest_sha
    ):
        raise CudaDriverError("source manifest missing or changed")
    return result


def run_supervisor(
    plan_path: Path, review_path: Path, output: Path
) -> dict[str, Any]:
    """Hold the CUDA lock and run source then recipient in separate processes."""
    if output.exists():
        raise CudaDriverError(f"output exists: {output}")
    _plan_api_module, plan, _review, original, device = _validated_context(
        plan_path, review_path
    )
    admission = getattr(device, "admission", None)
    if not callable(admission):
        raise CudaDriverError("cuda_device.admission missing")
    disk_bytes = plan.get("budgets", {}).get("disk_bytes")
    if (
        isinstance(disk_bytes, bool)
        or not isinstance(disk_bytes, int)
        or shutil.disk_usage(output.parent).free < disk_bytes
    ):
        raise CudaDriverError("less than pinned disk reserve")
    acquire = getattr(original, "_acquire_lock", None)
    if not callable(acquire):
        raise CudaDriverError("frozen lock acquisition missing")
    lock = cast(_LockHandle, acquire(plan))
    try:
        admission_evidence = admission(plan, output, allow_self=False)
        output.mkdir(parents=False)
        lock_evidence = _require_lock(original, plan, lock.fileno())
        _write_new(
            output / "RUN.json",
            {
                "schema": "counterfactual-logit-run/v1",
                "plan_sha256": plan["plan_sha256"],
                "supervisor_pid": os.getpid(),
                "started_unix": time.time(),
                "lock": lock_evidence,
                "admission": admission_evidence,
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
        source = _launch_stage(
            "source",
            plan_path=plan_path,
            review_path=review_path,
            run_output=output,
            lock_fd=lock.fileno(),
            plan_sha256=plan["plan_sha256"],
        )
        _require_completed_source(output, plan)
        recipient = _launch_stage(
            "recipient",
            plan_path=plan_path,
            review_path=review_path,
            run_output=output,
            lock_fd=lock.fileno(),
            plan_sha256=plan["plan_sha256"],
        )
        done = {
            "schema": "counterfactual-logit-run-complete/v1",
            "plan_sha256": plan["plan_sha256"],
            "quality_certified": False,
            "promotion_allowed": False,
            "stages": {"source": source, "recipient": recipient},
            "finished_unix": time.time(),
        }
        _write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        if output.is_dir() and not (output / "FAILED.json").exists():
            _write_new(
                output / "FAILED.json",
                {
                    "schema": "counterfactual-logit-run-failed/v1",
                    "plan_sha256": plan["plan_sha256"],
                    "quality_certified": False,
                    "promotion_allowed": False,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "failed_unix": time.time(),
                },
            )
        raise
    finally:
        lock.close()


def _write_stage_failure(output: Path, stage: str, error: BaseException) -> None:
    if (output.resolve() in _CREATED_STAGE_OUTPUTS
            and output.is_dir() and not (output / "FAILED.json").exists()):
        _write_new(
            output / "FAILED.json",
            {
                "schema": "counterfactual-logit-cuda-stage-failed/v1",
                "stage": stage,
                "pid": os.getpid(),
                "quality_certified": False,
                "promotion_allowed": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "failed_unix": time.time(),
            },
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--stage", choices=tuple(sorted(STAGES)))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args(argv)
    try:
        if args.run:
            if args.lock_fd is not None:
                raise CudaDriverError("supervisor does not accept --lock-fd")
            run_supervisor(args.plan, args.review, args.output)
        else:
            if args.lock_fd is None:
                raise CudaDriverError("stage requires --lock-fd")
            result = run_internal_stage(
                args.stage,
                plan_path=args.plan,
                review_path=args.review,
                output=args.output,
                lock_fd=args.lock_fd,
            )
            _write_new(args.output / "result.json", result)
            _write_new(
                args.output / "DONE.json",
                {
                    "schema": "counterfactual-logit-cuda-stage-complete/v1",
                    "stage": args.stage,
                    "pid": os.getpid(),
                    "plan_sha256": result["driver"]["plan_sha256"],
                    "quality_certified": False,
                    "promotion_allowed": False,
                    "finished_unix": time.time(),
                },
            )
        return 0
    except BaseException as error:
        if args.stage is not None:
            _write_stage_failure(args.output, args.stage, error)
        print(f"cuda_driver: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
