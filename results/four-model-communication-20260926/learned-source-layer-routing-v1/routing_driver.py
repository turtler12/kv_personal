"""Bound recipient-study driver for learned source-layer routing."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any, Mapping


ROOT = Path("/home/ubuntu/model-mesh-20260926/learned-source-layer-routing-v1")
SCHEMA = "learned-source-layer-routing-training-protocol/v1"
PARENT_SHA256 = "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
PARENT_BYTES = 392_226_317
PREPARED_SHA256 = "c91e70ee123c45261399769d6a3d0459f919b2e109c20db66ae082c946b5c6a6"
RUNTIME_STAGES_SHA256 = "c41e8c77697f8d3ce11832097bcd7a58d5fd257e1f84cd09bba5f623359d62fe"
RUNTIME_STAGES_BYTES = 27_776
CODE_KEYS = {
    "study_driver", "launch", "base_capture_driver", "runtime_stages",
    "routing_execution", "routing_recipient", "routing_stage", "routing_adapter",
    "routing_train", "routing_diagnostic", "routing_capture", "routing",
    "coverage_stage", "pair_train", "pair_capture", "pilot_runtime",
}
INPUT_KEYS = {
    "prepared", "capture_manifest", "capture_protocol", "capture_result",
    "capture_done", "capture_exit", "capture_release", "parent_checkpoint",
    "decision_contract", "study_plan",
}
MODULE_KEYS = {
    "routing_recipient", "routing_stage", "routing_adapter", "routing_train",
    "routing_diagnostic", "routing_capture", "runtime_cache", "pair_train",
    "coverage_stage", "mesh_campaign", "mesh_rendering", "mesh_adapter",
    "mesh_architectures", "routing", "pair_capture",
}
BASE = {
    "plan": {
        "path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/plan-v4/plan.json",
        "sha256": "094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda",
        "bytes": 47_562,
    },
    "driver": {
        "path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/code-v4/cuda_driver.py",
        "sha256": "5f5ce8e3dcf3a86b4d8e2918a4ef64014866fb10248b95b73589c0a15f13c8e7",
        "bytes": 19_183,
    },
    "review": {
        "path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/plan-v4/launch-review.json",
        "sha256": "9ce2b8fa5de3345f91a756cbc4684aca84aeecf174160fadd346092e69f9c13d",
        "bytes": 4_907,
    },
}
RESOURCE_LIMITS = {
    "minimum_free_bytes": 64 << 30,
    "allocator_limit_bytes": 52 << 30,
    "observed_process_ceiling_bytes": 60 << 30,
    "disk_free_reserve_bytes": 30 << 30,
}
STORAGE = {
    "captures_already_on_disk": True,
    "endpoint_allowance_bytes_each": 392 * 1024**2,
    "endpoint_count": 2,
    "atomic_checkpoint_allowance_bytes": 392 * 1024**2,
    "metadata_and_journal_allowance_bytes": 512 * 1024**2,
    "teacher_reference_allowance_bytes": 256 * 1024**2,
}
RELEASE_FIELDS = {
    "schema", "capture_protocol_sha256", "source_pid", "monitor_pid",
    "source_exit_returncode", "driver_running", "source_process_absent",
    "monitor_process_absent", "allocated_after_cublas_clear",
    "reserved_after_cleanup", "strict_zero_cleanup", "gpu_lane_released",
    "lock_device", "lock_inode", "lock_free", "quality_certified", "evidence_unix",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def check(record: Any) -> Path:
    if not isinstance(record, Mapping) or set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("bound record fields changed")
    path = Path(str(record.get("path", "")))
    if (
        not path.is_file() or path.is_symlink()
        or path.stat().st_size != record.get("bytes")
        or sha256(path) != record.get("sha256")
    ):
        raise ValueError(f"bound file changed: {path}")
    return path


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dead(pid: Any) -> None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 2:
        raise ValueError("invalid owned process identity")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise ValueError(f"owned process is still active: {pid}")


def storage_admission(protocol: Mapping[str, Any], output: Path) -> dict[str, Any]:
    if protocol.get("storage") != STORAGE:
        raise ValueError("recipient storage allowance changed")
    required = (
        RESOURCE_LIMITS["disk_free_reserve_bytes"]
        + STORAGE["endpoint_count"] * STORAGE["endpoint_allowance_bytes_each"]
        + STORAGE["atomic_checkpoint_allowance_bytes"]
        + STORAGE["metadata_and_journal_allowance_bytes"]
        + STORAGE["teacher_reference_allowance_bytes"]
    )
    probe = output.parent if output.parent.exists() else ROOT
    free = shutil.disk_usage(probe).free
    if free < required:
        raise RuntimeError(f"recipient disk admission failed: {free} < {required}")
    return {"required_bytes": required, "free_bytes": free, "storage": dict(STORAGE)}


def _source_completion(protocol: Mapping[str, Any]) -> dict[str, Any]:
    inputs = protocol["inputs"]
    capture_protocol = read(check(inputs["capture_protocol"]))
    result = read(check(inputs["capture_result"]))
    done = read(check(inputs["capture_done"]))
    exited = read(check(inputs["capture_exit"]))
    release = read(check(inputs["capture_release"]))
    capture_protocol_sha = inputs["capture_protocol"]["sha256"]
    final_cleanup = result.get("final_cleanup")
    if (
        capture_protocol.get("output") != str(ROOT / "capture-v2")
        or capture_protocol.get("case_count") != 64
        or capture_protocol.get("capture_count") != 128
        or capture_protocol.get("raw_source_bytes") != 17_570_267_136
        or result.get("case_count") != 64
        or result.get("capture_count") != 128
        or result.get("raw_content_bytes") != 17_570_267_136
        or result.get("manifest") != inputs["capture_manifest"]
        or result.get("training_performed") is not False
        or result.get("recipient_model_loaded") is not False
        or result.get("quality_certified") is not False
        or not isinstance(final_cleanup, Mapping)
        or final_cleanup.get("allocated_after_cublas_clear") != 0
        or final_cleanup.get("reserved_after_cleanup") != 0
        or done.get("pid") != exited.get("pid")
        or done.get("result_sha256") != inputs["capture_result"]["sha256"]
        or done.get("protocol_sha256") != capture_protocol_sha
        or done.get("quality_certified") is not False
        or exited.get("protocol_sha256") != capture_protocol_sha
        or exited.get("returncode") != 0
        or exited.get("driver_running") is not False
        or exited.get("error") is not None
    ):
        raise ValueError("source capture completion changed")
    if not isinstance(release, Mapping) or set(release) != RELEASE_FIELDS:
        raise ValueError("source capture release fields changed")
    evidence_unix = release.get("evidence_unix")
    if (
        release.get("schema") != "learned-source-layer-routing-capture-release/v2"
        or release.get("capture_protocol_sha256") != capture_protocol_sha
        or release.get("source_pid") != exited.get("pid")
        or release.get("monitor_pid") != exited.get("monitor_pid")
        or release.get("source_exit_returncode") != 0
        or release.get("driver_running") is not False
        or release.get("source_process_absent") is not True
        or release.get("monitor_process_absent") is not True
        or release.get("allocated_after_cublas_clear") != 0
        or release.get("reserved_after_cleanup") != 0
        or release.get("strict_zero_cleanup") is not True
        or release.get("gpu_lane_released") is not True
        or release.get("lock_device") != 64_769
        or release.get("lock_inode") != 19_190_451
        or release.get("lock_free") is not True
        or release.get("quality_certified") is not False
        or isinstance(evidence_unix, bool)
        or not isinstance(evidence_unix, (int, float))
        or not math.isfinite(float(evidence_unix))
        or float(evidence_unix) <= 0
    ):
        raise ValueError("source capture release changed")
    dead(exited.get("pid"))
    dead(exited.get("monitor_pid"))
    return {
        "case_count": 64, "capture_count": 128,
        "raw_content_bytes": 17_570_267_136,
        "strict_zero_cleanup": True, "owned_processes_absent": True,
    }


def validate(protocol_path: Path, review_path: Path | None = None) -> dict[str, Any]:
    protocol = read(protocol_path)
    expected_fields = {
        "schema", "output", "seed", "timeout_seconds", "expected_recipient_forwards",
        "quality_certified", "promotion_allowed", "training_allowed", "resource_limits",
        "storage", "code", "inputs", "base",
    }
    if (
        not isinstance(protocol, dict) or set(protocol) != expected_fields
        or protocol.get("schema") != SCHEMA
        or protocol.get("output") != str(ROOT / "newrun-v3")
        or protocol.get("seed") != 2_026_093_001
        or protocol.get("timeout_seconds") != 3_600
        or protocol.get("expected_recipient_forwards") != 2_832
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("training_allowed") is not True
        or protocol.get("resource_limits") != RESOURCE_LIMITS
        or protocol.get("storage") != STORAGE
        or set(protocol.get("code", {})) != CODE_KEYS
        or set(protocol.get("inputs", {})) != INPUT_KEYS
        or protocol.get("base") != BASE
    ):
        raise ValueError("recipient-study scope changed")
    for group in ("code", "inputs", "base"):
        for record in protocol[group].values():
            check(record)
    if Path(protocol["code"]["study_driver"]["path"]).resolve() != Path(__file__).resolve():
        raise ValueError("active study driver is not bound")
    stages = protocol["code"]["runtime_stages"]
    if stages.get("bytes") != RUNTIME_STAGES_BYTES or stages.get("sha256") != RUNTIME_STAGES_SHA256:
        raise ValueError("runtime stage binding changed")
    prepared = read(check(protocol["inputs"]["prepared"]))
    parent = protocol["inputs"]["parent_checkpoint"]
    decision = read(check(protocol["inputs"]["decision_contract"]))
    if (
        prepared.get("schema") != "learned-source-layer-routing-prepared/v1"
        or prepared.get("prepared_sha256") != PREPARED_SHA256
        or len(prepared.get("pairs", [])) != 64
        or len(prepared.get("directions", [])) != 128
        or parent.get("sha256") != PARENT_SHA256
        or parent.get("bytes") != PARENT_BYTES
        or decision.get("schema") != "learned-source-layer-routing-decision-contract/v1"
        or decision.get("status") != "FROZEN"
        or decision.get("defined_before_outcome_inspection") is not True
        or decision.get("prepared_binding", {}).get("prepared_sha256") != PREPARED_SHA256
        or decision.get("lifecycle", {}).get("quality_certified") is not False
        or decision.get("lifecycle", {}).get("promotion_allowed") is not False
        or decision.get("lifecycle", {}).get("dev_evaluation_allowed") is not False
        or decision.get("lifecycle", {}).get("heldout_evaluation_allowed") is not False
    ):
        raise ValueError("prepared, parent, or frozen decision binding changed")
    _source_completion(protocol)
    if review_path is not None:
        review = read(review_path)
        if (
            review.get("verdict") != "APPROVE_TRAINING_EXECUTION"
            or review.get("protocol_sha256") != sha256(protocol_path)
            or review.get("quality_certified") is not False
        ):
            raise ValueError("training review differs from protocol")
    return protocol


def validate_runtime_stage_binding(protocol: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
    bound = protocol["code"]["runtime_stages"]
    legacy = plan.get("bindings", {}).get("runtime_stages.py")
    if legacy != {key: bound[key] for key in ("path", "sha256")}:
        raise ValueError("frozen runtime stage alias changed")
    check(bound)


def runtime_plan(protocol: Mapping[str, Any], plan: Mapping[str, Any], protocol_binding: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(plan))
    result["bindings"]["checkpoint"] = dict(protocol["inputs"]["parent_checkpoint"])
    result["bindings"]["protocol"] = dict(protocol_binding)
    result["bindings"]["routing_decision_contract"] = dict(protocol["inputs"]["decision_contract"])
    result["training_allowed"] = True
    result["paired_source_training"] = {
        "experiment": "learned-source-layer-routing",
        "updates_per_arm": 128,
        "expected_recipient_forwards": 2_832,
        "seed": 2_026_093_001,
        "protocol_sha256": protocol_binding["sha256"],
        "prepared_sha256": PREPARED_SHA256,
    }
    result.pop("plan_sha256", None)
    result["plan_sha256"] = canonical_sha256(result)
    return result


def execute(
    protocol: dict[str, Any],
    base_plan: Mapping[str, Any],
    active_plan: Mapping[str, Any],
    original: Any,
    device: Any,
    output: Path,
) -> dict[str, Any]:
    """Load the complete bound closure and run the single recipient study."""

    device.configure_torch(base_plan)
    import torch

    torch.set_num_threads(8)
    torch.manual_seed(2_026_093_001)
    core = original.load_frozen_core(base_plan)
    original.load_bound_helpers(base_plan)
    validate_runtime_stage_binding(protocol, base_plan)
    loaded: dict[str, Any] = {}
    loaded["runtime_stages"] = load(
        "runtime_stages", check(protocol["code"]["runtime_stages"])
    )
    for name in (
        "routing_execution", "routing_recipient", "routing_stage", "routing_adapter",
        "routing_train", "routing_diagnostic", "routing_capture", "routing",
        "coverage_stage", "pair_train", "pair_capture",
    ):
        loaded[name] = load(name, check(protocol["code"][name]))
    pilot = load("pair_pilot_runtime", check(protocol["code"]["pilot_runtime"]))
    if "runtime_cache" not in sys.modules:
        raise ValueError("frozen helper closure lacks runtime_cache")
    loaded["runtime_cache"] = sys.modules["runtime_cache"]
    for name in ("mesh_campaign", "mesh_rendering", "mesh_adapter", "mesh_architectures"):
        if name not in core:
            raise ValueError(f"frozen core lacks {name}")
        loaded[name] = core[name]
    core = dict(core)
    core.update({
        "coverage_stage": loaded["coverage_stage"],
        "pair_train": loaded["pair_train"],
        "pair_capture": loaded["pair_capture"],
        "runtime_cache": loaded["runtime_cache"],
    })
    if not MODULE_KEYS.issubset(loaded):
        raise ValueError("recipient execution module closure changed")
    prepared = read(check(protocol["inputs"]["prepared"]))
    result = loaded["routing_execution"].run_recipient_study(
        output,
        active_plan,
        core,
        device,
        pilot,
        prepared,
        check(protocol["inputs"]["capture_manifest"]),
        protocol["inputs"]["parent_checkpoint"],
        loaded,
    )
    if (
        result.get("schema") != "learned-source-layer-routing-recipient-study/v1"
        or result.get("prepared_sha256") != PREPARED_SHA256
        or result.get("forward_audit", {}).get("forward_calls") != 2_832
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
    ):
        raise ValueError("recipient execution result changed")
    gc.collect()
    return result



def clear_exception_frames(error: BaseException) -> None:
    """Release dead frame locals while retaining Python3.10 tracebacks and causes."""
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        for nested in (current.__cause__, current.__context__):
            if nested is not None:
                pending.append(nested)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol = validate(args.protocol, args.review)
    if not args.validate_only and args.review is None:
        parser.error("--review is required for execution")
    boundary = load(
        "routing_base_capture_context", check(protocol["code"]["base_capture_driver"])
    )
    _base, plan, original, device = boundary.context(protocol)
    validate_runtime_stage_binding(protocol, plan)
    if args.validate_only:
        print(json.dumps({
            "protocol_sha256": sha256(args.protocol), "base_validated": True,
            "torch_imported": "torch" in sys.modules, "gpu_started": False,
        }))
        return
    protocol_sha = sha256(args.protocol)
    binding = {
        "path": str(args.protocol.resolve()), "bytes": args.protocol.stat().st_size,
        "sha256": protocol_sha,
    }
    active_plan = runtime_plan(protocol, plan, binding)
    output = Path(protocol["output"])
    lock = original._acquire_lock(plan)
    created = False
    cleanup_failure = None
    primary_traceback = None
    try:
        disk = storage_admission(protocol, output)
        admission = device.admission(active_plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write_new(output / "RUN.json", {
            "pid": os.getpid(), "unix": time.time(), "protocol_sha256": protocol_sha,
            "admission": admission, "disk_admission": disk,
        })
        write_new(output / "runtime-plan.json", active_plan)
        primary: BaseException | None = None
        result: dict[str, Any] | None = None
        cleanup: Mapping[str, Any] | None = None
        try:
            result = execute(protocol, plan, active_plan, original, device, output)
        except BaseException as error:
            primary = error
            primary_traceback = "".join(traceback.format_exception(type(error), error, error.__traceback__))
            clear_exception_frames(error)
            gc.collect()
        finally:
            try:
                observed_cleanup = device.cleanup(
                    active_plan, output, "recipient", final=True
                )
                if (
                    not isinstance(observed_cleanup, Mapping)
                    or observed_cleanup.get("allocated_after_cublas_clear") != 0
                    or observed_cleanup.get("reserved_after_cleanup") != 0
                ):
                    raise RuntimeError("recipient stage retained CUDA memory")
                cleanup = observed_cleanup
            except BaseException as cleanup_error:
                cleanup_failure = {"type": type(cleanup_error).__name__, "error": str(cleanup_error)}
                if primary is not None:
                    raise primary.with_traceback(primary.__traceback__) from cleanup_error
                raise
        if primary is not None:
            raise primary.with_traceback(primary.__traceback__)
        if result is None or cleanup is None:
            raise RuntimeError("recipient execution or cleanup result missing")
        result = {**result, "final_cleanup": dict(cleanup)}
        write_new(output / "result.json", result)
        write_new(output / "DONE.json", {
            "pid": os.getpid(), "unix": time.time(), "protocol_sha256": protocol_sha,
            "result_sha256": sha256(output / "result.json"), "quality_certified": False,
            "promotion_allowed": False,
        })
    except BaseException as error:
        if created:
            write_new(output / "FAILED.json", {
                "pid": os.getpid(), "unix": time.time(), "protocol_sha256": protocol_sha,
                "type": type(error).__name__, "error": str(error),
                "primary_traceback": primary_traceback, "cleanup_failure": cleanup_failure,
                "quality_certified": False, "promotion_allowed": False,
            })
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
