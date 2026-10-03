"""Single-process rank4 TRAIN mechanism study and fresh endpoint diagnostic."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping


SCHEMA = "paired-source-ranking-strength-mechanism-protocol/v1"
OUTPUT = Path("/home/ubuntu/model-mesh-20260926/paired-source-ranking-strength-v1/run-v1")
PARENT_SHA256 = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
RANK1_SHA256 = "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
CODE_KEYS = {
    "launch", "study_driver", "mechanism_driver", "endpoint_stage",
    "pair_train_rank4", "rank4_training_stage", "endpoint_diagnostic",
    "coverage_study_driver", "coverage_training_stage", "coverage_pair_train",
    "pair_prepare", "pair_capture", "pilot_runtime", "capture_driver",
}
INPUT_KEYS = {
    "study_plan", "decision_contract", "coverage_completion_comparator",
    "prepared", "capture_manifest", "capture_protocol", "capture_result",
    "capture_done", "capture_exit", "capture_release", "parent_checkpoint",
    "rank1_endpoint", "rank1_stage_result", "rank1_margin_rows",
    "rank1_training_rows", "capture_verification", "coverage_queue_done",
    "coverage_global_release", "coverage_comparison_acceptance",
}
BASE_BINDINGS = {
    "plan": {
        "path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/plan-v4/plan.json",
        "sha256": "094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda",
        "bytes": 47562,
    },
    "driver": {
        "path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/code-v4/cuda_driver.py",
        "sha256": "5f5ce8e3dcf3a86b4d8e2918a4ef64014866fb10248b95b73589c0a15f13c8e7",
        "bytes": 19183,
    },
    "review": {
        "path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/plan-v4/launch-review.json",
        "sha256": "9ce2b8fa5de3345f91a756cbc4684aca84aeecf174160fadd346092e69f9c13d",
        "bytes": 4907,
    },
}


class MechanismDriverError(RuntimeError):
    """The mechanism protocol, execution, or evidence contract changed."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(record: Any) -> Path:
    if not isinstance(record, Mapping) or set(record) != {"path", "sha256", "bytes"}:
        raise MechanismDriverError("input binding shape changed")
    path = Path(str(record["path"]))
    if (
        not path.is_file() or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or file_sha256(path) != record["sha256"]
    ):
        raise MechanismDriverError(f"changed input: {path}")
    return path


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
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


def _read(record: Any) -> dict[str, Any]:
    value = json.loads(check(record).read_text())
    if not isinstance(value, dict):
        raise MechanismDriverError("bound JSON input is not an object")
    return value


def _dead(pid: Any) -> None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid < 2:
        raise MechanismDriverError("invalid completed process identity")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise MechanismDriverError("completed source process is still active")


def _validate_rank1_training(
    record: Mapping[str, Any], prepared: Mapping[str, Any]
) -> None:
    schedule = prepared.get("schedules", {}).get("broad")
    pairs = prepared.get("pairs")
    categories = {
        row.get("case_id"): row.get("category")
        for row in pairs if isinstance(row, Mapping)
    } if isinstance(pairs, list) else {}
    if (
        not isinstance(schedule, list) or len(schedule) != 116
        or len(categories) != 29 or set(schedule) != set(categories)
    ):
        raise MechanismDriverError("prepared broad schedule changed")
    rows = []
    with check(record).open() as stream:
        for line in stream:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise MechanismDriverError("rank1 training row is not an object")
            rows.append(value)
    if len(rows) != 116:
        raise MechanismDriverError("rank1 training inventory changed")
    for index, (row, case_id) in enumerate(zip(rows, schedule, strict=True), 1):
        grad_norm = row.get("pre_clip_grad_norm", row.get("grad_norm"))
        components = [
            value
            for variant in (row.get("original"), row.get("counterfactual"))
            if isinstance(variant, Mapping)
            for value in variant.values()
        ]
        if (
            row.get("step") != index or row.get("epoch") != 1 + (index - 1) // 29
            or row.get("case_id") != case_id or row.get("arm") != "broad"
            or row.get("category") != categories[case_id]
            or row.get("ranking_coefficient") != 1.0
            or row.get("ranking_margin") != 1.0
            or row.get("mapped_forward_count") != 4
            or row.get("teacher_forward_count") != 2
            or row.get("optimizer_updates") != 1
            or not isinstance(grad_norm, (int, float)) or isinstance(grad_norm, bool)
            or not math.isfinite(float(grad_norm)) or float(grad_norm) <= 1.0
            or len(components) != 16
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   or not math.isfinite(float(value)) for value in components)
        ):
            raise MechanismDriverError("rank1 schedule, clipping, or objective evidence changed")


def _validate_capture_verification(
    verification_record: Mapping[str, Any], manifest_record: Mapping[str, Any]
) -> None:
    verification = _read(verification_record)
    manifest = _read(manifest_record)
    captures = verification.get("captures")
    manifest_rows = manifest.get("captures")
    if (
        verification.get("all58hashes_verified") is not True
        or verification.get("quality_certified") is not False
        or verification.get("manifest_sha256") != manifest_record.get("sha256")
        or not isinstance(captures, list) or len(captures) != 58
        or not isinstance(manifest_rows, list) or len(manifest_rows) != 58
    ):
        raise MechanismDriverError("capture verification inventory changed")
    expected = {
        (row.get("case_id"), row.get("variant")): (
            row.get("artifact", {}).get("path"), row.get("artifact", {}).get("file_sha256"),
            row.get("artifact", {}).get("serialized_bytes"),
        )
        for row in manifest_rows if isinstance(row, Mapping)
    }
    observed = {
        (row.get("case_id"), row.get("variant")): (
            row.get("path"), row.get("sha256"), row.get("bytes"),
        )
        for row in captures if isinstance(row, Mapping)
    }
    if len(expected) != 58 or observed != expected:
        raise MechanismDriverError("capture verification differs from bound manifest")


def validate(path: Path, review_path: Path | None = None) -> dict[str, Any]:
    protocol = json.loads(path.read_text())
    if (
        not isinstance(protocol, dict) or protocol.get("schema") != SCHEMA
        or protocol.get("output") != str(OUTPUT)
        or protocol.get("arm") != "rank4" or protocol.get("updates") != 116
        or protocol.get("total_forwards") != 1160
        or protocol.get("timeout_seconds") != 1800
        or protocol.get("seed") != 20260929
        or protocol.get("no_dev_evaluation") is not True
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or set(protocol.get("code", {})) != CODE_KEYS
        or set(protocol.get("inputs", {})) != INPUT_KEYS
        or protocol.get("base") != BASE_BINDINGS
    ):
        raise MechanismDriverError("mechanism protocol scope changed")
    for group in ("code", "inputs", "base"):
        for record in protocol[group].values():
            check(record)
    active = Path(__file__).resolve()
    for key in ("study_driver", "mechanism_driver"):
        if Path(str(protocol["code"][key]["path"])).resolve() != active:
            raise MechanismDriverError("active mechanism driver alias is not bound")
    if (
        protocol["inputs"]["parent_checkpoint"]["sha256"] != PARENT_SHA256
        or protocol["inputs"]["rank1_endpoint"]["sha256"] != RANK1_SHA256
    ):
        raise MechanismDriverError("parent or rank1 endpoint changed")
    comparison = _read(protocol["inputs"]["coverage_completion_comparator"])
    if (
        comparison.get("schema") != "paired-source-coverage-development-comparison/v1"
        or comparison.get("advance_larger_development") is not False
        or comparison.get("quality_certified") is not False
        or comparison.get("promotion_allowed") is not False
    ):
        raise MechanismDriverError("coverage completion decision changed")
    acceptance = _read(protocol["inputs"]["coverage_comparison_acceptance"])
    acceptance_bindings = acceptance.get("bindings", {})
    acceptance_lifecycle = acceptance.get("lifecycle", {})
    if (
        acceptance.get("schema") != "paired-source-coverage-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_COMPLETE_FAILED_COMPARISON"
        or acceptance.get("failed_criteria") != comparison.get("failed_criteria")
        or acceptance_lifecycle.get("advance_larger_development") is not False
        or acceptance_lifecycle.get("quality_certified") is not False
        or acceptance_lifecycle.get("promotion_allowed") is not False
        or acceptance_bindings.get("saved_comparison", {}).get("sha256")
        != protocol["inputs"]["coverage_completion_comparator"]["sha256"]
        or acceptance_bindings.get("queue_done", {}).get("sha256")
        != protocol["inputs"]["coverage_queue_done"]["sha256"]
        or acceptance_bindings.get("evaluation_queue_release", {}).get("sha256")
        != protocol["inputs"]["coverage_global_release"]["sha256"]
    ):
        raise MechanismDriverError("independent failed-comparison acceptance changed")
    contract = _read(protocol["inputs"]["decision_contract"])
    prepared = _read(protocol["inputs"]["prepared"])
    capture_manifest = _read(protocol["inputs"]["capture_manifest"])
    inventory = contract.get("inventory", {})
    optimizer = contract.get("optimizer", {})
    sources = contract.get("source_bindings", {})
    clipping = contract.get("baseline_clipping_context", {})
    if (
        contract.get("schema") != "paired-source-ranking-strength-mechanism-decision/v1"
        or contract.get("defined_before_rank4_execution") is not True
        or contract.get("dev_evaluation_allowed") is not False
        or contract.get("heldout_evaluation_allowed") is not False
        or inventory.get("training_updates") != 116
        or inventory.get("training_forward_calls") != 812
        or inventory.get("total_forward_calls") != 1160
        or inventory.get("new_captures") != 0
        or optimizer != {
            "epsilon": 1e-6, "foreach": False, "fresh_state": True,
            "gradient_clip_norm": 1.0, "learning_rate": 3e-5,
            "name": "AdamW", "weight_decay": 0.01,
        }
        or clipping.get("pre_clip_norm_observation_count") != 116
        or clipping.get("pre_clip_norm_above_clip_count") != 116
        or sources.get("parent_sha256") != PARENT_SHA256
        or sources.get("rank1_endpoint_sha256") != RANK1_SHA256
        or sources.get("prepared_file_sha256") != protocol["inputs"]["prepared"]["sha256"]
        or sources.get("capture_manifest_file_sha256")
        != protocol["inputs"]["capture_manifest"]["sha256"]
        or sources.get("prepared_internal_sha256") != prepared.get("prepared_sha256")
        or sources.get("capture_manifest_internal_sha256")
        != capture_manifest.get("manifest_sha256")
    ):
        raise MechanismDriverError("mechanism decision contract changed")
    _validate_rank1_training(protocol["inputs"]["rank1_training_rows"], prepared)
    _validate_capture_verification(
        protocol["inputs"]["capture_verification"],
        protocol["inputs"]["capture_manifest"],
    )
    queue = _read(protocol["inputs"]["coverage_queue_done"])
    global_release = _read(protocol["inputs"]["coverage_global_release"])
    completed = queue.get("completed")
    absent = global_release.get("owned_pids_absent")
    lock = global_release.get("persistent_lock", {})
    if (
        queue.get("schema") != "paired-source-coverage-evaluation-queue-done/v1"
        or queue.get("quality_certified") is not False
        or queue.get("promotion_allowed") is not False
        or not isinstance(completed, list) or len(completed) != 2
        or [row.get("arm") for row in completed] != ["broad", "repetition"]
        or any(row.get("strict_zero_cleanup") is not True for row in completed)
        or global_release.get("schema") != "paired-source-coverage-global-release/v1"
        or global_release.get("gpu_lane_released") is not True
        or global_release.get("quality_certified") is not False
        or global_release.get("queue_done") != protocol["inputs"]["coverage_queue_done"]
        or not isinstance(absent, list) or queue.get("pid") not in absent
        or lock != {
            "acquired_after_evaluation": True, "device": 64769, "inode": 19190451,
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "unlinked": False,
        }
    ):
        raise MechanismDriverError("coverage queue completion or GPU release changed")
    for pid in absent:
        _dead(pid)
    done = _read(protocol["inputs"]["capture_done"])
    exited = _read(protocol["inputs"]["capture_exit"])
    release = _read(protocol["inputs"]["capture_release"])
    result = _read(protocol["inputs"]["capture_result"])
    capture_protocol = _read(protocol["inputs"]["capture_protocol"])
    if (
        done.get("pid") != exited.get("pid") or exited.get("returncode") != 0
        or exited.get("driver_running") is not False
        or done.get("result_sha256") != protocol["inputs"]["capture_result"]["sha256"]
        or result.get("manifest") != protocol["inputs"]["capture_manifest"]
        or done.get("protocol_sha256") != protocol["inputs"]["capture_protocol"]["sha256"]
        or release.get("gpu_lane_released") is not True
        or release.get("source_pid") != done.get("pid")
        or capture_protocol.get("inputs", {}).get("prepared")
        != protocol["inputs"]["prepared"]
    ):
        raise MechanismDriverError("capture completion lineage changed")
    _dead(done["pid"])
    if review_path is not None:
        review = json.loads(review_path.read_text())
        if (
            review.get("verdict") != "APPROVE_TRAINING_EXECUTION"
            or review.get("protocol_sha256") != file_sha256(path)
            or review.get("quality_certified") is not False
        ):
            raise MechanismDriverError("mechanism review differs from protocol")
    return protocol


def _record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": file_sha256(path), "bytes": path.stat().st_size}


def execute(
    protocol: dict[str, Any],
    plan: dict[str, Any],
    original: Any,
    device: Any,
    boundary: Any,
    output: Path,
) -> dict[str, Any]:
    device.configure_torch(plan)
    import torch

    torch.set_num_threads(8)
    torch.manual_seed(20260929)
    core = original.load_frozen_core(plan)
    original.load_bound_helpers(plan)
    load("runtime_stages", Path(plan["bindings"]["runtime_stages.py"]["path"]))
    names = (
        "pair_prepare", "pair_capture", "coverage_pair_train", "coverage_training_stage",
        "pair_train_rank4", "rank4_training_stage", "endpoint_diagnostic", "endpoint_stage",
    )
    for name in names:
        key = name
        load(name, check(protocol["code"][key]))
    core.update({
        "pair_train": sys.modules["coverage_pair_train"],
        "pair_capture": sys.modules["pair_capture"],
        "runtime_cache": sys.modules["runtime_cache"],
    })
    pilot = load("mechanism_pilot_runtime", check(protocol["code"]["pilot_runtime"]))
    prepared = sys.modules["pair_prepare"].validate_prepared(
        check(protocol["inputs"]["prepared"]), verify_bindings=False
    )
    runtime_plan = json.loads(json.dumps(plan))
    runtime_plan["bindings"]["checkpoint"] = protocol["inputs"]["parent_checkpoint"]
    runtime_plan["bindings"]["protocol"] = protocol["protocol_binding"]
    runtime_plan["training_allowed"] = True
    runtime_plan["paired_source_training"] = {
        "arm": "rank4", "updates": 116,
        "protocol_sha256": protocol["protocol_sha256"],
        "prepared_sha256": prepared["prepared_sha256"],
    }
    runtime_plan.pop("plan_sha256", None)
    runtime_plan["plan_sha256"] = hashlib.sha256(json.dumps(
        runtime_plan, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    boundary.write(output / "runtime-plan.json", runtime_plan)
    training = output / "training"
    diagnostic = output / "diagnostic"
    training.mkdir(exist_ok=False)
    rank4_result = sys.modules["rank4_training_stage"].run_training_stage(
        training, runtime_plan, core, device, pilot, prepared,
        check(protocol["inputs"]["capture_manifest"]),
        check(protocol["inputs"]["parent_checkpoint"]),
        coverage_stage=sys.modules["coverage_training_stage"],
        rank4_train=sys.modules["pair_train_rank4"],
        canonical_sha256=sys.modules["pair_capture"].canonical_sha256,
    )
    boundary.write(training / "rank4-stage-result.json", rank4_result)
    rank4_checkpoint = training / "endpoint.pt"
    diagnostic.mkdir(exist_ok=False)
    endpoints = {
        "rank1": {
            "checkpoint": protocol["inputs"]["rank1_endpoint"],
            "result": protocol["inputs"]["rank1_stage_result"],
        },
        "rank4": {
            "checkpoint": _record(rank4_checkpoint),
            "result": _record(training / "rank4-stage-result.json"),
        },
    }
    diagnostic_result = sys.modules["endpoint_stage"].run_endpoint_stage(
        diagnostic, runtime_plan, core, device, pilot, prepared,
        check(protocol["inputs"]["capture_manifest"]), endpoints,
        protocol["inputs"]["rank1_margin_rows"],
        coverage_stage=sys.modules["coverage_training_stage"],
        endpoint_diagnostic=sys.modules["endpoint_diagnostic"],
    )
    boundary.write(diagnostic / "endpoint-stage-result.json", diagnostic_result)
    gc.collect()
    return {
        "schema": "paired-source-ranking-strength-mechanism-result/v1",
        "arm": "rank4", "updates": 116, "training_forwards": 812,
        "diagnostic_forwards": 348, "total_forwards": 1160,
        "training": rank4_result, "diagnostic": diagnostic_result,
        "rank4_checkpoint": _record(rank4_checkpoint),
        "rank1_checkpoint": dict(protocol["inputs"]["rank1_endpoint"]),
        "no_dev_evaluation": True, "quality_certified": False,
        "promotion_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol = validate(args.protocol, args.review)
    boundary = load("mechanism_boundary", check(protocol["code"]["capture_driver"]))
    _base, plan, original, device = boundary.context(protocol)
    if args.validate_only:
        print(json.dumps({
            "protocol_sha256": file_sha256(args.protocol), "gpu_started": False,
            "torch_imported": "torch" in sys.modules, "arm": "rank4",
        }))
        return
    if args.review is None:
        parser.error("--review required for execution")
    protocol["protocol_sha256"] = file_sha256(args.protocol)
    protocol["protocol_binding"] = _record(args.protocol)
    output = Path(protocol["output"])
    lock = original._acquire_lock(plan)
    created = False
    try:
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        boundary.write(output / "RUN.json", {
            "pid": os.getpid(), "unix": time.time(), "arm": "rank4",
            "protocol_sha256": protocol["protocol_sha256"], "admission": admission,
        })
        result = execute(protocol, plan, original, device, boundary, output)
        boundary.write(output / "result.json", result)
        boundary.write(output / "DONE.json", {
            "pid": os.getpid(), "unix": time.time(),
            "result_sha256": file_sha256(output / "result.json"),
            "protocol_sha256": protocol["protocol_sha256"],
            "quality_certified": False, "promotion_allowed": False,
        })
    except BaseException as error:
        if created:
            boundary.write(output / "FAILED.json", {
                "pid": os.getpid(), "unix": time.time(),
                "error_type": type(error).__name__, "error": str(error),
            })
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
