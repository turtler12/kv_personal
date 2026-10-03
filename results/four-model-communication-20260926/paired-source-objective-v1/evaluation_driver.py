"""One-checkpoint CUDA evaluation over the frozen counterfactual DEV bundle."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping


SCHEMA = "paired-source-evaluation-protocol/v1"
ROOT = Path("/home/ubuntu/model-mesh-20260926/paired-source-objective-v1")
SOURCE_MANIFEST = Path(
    "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/"
    "cuda-v4/source/sources/manifest.json"
)
BASE_PLAN_SHA256 = "094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda"
CAPTURE_PLAN_SHA256 = "a40275d148cc6b275260c31ae0e1b23c9fa53076639ed460eb1814908d711367"
PARENT_SHA256 = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
ARMS = ("parent", "control", "sensitivity")
RESOURCE_LIMITS = {
    "minimum_free_bytes": 64 << 30,
    "allocator_limit_bytes": 52 << 30,
    "observed_process_ceiling_bytes": 60 << 30,
    "disk_bytes": 30 << 30,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def check(record: Any, label: str) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "sha256", "bytes"}:
        raise ValueError(f"invalid binding: {label}")
    path = Path(record["path"])
    if (
        not path.is_absolute()
        or not path.is_file()
        or isinstance(record["bytes"], bool)
        or not isinstance(record["bytes"], int)
        or path.stat().st_size != record["bytes"]
        or file_sha256(path) != record["sha256"]
    ):
        raise ValueError(f"bound input changed: {label}")
    return path


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()


def dead(pid: Any, label: str) -> None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 2:
        raise ValueError(f"invalid {label} process identity")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise ValueError(f"{label} process is still active")


def _validate_source(inputs: Mapping[str, Any]) -> dict[str, Any]:
    manifest_path = check(inputs.get("source_manifest"), "source manifest")
    done = read(check(inputs.get("source_done"), "source DONE"))
    result = read(check(inputs.get("source_result"), "source result"))
    exited = read(check(inputs.get("source_exit"), "source exit"))
    release = read(check(inputs.get("source_release"), "source release"))
    if (
        manifest_path.resolve() != SOURCE_MANIFEST.resolve()
        or done != {**exited, "result_sha256": done.get("result_sha256")}
        or done.get("result_sha256") != canonical_sha256(result)
        or exited.get("schema") != "counterfactual-logit-stage-exit/v1"
        or exited.get("stage") != "source"
        or exited.get("exit_code") != 0
        or exited.get("plan_sha256") != CAPTURE_PLAN_SHA256
        or result.get("case_count") != 32
        or result.get("capture_count") != 64
        or result.get("manifest") != str(SOURCE_MANIFEST)
        or result.get("manifest_sha256") != inputs["source_manifest"]["sha256"]
        or result.get("driver", {}).get("stage") != "source"
        or result.get("driver", {}).get("pid") != exited.get("pid")
        or result.get("driver", {}).get("plan_sha256") != CAPTURE_PLAN_SHA256
        or release.get("gpu_lane_released") is not True
        or release.get("exit_code") != 0
        or release.get("completed_rows") != 384
        or release.get("completed_cases") != 32
        or release.get("source_only_and_source_zero_controls_preserved") is not True
        or release.get("native_parity_passed") is not True
        or release.get("quality_certified") is not False
        or release.get("promotion_allowed") is not False
    ):
        raise ValueError("original source completion or release changed")
    dead(exited.get("pid"), "source")
    return result


def _validate_endpoint(arm: str, inputs: Mapping[str, Any]) -> dict[str, Any] | None:
    if arm == "parent":
        forbidden = {name for name in inputs if name.startswith("endpoint_") or name == "training_protocol"}
        if forbidden:
            raise ValueError("parent evaluation must not claim endpoint evidence")
        return None
    done = read(check(inputs.get("endpoint_done"), "endpoint DONE"))
    result_path = check(inputs.get("endpoint_result"), "endpoint result")
    result = read(result_path)
    exited = read(check(inputs.get("endpoint_exit"), "endpoint exit"))
    release = read(check(inputs.get("endpoint_release"), "endpoint release"))
    training_protocol = check(inputs.get("training_protocol"), "training protocol")
    checkpoint = result.get("checkpoint")
    adapter = result.get("adapter")
    if (
        done.get("pid") != exited.get("pid")
        or done.get("result_sha256") != inputs["endpoint_result"]["sha256"]
        or done.get("protocol_sha256") != inputs["training_protocol"]["sha256"]
        or exited.get("protocol_sha256") != done.get("protocol_sha256")
        or exited.get("returncode") != 0
        or exited.get("driver_running") is not False
        or exited.get("error") is not None
        or release.get("gpu_lane_released") is not True
        or release.get("pid") != done.get("pid")
        or release.get("protocol_sha256") != done.get("protocol_sha256")
        or release.get("result_sha256") != inputs["endpoint_result"]["sha256"]
        or release.get("checkpoint_sha256") != inputs["checkpoint"]["sha256"]
        or result.get("schema") != "paired-source-training-stage-result/v1"
        or result.get("arm") != arm
        or result.get("training_protocol_sha256") != inputs["training_protocol"]["sha256"]
        or result.get("source_identity") != SOURCE_IDENTITY
        or result.get("target_identity") != TARGET_IDENTITY
        or result.get("updates") != 64
        or result.get("epochs") != 4
        or result.get("case_count") != 16
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or not isinstance(checkpoint, dict)
        or checkpoint.get("sha256") != inputs["checkpoint"]["sha256"]
        or checkpoint.get("bytes") != inputs["checkpoint"]["bytes"]
        or Path(str(checkpoint.get("path", ""))).resolve()
        != Path(inputs["checkpoint"]["path"]).resolve()
        or checkpoint.get("step") != 64
        or checkpoint.get("source_identity") != SOURCE_IDENTITY
        or checkpoint.get("target_identity") != TARGET_IDENTITY
        or not isinstance(adapter, dict)
        or adapter.get("dtype") != "torch.float32"
        or adapter.get("device") != "cuda:0"
        or adapter.get("finite") is not True
        or adapter.get("state_manifest") != checkpoint.get("state_manifest")
    ):
        raise ValueError("endpoint completion, checkpoint, or release changed")
    if read(training_protocol).get("arm") != arm:
        raise ValueError("training protocol arm changed")
    dead(done.get("pid"), "endpoint")
    return result


def validate(path: Path, review_path: Path | None = None) -> dict[str, Any]:
    protocol = read(path)
    arm = protocol.get("arm")
    if (
        protocol.get("schema") != SCHEMA
        or arm not in ARMS
        or protocol.get("case_count") != 32
        or protocol.get("variants_per_case") != 2
        or protocol.get("evaluation_arms") != 6
        or protocol.get("expected_rows") != 384
        or protocol.get("timeout_seconds") != 8100
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("training_allowed") is not False
        or protocol.get("resource_limits") != RESOURCE_LIMITS
        or protocol.get("output") != str(ROOT / f"evaluate-{arm}-v2")
    ):
        raise ValueError("evaluation scope changed")
    code = protocol.get("code")
    if not isinstance(code, dict) or set(code) != {
        "evaluation_driver", "pair_evaluate", "capture_driver", "launch"
    }:
        raise ValueError("evaluation code closure changed")
    for name, record in code.items():
        check(record, name)
    if Path(code["evaluation_driver"]["path"]).resolve() != Path(__file__).resolve():
        raise ValueError("active evaluation driver is not bound")
    base = protocol.get("base")
    if not isinstance(base, dict) or set(base) != {"driver", "plan", "review"}:
        raise ValueError("CUDA base context changed")
    for name, record in base.items():
        check(record, f"base {name}")
    if base["plan"]["sha256"] != BASE_PLAN_SHA256:
        raise ValueError("CUDA base plan changed")
    inputs = protocol.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("evaluation inputs missing")
    checkpoint_path = check(inputs.get("checkpoint"), "checkpoint")
    _validate_source(inputs)
    endpoint = _validate_endpoint(str(arm), inputs)
    expectation = protocol.get("checkpoint_expectation")
    if not isinstance(expectation, dict):
        raise ValueError("checkpoint expectation missing")
    if arm == "parent":
        if (
            inputs["checkpoint"]["sha256"] != PARENT_SHA256
            or expectation != {
                "arm": "parent", "step": 4608,
                "source_identity": SOURCE_IDENTITY, "target_identity": TARGET_IDENTITY,
            }
        ):
            raise ValueError("parent checkpoint expectation changed")
    elif endpoint is None or expectation != {
        "arm": arm,
        "step": 64,
        "source_identity": SOURCE_IDENTITY,
        "target_identity": TARGET_IDENTITY,
        "parent_checkpoint_sha256": PARENT_SHA256,
        "training_protocol_sha256": endpoint["training_protocol_sha256"],
        "training_plan_sha256": endpoint["plan_sha256"],
        "prepared_sha256": endpoint["prepared_sha256"],
        "capture_manifest_sha256": endpoint["capture_manifest_sha256"],
    }:
        raise ValueError("endpoint checkpoint expectation changed")
    if checkpoint_path.stat().st_size != inputs["checkpoint"]["bytes"]:
        raise ValueError("checkpoint size changed")
    if review_path is not None:
        review = read(review_path)
        if (
            review.get("verdict") != "APPROVE_EVALUATION_EXECUTION"
            or review.get("protocol_sha256") != file_sha256(path)
            or review.get("quality_certified") is not False
        ):
            raise ValueError("evaluation review differs from protocol")
    return protocol


def evaluation_plan(
    capture_plan: Mapping[str, Any], protocol: Mapping[str, Any], protocol_binding: dict[str, Any]
) -> dict[str, Any]:
    plan = json.loads(json.dumps(capture_plan))
    plan["bindings"]["checkpoint"] = protocol["inputs"]["checkpoint"]
    plan["bindings"]["protocol"] = protocol_binding
    if protocol["arm"] != "parent":
        plan["bindings"]["endpoint_stage_result"] = protocol["inputs"]["endpoint_result"]
    else:
        plan["bindings"].pop("endpoint_stage_result", None)
    plan["checkpoint_expectation"] = protocol["checkpoint_expectation"]
    plan["training_allowed"] = False
    plan["paired_source_evaluation"] = {
        "arm": protocol["arm"],
        "protocol_sha256": protocol_binding["sha256"],
        "capture_plan_sha256": capture_plan["plan_sha256"],
        "recomputed_arms": 6,
        "expected_rows": 384,
    }
    plan.pop("plan_sha256", None)
    plan["plan_sha256"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return plan


def validate_base_context(plan: Mapping[str, Any]) -> None:
    cuda = plan.get("cuda")
    if (
        plan.get("plan_sha256") != CAPTURE_PLAN_SHA256
        or not isinstance(cuda, dict)
        or any(cuda.get(name) != value for name, value in RESOURCE_LIMITS.items())
    ):
        raise ValueError("inherited CUDA plan or resource limits changed")


def execute(
    protocol: dict[str, Any], capture_plan: dict[str, Any], original: Any,
    device: Any, boundary: Any, base: Any, output: Path,
) -> dict[str, Any]:
    device.configure_torch(capture_plan)
    import torch

    torch.set_num_threads(8)
    torch.manual_seed(20260926)
    helpers = original.load_bound_helpers(capture_plan)
    core = original.load_frozen_core(capture_plan)
    original._load_bound_modules(("runtime_stages",), capture_plan["bindings"])
    plan_api = base._plan_api()
    bundle = plan_api.read_bundle(capture_plan, helpers["scorer"])
    evaluator = boundary.load("pair_evaluate", check(protocol["code"]["pair_evaluate"], "pair evaluator"))
    current = protocol["protocol_binding"]
    plan = evaluation_plan(capture_plan, protocol, current)
    boundary.write(output / "evaluation-plan.json", plan)
    step = 4608 if protocol["arm"] == "parent" else 64
    result = evaluator.evaluate(
        output, plan, capture_plan, core, device,
        check(protocol["inputs"]["source_manifest"], "source manifest"), bundle,
        check(protocol["inputs"]["checkpoint"], "checkpoint"), step, protocol["arm"],
    )
    if result.get("physical_rows") != 384:
        raise ValueError("evaluation row inventory incomplete")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol = validate(args.protocol, args.review)
    capture = importlib.util.spec_from_file_location(
        "paired_evaluation_boundary", check(protocol["code"]["capture_driver"], "capture driver")
    )
    if capture is None or capture.loader is None:
        raise ImportError("capture driver")
    boundary_module = importlib.util.module_from_spec(capture)
    sys.modules["paired_evaluation_boundary"] = boundary_module
    capture.loader.exec_module(boundary_module)
    base, capture_plan, original, device = boundary_module.context(protocol)
    validate_base_context(capture_plan)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": file_sha256(args.protocol), "arm": protocol["arm"],
                          "torch_imported": "torch" in sys.modules, "gpu_started": False}))
        return
    if args.review is None:
        parser.error("--review required for execution")
    protocol["protocol_binding"] = {
        "path": str(args.protocol.resolve()), "bytes": args.protocol.stat().st_size,
        "sha256": file_sha256(args.protocol),
    }
    output = Path(protocol["output"])
    lock = original._acquire_lock(capture_plan)
    created = False
    try:
        admission = device.admission(capture_plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        boundary_module.write(output / "RUN.json", {
            "pid": os.getpid(), "unix": time.time(), "arm": protocol["arm"],
            "protocol_sha256": protocol["protocol_binding"]["sha256"], "admission": admission,
        })
        result = execute(protocol, capture_plan, original, device, boundary_module, base, output)
        boundary_module.write(output / "result.json", result)
        boundary_module.write(output / "DONE.json", {
            "pid": os.getpid(), "unix": time.time(), "arm": protocol["arm"],
            "protocol_sha256": protocol["protocol_binding"]["sha256"],
            "result_sha256": file_sha256(output / "result.json"),
            "quality_certified": False, "promotion_allowed": False,
        })
    except BaseException as error:
        if created:
            boundary_module.write(output / "FAILED.json", {
                "pid": os.getpid(), "unix": time.time(), "arm": protocol["arm"],
                "error_type": type(error).__name__, "error": str(error),
            })
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
