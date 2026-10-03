"""Evaluation-only continuation for the frozen Phi-to-Granite retry-v3 endpoints."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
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


SCHEMA = "phi-granite-natural-evaluation-retry-protocol/v2"
RESULT_SCHEMA = "phi-granite-natural-evaluation-retry-result/v2"
SOURCE_PROTOCOL_SHA256 = "947255dac3ad5fbb9eed0d5b20a54a962b4a4143b247da20143535ade9a02817"
FAILURE_RECEIPT_SHA256 = "5c881825c813afd46cee23378b9f1557a625a8bc5e6cadfc449fe0f05488a5ee"
TRAINING_ACCEPTANCE_SHA256 = "d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50"
CHECKPOINTS = {
    "0": (616_454_265, "cf15c7d6d4f0ecae448a57efa9c999efadd5fb9fa1f86b3cf22374728776bc24"),
    "128": (616_454_265, "ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff"),
}
BARRIER = ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"]
LABELS = (("parent", 0), ("endpoint", 128))
OUTPUT_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/"
    "retry-v3/evaluation-retry-v2/attempt-v1/h100"
)


class EvaluationRetryError(RuntimeError):
    """Raised when frozen evaluation-only evidence changes."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def check(record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise EvaluationRetryError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise EvaluationRetryError(f"bound file changed: {path}")
    return path


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(stream: Any, value: Any) -> None:
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _json(record: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(check(record).read_text())
    if not isinstance(value, dict):
        raise EvaluationRetryError("bound JSON must be an object")
    return value


def validate(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any], Any]:
    if sha(path) != expected_sha256:
        raise EvaluationRetryError("evaluation protocol changed")
    protocol = json.loads(path.read_text())
    required = {
        "schema", "seed", "timeout_seconds", "worker_id", "source_alias",
        "target_alias", "case_count", "validation_cases", "scored_tokens",
        "evaluation_labels", "parity", "post_case_lifetime_barrier", "cuda", "lock",
        "runtime_versions", "output_root", "code", "comparator", "source_protocol",
        "source_driver", "source_failure_receipt", "source_training_acceptance",
        "superseded_evaluation_v1",
        "source_run_artifacts",
        "manifest", "data", "training_authorized", "capture_authorized",
        "initialization_authorized", "cohort_exposed", "decision_authorized",
        "quality_certified", "promotion_allowed",
    }
    if (
        not isinstance(protocol, dict)
        or set(protocol) != required
        or protocol.get("schema") != SCHEMA
        or protocol.get("seed") != 2026100103
        or protocol.get("timeout_seconds") != 600
        or protocol.get("worker_id") != "h100"
        or protocol.get("source_alias") != "phi3"
        or protocol.get("target_alias") != "granite"
        or protocol.get("case_count") != 160
        or protocol.get("validation_cases") != 32
        or protocol.get("scored_tokens") != 64
        or protocol.get("evaluation_labels") != ["parent", "endpoint"]
        or protocol.get("parity") != {
            "exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5
        }
        or protocol.get("post_case_lifetime_barrier")
        != {"sequence": BARRIER, "every_cases": 1, "memory_evidence": True}
        or protocol.get("output_root") != str(OUTPUT_ROOT)
        or protocol.get("training_authorized") is not False
        or protocol.get("capture_authorized") is not False
        or protocol.get("initialization_authorized") is not False
        or protocol.get("cohort_exposed") is not True
        or protocol.get("decision_authorized") is not False
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or set(protocol.get("code", {})) != {"driver"}
    ):
        raise EvaluationRetryError("evaluation-only contract changed")
    if check(protocol["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationRetryError("executing driver differs from binding")
    source_protocol_path = check(protocol["source_protocol"])
    if protocol["source_protocol"]["sha256"] != SOURCE_PROTOCOL_SHA256:
        raise EvaluationRetryError("source protocol identity changed")
    source_driver_path = check(protocol["source_driver"])
    if protocol["source_failure_receipt"]["sha256"] != FAILURE_RECEIPT_SHA256:
        raise EvaluationRetryError("failure receipt identity changed")
    failure = _json(protocol["source_failure_receipt"])
    if (
        failure.get("training_complete") is not True
        or failure.get("updates_preserved") != 128
        or failure.get("cohort_exposed") is not True
        or failure.get("parent_evaluation_rows") != 21
        or failure.get("endpoint_evaluation_rows") != 0
        or failure.get("quality_certified") is not False
        or failure.get("checkpoints") != protocol["source_run_artifacts"]["checkpoints"]
    ):
        raise EvaluationRetryError("failed source-run closure changed")
    if protocol["source_training_acceptance"]["sha256"] != TRAINING_ACCEPTANCE_SHA256:
        raise EvaluationRetryError("training acceptance identity changed")
    acceptance = _json(protocol["source_training_acceptance"])
    if (
        acceptance.get("schema")
        != "phi-granite-natural-pilot-training-artifacts-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "PASS_TRAINING_ARTIFACTS_WITH_EVALUATION_RESOURCE_FAILURE"
        or acceptance.get("training_complete") is not True
        or acceptance.get("evaluation_complete") is not False
        or acceptance.get("evaluation_recovery", {}).get("eligible") is not True
        or acceptance.get("scope", {}).get("training_artifacts_validated") is not True
        or acceptance.get("scope", {}).get("evaluation_artifacts_validated") is not False
        or acceptance.get("quality_certified") is not False
        or acceptance.get("qualification_allowed") is not False
        or acceptance.get("promotion_allowed") is not False
    ):
        raise EvaluationRetryError("independent training acceptance changed")
    accepted_checkpoints = acceptance.get("checkpoints", {})
    for step in CHECKPOINTS:
        actual = protocol["source_run_artifacts"]["checkpoints"][step]
        if accepted_checkpoints.get(step) != {
            "bytes": actual["bytes"], "sha256": actual["sha256"]
        }:
            raise EvaluationRetryError("accepted checkpoint identity changed")
    superseded = protocol["superseded_evaluation_v1"]
    if (
        set(superseded) != {
            "protocol_sha256", "archive_sha256", "launch_rejection", "reason"
        }
        or superseded.get("reason") != "MISSING_REQUIRED_ORIGINAL_PARITY_MAPPING"
        or superseded.get("protocol_sha256")
        != "7926fc51a663c410c4488d2eaa9d3c2f943d399603bbdd25acb6215e9c6bf21e"
        or superseded.get("archive_sha256")
        != "6cf65dc547886f129edcd8dca3cb5e3041eb6c7c8bb9b71300a6ed52c372b557"
    ):
        raise EvaluationRetryError("superseded evaluation-v1 identity changed")
    rejection = _json(superseded["launch_rejection"])
    if (
        rejection.get("schema")
        != "phi-granite-natural-evaluation-retry-independent-launch-rejection/v1"
        or rejection.get("verdict") != "REQUEST_CHANGES"
        or rejection.get("gpu_launched") is not False
        or rejection.get("execution_authorized") is not False
        or rejection.get("bindings", {}).get("protocol", {}).get("sha256")
        != superseded["protocol_sha256"]
        or rejection.get("bindings", {}).get("archive", {}).get("sha256")
        != superseded["archive_sha256"]
        or {item.get("id") for item in rejection.get("findings", [])}
        != {
            "missing_frozen_measurement_parity_contract",
            "partial_runtime_construction_skips_strict_cleanup",
            "comparison_does_not_bind_published_protocol_hash",
        }
    ):
        raise EvaluationRetryError("superseded evaluation-v1 rejection changed")
    source_code = source_driver_path.parent
    sys.path.insert(0, str(source_code))
    spec = importlib.util.spec_from_file_location("frozen_retry_v3_driver", source_driver_path)
    if spec is None or spec.loader is None:
        raise EvaluationRetryError("cannot load frozen retry-v3 driver")
    source_driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source_driver)
    original, payload = source_driver.validate(source_protocol_path, SOURCE_PROTOCOL_SHA256)
    if original["data"] != protocol["data"] or original["manifest"] != protocol["manifest"]:
        raise EvaluationRetryError("source protocol data or manifest changed")
    if original["cuda"] != protocol["cuda"] or original["lock"] != protocol["lock"]:
        raise EvaluationRetryError("source resource contract changed")
    for record in (
        protocol["comparator"], protocol["manifest"], protocol["data"],
        *protocol["source_run_artifacts"]["bindings"].values(),
        *protocol["source_run_artifacts"]["checkpoints"].values(),
    ):
        check(record)
    for step, (size, digest) in CHECKPOINTS.items():
        record = protocol["source_run_artifacts"]["checkpoints"][step]
        if (record["bytes"], record["sha256"]) != (size, digest):
            raise EvaluationRetryError("physical checkpoint identity changed")
    return protocol, payload, source_driver


def lifetime_barrier(torch: Any) -> tuple[dict[str, int], dict[str, int]]:
    before = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    return before, after


def measure_one(base: Any, runtime: Any, case: Any, protocol: Any, payload: Any,
                captures: Any, adapters: Any, torch: Any) -> dict[str, Any]:
    with torch.no_grad():
        return base.measure_case(runtime, case, protocol, payload, captures, adapters, torch)


def load_runtime(roster: Any, torch: Any, transformers: Any, rendering: Any,
                 manifest: Any, state: dict[str, Any]) -> Any:
    state["torch"] = torch
    runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, "granite", "cuda:0")
    state["runtime"] = runtime
    return runtime


def evaluate_label(label: str, step: int, runtime: Any, protocol: Any, payload: Any,
                   manifest: Any, captures: Any, report: Any, solver: Any,
                   source_driver: Any, output: Path, torch: Any, progress: Any) -> dict[str, Any]:
    import base_driver as base
    import resource_guard as guard
    import roster_runtime as roster
    import transfer_controls as controls
    from mesh_adapter import PositionAwareAdapter

    root = output / label
    root.mkdir()
    checkpoint = protocol["source_run_artifacts"]["checkpoints"][str(step)]
    candidate = source_driver.load_endpoint(
        checkpoint, step, source_driver.validate(check(protocol["source_protocol"]), SOURCE_PROTOCOL_SHA256)[0],
        manifest, report, solver, torch,
    )
    untrained, metadata = controls.build_untrained_control(candidate, PositionAwareAdapter, torch)
    adapters = (candidate, untrained)
    before_manifest = [roster.parameter_manifest(torch, value) for value in adapters]
    write(root / "adapter-before.json", before_manifest)
    write(root / "default-weight-control.json", metadata)
    cases = [case for case in payload["cases"] if case["id"] in payload["validation_ids"]]
    if len(cases) != 32:
        raise EvaluationRetryError("DEV inventory changed")
    with (root / "measurements.jsonl").open("x") as rows, (
        root / "memory-observations.jsonl"
    ).open("x") as memory:
        for index, case in enumerate(cases, 1):
            row = measure_one(base, runtime, case, protocol, payload, captures, adapters, torch)
            row["endpoint"] = label
            row["checkpoint_sha256"] = checkpoint["sha256"]
            append(rows, row)
            del row
            before, after = lifetime_barrier(torch)
            resources = guard.resources(protocol, admission=False)
            observation = {
                "label": label, "case_index": index, "case_id": case["id"],
                "prefix_tokens": case["render_checks"]["granite"]["prefix_tokens"],
                "before_barrier": before, "after_barrier": after,
                "resources_after_barrier": resources,
                "barrier": BARRIER,
            }
            append(memory, observation)
            append(progress, {"stage": label, "completed": index, "total": 32,
                              "resources": resources, "unix": time.time()})
    after_manifest = [roster.parameter_manifest(torch, value) for value in adapters]
    write(root / "adapter-after.json", after_manifest)
    if before_manifest != after_manifest:
        raise EvaluationRetryError("evaluation changed frozen adapters")
    del adapters, candidate, untrained
    lifetime_barrier(torch)
    return {
        "rows": 32,
        "checkpoint": checkpoint,
        "measurements": binding(root / "measurements.jsonl"),
        "memory_observations": binding(root / "memory-observations.jsonl"),
    }


def _execute_body(protocol: dict[str, Any], payload: dict[str, Any], source_driver: Any,
                  output: Path, state: dict[str, Any]) -> dict[str, Any]:
    import mesh_rendering as rendering
    import resource_guard as guard
    import roster_runtime as roster
    import torch
    import transformers  # pyright: ignore[reportMissingImports]

    guard.ROOT = Path(protocol["output_root"])
    admission = guard.resources(protocol, admission=True)
    write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(),
          "protocol_sha256": sha(Path(protocol["protocol_path"])), "admission": admission})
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
    torch.cuda.set_per_process_memory_fraction(protocol["cuda"]["allocator_limit_bytes"] / total, 0)
    torch.manual_seed(protocol["seed"])
    manifest = _json(protocol["manifest"])
    artifacts = protocol["source_run_artifacts"]
    captures = _json(artifacts["bindings"]["captures"])
    report = _json(artifacts["bindings"]["initialization_report"])
    solver = _json(artifacts["bindings"]["solver_validation"])
    if set(captures) != {case["id"] for case in payload["cases"]}:
        raise EvaluationRetryError("source capture inventory changed")
    runtime = load_runtime(roster, torch, transformers, rendering, manifest, state)
    state["runtime"] = runtime
    before_model = roster.parameter_manifest(torch, runtime.model)
    write(output / "parameter-before.json", before_model)
    with (output / "progress.jsonl").open("x") as progress:
        results = {
            label: evaluate_label(label, step, runtime, protocol, payload, manifest,
                                  captures, report, solver, source_driver, output,
                                  torch, progress)
            for label, step in LABELS
        }
    after_model = roster.parameter_manifest(torch, runtime.model)
    write(output / "parameter-after.json", after_model)
    if before_model != after_model:
        raise EvaluationRetryError("frozen Granite model changed")
    for case_id in [case["id"] for case in payload["cases"]]:
        check(captures[case_id]["file"])
    for record in (
        protocol["source_protocol"], protocol["source_driver"],
        protocol["source_failure_receipt"], protocol["source_training_acceptance"],
        protocol["superseded_evaluation_v1"]["launch_rejection"],
        protocol["manifest"], protocol["data"], protocol["comparator"],
        *artifacts["bindings"].values(), *artifacts["checkpoints"].values(),
    ):
        check(record)
    return {
        "schema": RESULT_SCHEMA, "source_execution_failed": True,
        "source_training_reused": True, "training_performed": False,
        "capture_performed": False, "initialization_performed": False,
        "cohort_exposed": True, "decision_authorized": False,
        "results": results, "model_manifest_sha256": before_model["manifest_sha256"],
        "quality_certified": False, "qualification_allowed": False,
        "promotion_allowed": False,
    }


def execute(protocol: dict[str, Any], payload: dict[str, Any], source_driver: Any,
            output: Path) -> dict[str, Any]:
    import base_driver as base

    state: dict[str, Any] = {"torch": None, "runtime": None}
    primary: BaseException | None = None
    result: dict[str, Any] | None = None
    try:
        result = _execute_body(protocol, payload, source_driver, output, state)
    except BaseException as error:
        primary = error
        traceback.clear_frames(error.__traceback__)
    cleanup_error: BaseException | None = None
    if state["torch"] is not None:
        try:
            base.cleanup(state["torch"], state["runtime"], output / "cleanup.json")
        except BaseException as error:
            cleanup_error = error
    if primary is not None:
        if cleanup_error is not None:
            write(
                output / "cleanup-error.json",
                {"type": type(cleanup_error).__name__, "error": str(cleanup_error)},
            )
            raise primary from cleanup_error
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
    if result is None:
        raise EvaluationRetryError("evaluation returned no result")
    return result

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload, source_driver = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({"validated": True, "gpu_started": False,
                          "protocol_sha256": args.protocol_sha256}))
        return
    os.environ.update({"CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
                       "USE_TF": "0", "USE_FLAX": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                       "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise EvaluationRetryError("persistent lock replaced")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    created = False
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def timeout_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError("evaluation-only continuation exceeded 600 seconds")

    try:
        output.mkdir(exist_ok=False)
        created = True
        protocol["protocol_path"] = str(args.protocol)
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, protocol["timeout_seconds"])
        result = execute(protocol, payload, source_driver, output)
        result["protocol_sha256"] = args.protocol_sha256
        write(output / "result.json", result)
        write(output / "WORK-COMPLETE.json", {
            "pid": os.getpid(), "unix": time.time(), "result_sha256": sha(output / "result.json"),
            "protocol_sha256": args.protocol_sha256, "quality_certified": False,
            "qualification_allowed": False, "promotion_allowed": False,
        })
    except BaseException as error:
        if created:
            write(output / "FAILED.json", {"type": type(error).__name__, "error": str(error),
                  "traceback": traceback.format_exc(), "quality_certified": False})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
