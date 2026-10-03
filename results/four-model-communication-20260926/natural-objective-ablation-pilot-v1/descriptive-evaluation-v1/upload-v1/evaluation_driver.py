"""Evaluation-only completion of the exposed objective-ablation DEV cohort."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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

SCHEMA = "natural-objective-ablation-descriptive-evaluation-protocol/v1"
RESULT_SCHEMA = "natural-objective-ablation-descriptive-evaluation-result/v1"
ORIGINAL_PROTOCOL_SHA256 = "42825802ad9bf54b7319ec4c20f4f7f478a624997f15ecabbf2201e669760a48"
CANDIDATES = ("starting_checkpoint", "unchanged_objective", "kl_cache_ablation")
ARMS = ("native_cached", "mapped_correct_source", "physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
CHECKPOINTS = {
    "starting_checkpoint": (392225017, "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"),
    "unchanged_objective": (392225017, "5843ccaf3dc9dec77960d483b014619070c8e37524a59e961e18a195862b7f84"),
    "kl_cache_ablation": (392225017, "db9b3839ea1d494dee23c7ca31bd08041f86cb058fdb275141543d579b55c524"),
}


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
    if (not path.is_absolute() or not path.is_file() or path.is_symlink()
            or path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]):
        raise ValueError(f"bound file changed: {path}")
    return path


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def deadline(seconds: int) -> Any:
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("timeout changed")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("unrelated alarm is active")
    previous = signal.getsignal(signal.SIGALRM)

    def expired(_signum: int, _frame: Any) -> None:
        raise TimeoutError("descriptive evaluation timed out")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


def validate(path: Path, expected_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected_sha:
        raise ValueError("protocol changed")
    protocol = json.loads(path.read_text())
    required = {"schema", "seed", "case_count", "scored_tokens", "candidates", "arms",
        "timeout_seconds", "parity", "cuda", "lock", "runtime_versions", "output_root",
        "code", "original_protocol", "original_driver", "data", "manifest", "captures",
        "checkpoints", "endpoints_frozen", "source_parameter_before", "source_parameter_after",
        "failure_acceptance", "cohort_exposed", "training_authorized", "descriptive_only",
        "qualification_allowed", "quality_certified", "promotion_allowed"}
    if (not isinstance(protocol, dict) or set(protocol) != required
            or protocol.get("schema") != SCHEMA or protocol.get("seed") != 2026100105
            or protocol.get("case_count") != 64 or protocol.get("scored_tokens") != 64
            or protocol.get("candidates") != list(CANDIDATES)
            or protocol.get("arms") != list(ARMS) or protocol.get("timeout_seconds") != 1800
            or protocol.get("parity") != {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
            or protocol.get("cohort_exposed") is not True
            or protocol.get("training_authorized") is not False
            or protocol.get("descriptive_only") is not True
            or protocol.get("qualification_allowed") is not False
            or protocol.get("quality_certified") is not False
            or protocol.get("promotion_allowed") is not False
            or set(protocol.get("code", {})) != {"driver", "descriptive_base", "comparator"}):
        raise ValueError("descriptive evaluation contract changed")
    for record in [*protocol["code"].values(), protocol["original_protocol"],
                   protocol["original_driver"], protocol["data"], protocol["manifest"],
                   protocol["captures"], *protocol["checkpoints"].values(),
                   protocol["endpoints_frozen"], protocol["source_parameter_before"],
                   protocol["source_parameter_after"], protocol["failure_acceptance"]]:
        check(record)
    if check(protocol["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise ValueError("executing driver is not bound")
    if protocol["original_protocol"]["sha256"] != ORIGINAL_PROTOCOL_SHA256:
        raise ValueError("original protocol changed")
    original = json.loads(check(protocol["original_protocol"]).read_text())
    if (protocol["original_driver"] != original["code"]["driver"]
            or protocol["data"] != original["data"] or protocol["manifest"] != original["manifest"]
            or protocol["cuda"] != original["cuda"] or protocol["lock"] != original["lock"]
            or protocol["runtime_versions"] != original["runtime_versions"]
            or protocol["parity"] != original["parity"]):
        raise ValueError("frozen original closure changed")
    for label, (size, digest) in CHECKPOINTS.items():
        record = protocol["checkpoints"].get(label)
        if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
                or record.get("bytes") != size or record.get("sha256") != digest):
            raise ValueError(f"{label} checkpoint changed")
    endpoints = json.loads(check(protocol["endpoints_frozen"]).read_text())
    if (endpoints.get("dev_outcomes_observed") is not False
            or endpoints.get("starting_checkpoint") != protocol["checkpoints"]["starting_checkpoint"]
            or endpoints.get("endpoints") != {label: protocol["checkpoints"][label] for label in CANDIDATES[1:]}
            or endpoints.get("quality_certified") is not False):
        raise ValueError("endpoint freeze barrier changed")
    if json.loads(check(protocol["source_parameter_before"]).read_text()) != json.loads(
            check(protocol["source_parameter_after"]).read_text()):
        raise ValueError("original source model was not frozen")
    acceptance = json.loads(check(protocol["failure_acceptance"]).read_text())
    if (acceptance.get("verdict") != "PASS_TRAINING_ARTIFACTS_WITH_EVALUATION_RUNTIME_FAILURE"
            or acceptance.get("quality_certified") is not False
            or acceptance.get("promotion_allowed") is not False):
        raise ValueError("original failed execution acceptance changed")
    original_code = check(protocol["original_driver"]).parent
    sys.path.insert(0, str(original_code))
    frozen = load_module("frozen_ablation_driver", check(protocol["original_driver"]))
    frozen_protocol, payload = frozen.validate(check(protocol["original_protocol"]), ORIGINAL_PROTOCOL_SHA256)
    if frozen_protocol["data"] != protocol["data"]:
        raise ValueError("payload binding changed")
    validation = [case for case in payload["cases"] if case["study_split"] == "validation"]
    if len(validation) != 64 or payload["cases"][512:] != validation:
        raise ValueError("fixed DEV cohort changed")
    captures = json.loads(check(protocol["captures"]).read_text())
    if set(captures) != {case["id"] for case in payload["cases"]} or len(captures) != 576:
        raise ValueError("source capture inventory changed")
    return protocol, payload


def _measure(protocol: dict[str, Any], payload: dict[str, Any], output: Path, monitor: Any,
             runtime: Any, model_before: dict[str, Any], frozen: Any, descriptive: Any,
             torch: Any, roster: Any, controls: Any, adapter_module: Any,
             manifest: dict[str, Any], captures: dict[str, Any]) -> dict[str, Any]:
    validation = payload["cases"][512:]
    results: dict[str, Any] = {}
    parity_failures: dict[str, list[str]] = {}
    for candidate_index, label in enumerate(CANDIDATES):
        destination = output / "evaluation" / label
        destination.mkdir(parents=True)
        adapter = frozen.load_candidate(protocol["checkpoints"][label], label,
                                          json.loads(check(protocol["original_protocol"]).read_text()),
                                          manifest, torch)
        untrained, metadata = controls.build_untrained_control(
            adapter, adapter_module.PositionAwareAdapter, torch)
        adapters = (adapter, untrained)
        before = [roster.parameter_manifest(torch, item) for item in adapters]
        write(destination / "adapter-before.json", before)
        write(destination / "default-weight-control.json", metadata)
        failures: list[str] = []
        rows_path = destination / "measurements.jsonl"
        with rows_path.open("x") as stream:
            for index, case in enumerate(validation):
                with torch.no_grad():
                    row = descriptive.measure_case(
                        runtime, case, protocol, payload, captures, adapters, torch)
                parity = row["arms"]["native_cached"]["parity"]
                if parity["passed"] is not True:
                    failures.append(case["id"])
                row.update({"candidate": label,
                            "checkpoint_sha256": protocol["checkpoints"][label]["sha256"],
                            "optimizer_updates": 0, "descriptive_only": True,
                            "qualification_allowed": False, "quality_certified": False,
                            "promotion_allowed": False})
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                monitor({"stage": "evaluation", "candidate": label,
                         "completed": index + 1, "total": 64})
        after = [roster.parameter_manifest(torch, item) for item in adapters]
        write(destination / "adapter-after.json", after)
        if before != after:
            raise ValueError("evaluation changed frozen adapters")
        parity_failures[label] = failures
        results[label] = {"rows": 64, "checkpoint": protocol["checkpoints"][label],
            "measurements": binding(rows_path), "candidate_manifest_sha256": before[0]["manifest_sha256"],
            "original_strict_parity_gate_passed": not failures,
            "original_strict_parity_failure_case_ids": failures}
        adapters = None
        adapter = untrained = None
        gc.collect()
        torch.cuda.empty_cache()
        monitor({"stage": "candidate_complete", "candidate": label,
                 "completed": candidate_index + 1, "total": 3})
    model_after = roster.parameter_manifest(torch, runtime.model)
    write(output / "model-after.json", model_after)
    if model_before != model_after:
        raise ValueError("frozen Phi model changed")
    # Re-hash all 576 existing captures; no capture is regenerated or relabeled.
    for case_id, record in captures.items():
        if binding(check(record["file"])) != record["file"]:
            raise ValueError(f"source capture changed: {case_id}")
    return {"results": results, "original_strict_parity_gate_passed": not any(parity_failures.values()),
            "parity_failures": parity_failures, "source_captures_verified": 576,
            "model_manifest_sha256": model_before["manifest_sha256"]}


def execute(protocol: dict[str, Any], payload: dict[str, Any], output: Path, monitor: Any) -> dict[str, Any]:
    frozen = sys.modules["frozen_ablation_driver"]
    descriptive = load_module("descriptive_base", check(protocol["code"]["descriptive_base"]))
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    rendering = importlib.import_module("mesh_rendering")
    roster = importlib.import_module("roster_runtime")
    controls = importlib.import_module("transfer_controls")
    adapter_module = importlib.import_module("mesh_adapter")
    manifest = json.loads(check(protocol["manifest"]).read_text())
    captures = json.loads(check(protocol["captures"]).read_text())
    runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, "phi3", "cuda:0")
    model_before = roster.parameter_manifest(torch, runtime.model)
    write(output / "model-before.json", model_before)
    measured: dict[str, Any] | None = None
    primary: tuple[BaseException, Any] | None = None
    try:
        measured = _measure(protocol, payload, output, monitor, runtime, model_before, frozen,
                            descriptive, torch, roster, controls, adapter_module, manifest, captures)
    except BaseException as error:
        primary = (error, error.__traceback__)
        traceback.clear_frames(error.__traceback__)
    finally:
        gc.collect()
        cleanup_error: BaseException | None = None
        try:
            cleanup = roster._final_cleanup(torch, runtime)
            write(output / "cleanup.json", cleanup)
            if not cleanup["strict_zero"]:
                raise ValueError("strict-zero cleanup failed")
        except BaseException as error:
            cleanup_error = error
    if primary is not None:
        error, error_traceback = primary
        if cleanup_error is not None:
            write(output / "cleanup-error.json", {"type": type(cleanup_error).__name__,
                  "error": str(cleanup_error)})
        raise error.with_traceback(error_traceback)
    if cleanup_error is not None:
        raise cleanup_error
    if measured is None:
        raise RuntimeError("descriptive evaluation produced no result")
    return measured


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({"validated": True, "gpu_started": False,
                          "protocol_sha256": args.protocol_sha256}))
        return 0
    guard = importlib.import_module("resource_guard")
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise ValueError("persistent lock changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    setattr(guard, "ROOT", Path(protocol["output_root"]))
    created = False
    try:
        admission = guard.resources(protocol, admission=True)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(),
              "protocol_sha256": args.protocol_sha256, "admission": admission})
        os.environ.update({"CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "USE_TF": "0", "USE_FLAX": "0",
            "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
        torch = importlib.import_module("torch")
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
        with (output / "resource-observations.jsonl").open("x") as resource_stream:
            def monitor(progress: dict[str, Any]) -> None:
                resource_stream.write(json.dumps({"unix": time.time(), "progress": progress,
                    "resources": guard.resources(protocol, admission=False)}, sort_keys=True) + "\n")
                resource_stream.flush()
            with deadline(protocol["timeout_seconds"]):
                measured = execute(protocol, payload, output, monitor)
        result = {"schema": RESULT_SCHEMA, **measured, "cases_per_candidate": 64,
            "candidates": list(CANDIDATES), "cohort_exposed": True,
            "descriptive_only": True, "qualification_allowed": False,
            "training_performed": False, "quality_certified": False, "promotion_allowed": False,
            "protocol_sha256": args.protocol_sha256}
        write(output / "result.json", result)
        write(output / "WORK-COMPLETE.json", {"result": binding(output / "result.json"),
            "protocol_sha256": args.protocol_sha256, "strict_zero_cleanup": True,
            "descriptive_only": True, "qualification_allowed": False,
            "quality_certified": False, "promotion_allowed": False})
    except BaseException as error:
        if created and not (output / "FAILED.json").exists():
            write(output / "FAILED.json", {"error": str(error), "type": type(error).__name__,
                  "traceback": traceback.format_exc(), "quality_certified": False})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
