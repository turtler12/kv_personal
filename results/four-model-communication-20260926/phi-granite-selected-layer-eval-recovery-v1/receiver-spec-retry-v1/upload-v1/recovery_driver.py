"""Evaluation-only recovery for frozen Phi-to-Granite selected-layer endpoints."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time
import traceback
from typing import Any, Mapping, NoReturn


SCHEMA = "phi-granite-selected-layer-eval-recovery-protocol/v1"
RESULT_SCHEMA = "phi-granite-selected-layer-eval-recovery-result/v1"
SOURCE_PROTOCOL_SHA256 = (
    "897c966857d85f10e0a8ac278258f700593d177dc953f3e81134fb577ee4b432"
)
OUTPUT_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-eval-recovery-v1-receiver-spec-retry-v1/"
    "attempt-v1/h100"
)
LABELS = ("normalized_depth", "primary_monotone")
BARRIER = ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"]
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
CODE_FILES = {
    "base_driver": "base_driver.py",
    "controls": "transfer_controls.py",
    "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py",
    "resource_guard": "resource_guard.py",
    "roster_runtime": "roster_runtime.py",
    "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "selected_layer_training": "selected_layer_training.py",
}
PROTOCOL_KEYS = {
    "schema",
    "seed",
    "timeout_seconds",
    "worker_id",
    "source_alias",
    "target_alias",
    "case_count",
    "validation_cases",
    "scored_tokens",
    "evaluation_labels",
    "evaluation_candidates",
    "evaluation_rows",
    "parity",
    "post_case_lifetime_barrier",
    "cuda",
    "lock",
    "runtime_versions",
    "output_root",
    "code",
    "postprocessor",
    "frozen_postprocessor",
    "plan",
    "original_protocol_sha256",
    "original_run_status",
    "original_protocol",
    "physical_closure",
    "original_execution",
    "manifest",
    "data",
    "native_domain_reference",
    "training_capture_index",
    "original_execution_failed",
    "original_success_synthesized",
    "source_training_reused",
    "training_performed",
    "capture_performed",
    "initialization_performed",
    "training_authorized",
    "capture_authorized",
    "initialization_authorized",
    "cohort_exposed",
    "decision_authorized",
    "decision_certified",
    *FLAGS,
}


class RecoveryError(RuntimeError):
    """Raised when the frozen recovery contract changes."""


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
        raise RecoveryError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise RecoveryError(f"bound file changed: {path}")
    return path


def load_json(record: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(check(record).read_text())
    if not isinstance(value, dict):
        raise RecoveryError("bound JSON must be an object")
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(stream: Any, value: Any) -> None:
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def nonqualifying(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def _validate_original(
    protocol: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    original = protocol["original_execution"]
    required = {
        "protocol_sha256",
        "status",
        "protocol",
        "driver",
        "run",
        "failed",
        "exit",
        "endpoints_frozen",
        "captures",
        "source_cleanup",
        "recipient_cleanup",
        "archive",
        "manifest",
        "physical_closure",
        "endpoints",
    }
    if (
        not isinstance(original, dict)
        or set(original) != required
        or original.get("protocol_sha256") != SOURCE_PROTOCOL_SHA256
        or original.get("status") != "FAILED_AFTER_TRAINING_BEFORE_DEV"
        or set(original.get("endpoints", {})) != set(LABELS)
    ):
        raise RecoveryError("original execution binding changed")
    source_protocol = load_json(original["protocol"])
    if sha(check(original["protocol"])) != SOURCE_PROTOCOL_SHA256:
        raise RecoveryError("original protocol changed")
    run = load_json(original["run"])
    failed = load_json(original["failed"])
    exit_record = load_json(original["exit"])
    frozen = load_json(original["endpoints_frozen"])
    source_cleanup = load_json(original["source_cleanup"])
    recipient_cleanup = load_json(original["recipient_cleanup"])
    closure = load_json(original["physical_closure"])
    if (
        run.get("protocol_sha256") != SOURCE_PROTOCOL_SHA256
        or not nonqualifying(run)
        or failed.get("error") != "parent must be an instance of adapter_class"
        or not nonqualifying(failed)
        or exit_record.get("returncode") != 1
        or exit_record.get("timed_out") is not False
        or exit_record.get("error") is not None
        or exit_record.get("pid") != run.get("pid")
        or not nonqualifying(exit_record)
        or frozen.get("dev_evaluation_observed") is not False
        or frozen.get("endpoints") != frozen.get("candidates")
        or set(frozen.get("endpoints", {})) != set(LABELS)
        or not nonqualifying(frozen)
        or source_cleanup.get("strict_zero") is not True
        or recipient_cleanup.get("strict_zero") is not True
    ):
        raise RecoveryError("original failed-run evidence changed")
    if (
        closure.get("schema")
        != "phi-granite-selected-layer-failed-run-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE"
        or closure.get("original_protocol_sha256") != SOURCE_PROTOCOL_SHA256
        or closure.get("source_entries_verified") != 2112
        or closure.get("source_files_rehashed") != 64
        or closure.get("reused_train_files_statted") != 2048
        or closure.get("endpoint_files_rehashed") != 2
        or closure.get("hashes_match") is not True
        or closure.get("pids_absent") is not True
        or closure.get("lock_released") is not True
        or closure.get("source_cleanup_strict_zero") is not True
        or closure.get("recipient_cleanup_strict_zero") is not True
        or not nonqualifying(closure)
    ):
        raise RecoveryError("original physical closure changed")
    endpoints: dict[str, Any] = {}
    for label in LABELS:
        records = original["endpoints"][label]
        if set(records) != {"metadata", "checkpoint"}:
            raise RecoveryError("endpoint bindings changed")
        metadata = load_json(records["metadata"])
        check(records["checkpoint"])
        if (
            metadata != frozen["endpoints"][label]
            or metadata.get("arm") != label
            or metadata.get("step") != 2048
            or metadata.get("optimizer_updates") != 2048
            or metadata.get("checkpoint") != records["checkpoint"]
            or not nonqualifying(metadata)
        ):
            raise RecoveryError("endpoint lineage changed")
        endpoints[label] = metadata
    for record in (
        original["driver"],
        original["captures"],
        original["archive"],
        original["manifest"],
    ):
        check(record)
    return source_protocol, endpoints


def validate(
    path: Path, expected_sha256: str
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    if sha(path) != expected_sha256:
        raise RecoveryError("recovery protocol changed")
    protocol = json.loads(path.read_text())
    if (
        not isinstance(protocol, dict)
        or set(protocol) != PROTOCOL_KEYS
        or protocol.get("schema") != SCHEMA
        or protocol.get("seed") != 2026100111
        or protocol.get("timeout_seconds") != 1800
        or protocol.get("worker_id") != "h100"
        or protocol.get("source_alias") != "phi3"
        or protocol.get("target_alias") != "granite"
        or protocol.get("case_count") != 2112
        or protocol.get("validation_cases") != 64
        or protocol.get("scored_tokens") != 64
        or protocol.get("evaluation_labels") != list(LABELS)
        or protocol.get("evaluation_candidates") != list(LABELS)
        or protocol.get("evaluation_rows") != 128
        or protocol.get("parity")
        != {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
        or protocol.get("post_case_lifetime_barrier")
        != {"sequence": BARRIER, "every_cases": 1, "memory_evidence": True}
        or protocol.get("output_root") != str(OUTPUT_ROOT)
        or protocol.get("original_protocol_sha256") != SOURCE_PROTOCOL_SHA256
        or protocol.get("original_run_status") != "FAILED_AFTER_TRAINING_BEFORE_DEV"
        or protocol.get("original_execution_failed") is not True
        or protocol.get("original_success_synthesized") is not False
        or protocol.get("source_training_reused") is not True
        or protocol.get("training_performed") is not False
        or protocol.get("capture_performed") is not False
        or protocol.get("initialization_performed") is not False
        or protocol.get("training_authorized") is not False
        or protocol.get("capture_authorized") is not False
        or protocol.get("initialization_authorized") is not False
        or protocol.get("cohort_exposed") is not True
        or protocol.get("decision_authorized") is not False
        or protocol.get("decision_certified") is not False
        or not nonqualifying(protocol)
        or set(protocol.get("code", {})) != {"driver", "frozen_driver", *CODE_FILES}
    ):
        raise RecoveryError("evaluation-only contract changed")
    if check(protocol["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise RecoveryError("executing recovery driver differs from binding")
    source_protocol, endpoints = _validate_original(protocol)
    if (
        protocol["original_protocol"] != protocol["original_execution"]["protocol"]
        or protocol["physical_closure"]
        != protocol["original_execution"]["physical_closure"]
        or protocol["original_protocol"]["sha256"] != SOURCE_PROTOCOL_SHA256
        or protocol["manifest"] != source_protocol["manifest"]
        or protocol["data"] != source_protocol["data"]
        or protocol["native_domain_reference"]
        != source_protocol["native_domain_reference"]
        or protocol["training_capture_index"]
        != source_protocol["training_capture_index"]
        or protocol["cuda"] != source_protocol["cuda"]
        or protocol["lock"] != source_protocol["lock"]
        or protocol["runtime_versions"] != source_protocol["runtime_versions"]
        or protocol["parity"] != source_protocol["parity"]
    ):
        raise RecoveryError("original scientific or resource contract changed")
    for key, name in CODE_FILES.items():
        if (
            check(protocol["code"][key]).resolve()
            != Path(__file__).resolve().parent / name
        ):
            raise RecoveryError("staged support code path changed")
    for record in (
        *protocol["code"].values(),
        protocol["postprocessor"],
        protocol["frozen_postprocessor"],
        protocol["plan"],
        protocol["original_protocol"],
        protocol["physical_closure"],
        protocol["manifest"],
        protocol["data"],
        protocol["native_domain_reference"],
        protocol["training_capture_index"],
    ):
        check(record)
    payload = load_json(protocol["data"])
    validation = [
        case
        for case in payload.get("cases", [])
        if case.get("study_split") == "validation"
    ]
    if (
        len(payload.get("cases", [])) != 2112
        or len(validation) != 64
        or [case.get("id") for case in validation] != payload.get("validation_ids")
    ):
        raise RecoveryError("frozen DEV cohort changed")
    source_code = check(protocol["code"]["frozen_driver"])
    spec = importlib.util.spec_from_file_location(
        "frozen_selected_layer_driver", source_code
    )
    if spec is None or spec.loader is None:
        raise RecoveryError("cannot load frozen selected-layer driver")
    source_driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source_driver)
    return protocol, payload, (source_driver, endpoints)


def lifetime_barrier(torch: Any) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    before = {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
    }
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return {
        "sequence": BARRIER,
        "before": before,
        "after": {
            "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()),
        },
        "observed_peak_allocated": int(torch.cuda.max_memory_allocated()),
        "observed_peak_reserved": int(torch.cuda.max_memory_reserved()),
    }


def evaluate_label(
    label: str,
    runtime: Any,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    source_driver: Any,
    destination: Path,
    torch: Any,
    progress: Any,
) -> dict[str, Any]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import transfer_controls as controls  # pyright: ignore[reportMissingImports]
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    destination.mkdir(parents=True, exist_ok=False)
    source_protocol = load_json(protocol["original_execution"]["protocol"])
    adapter = source_driver.load_endpoint(endpoint, label, source_protocol, torch)
    # Deliberately pass the stable base class.  mapped_adapter_class creates a new
    # nested class on every call and caused the frozen execution's pre-DEV failure.
    untrained, metadata = controls.build_untrained_control(
        adapter, PositionAwareAdapter, torch
    )
    adapters = (adapter, untrained)
    before = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-before.json", before)
    write(destination / "default-weight-control.json", metadata)
    validation = [
        case for case in payload["cases"] if case["study_split"] == "validation"
    ]
    rows_path = destination / "measurements.jsonl"
    memory_path = destination / "memory-observations.jsonl"
    with rows_path.open("x") as rows, memory_path.open("x") as memory:
        for index, case in enumerate(validation, 1):
            with torch.no_grad():
                row = base.measure_case(
                    runtime, case, protocol, payload, captures, adapters, torch
                )
            value = {
                **row,
                "candidate": label,
                "checkpoint_sha256": endpoint["checkpoint"]["sha256"],
                "optimizer_updates": 0,
                **FLAGS,
            }
            append(rows, value)
            del row, value
            barrier = lifetime_barrier(torch)
            resources = guard.resources(dict(protocol), admission=False)
            observation = {
                "candidate": label,
                "case_index": index,
                "case_id": case["id"],
                "post_case_memory_barrier": barrier,
                "resources_after_barrier": resources,
                **FLAGS,
            }
            append(memory, observation)
            append(
                progress,
                {
                    "unix": time.time(),
                    "progress": {
                        "stage": "evaluation",
                        "candidate": label,
                        "completed": index,
                        "total": 64,
                        "case_id": case["id"],
                        "post_case_memory_barrier": barrier,
                    },
                    "resources": resources,
                },
            )
    after = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-after.json", after)
    if before != after:
        raise RecoveryError("DEV evaluation changed frozen adapters")
    del adapters, adapter, untrained
    lifetime_barrier(torch)
    return {
        "rows": 64,
        "checkpoint": endpoint,
        "measurements": binding(rows_path),
        "memory_observations": binding(memory_path),
        **FLAGS,
    }


def capture_inventory(
    captures: Mapping[str, Any],
    ordered_ids: list[str],
    validation_ids: set[str],
    *,
    rehash_validation: bool,
) -> dict[str, Any]:
    if set(captures) != set(ordered_ids) or len(ordered_ids) != 2112:
        raise RecoveryError("source capture inventory changed")
    files = []
    for case_id in ordered_ids:
        row = captures[case_id]
        record = row["file"]
        if set(record) != {"path", "bytes", "sha256"}:
            raise RecoveryError("capture binding fields changed")
        path = Path(str(record["path"]))
        if (
            not path.is_absolute()
            or not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != record["bytes"]
        ):
            raise RecoveryError(f"bound capture changed: {path}")
        # The failed-run physical closure already stats all 2,048 reused TRAIN
        # captures and binds their prior full-hash evidence.  Rehash only the 64
        # DEV captures consumed by this recovery, avoiding two redundant ~446GB
        # scans inside the evaluation timeout.
        if (
            rehash_validation
            and case_id in validation_ids
            and sha(path) != record["sha256"]
        ):
            raise RecoveryError(f"bound DEV capture changed: {path}")
        files.append(
            {
                "case_id": case_id,
                "article_sha256": row["article_sha256"],
                "file": {
                    "path": str(path),
                    "bytes": row["file"]["bytes"],
                    "sha256": row["file"]["sha256"],
                },
            }
        )
    return {
        "case_ids": ordered_ids,
        "files": files,
        "source_files_unchanged": True,
        **FLAGS,
    }


def merge_captures(
    payload: Mapping[str, Any],
    reused: Mapping[str, Any],
    fresh: Mapping[str, Any],
) -> dict[str, Any]:
    training_ids = [
        case["id"] for case in payload["cases"] if case["study_split"] == "training"
    ]
    validation_ids = [
        case["id"] for case in payload["cases"] if case["study_split"] == "validation"
    ]
    if (
        len(training_ids) != 2048
        or len(validation_ids) != 64
        or set(reused) != set(training_ids)
        or set(fresh) != set(validation_ids)
        or set(reused) & set(fresh)
    ):
        raise RecoveryError("reused and fresh source capture partition changed")
    return {case_id: reused[case_id] for case_id in training_ids} | {
        case_id: fresh[case_id] for case_id in validation_ids
    }


def _execute_body(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    source_driver: Any,
    endpoints: dict[str, Any],
    output: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import selected_layer_training  # pyright: ignore[reportMissingImports]
    import torch
    import transformers  # pyright: ignore[reportMissingImports]

    guard.ROOT = Path(protocol["output_root"])
    admission = guard.resources(protocol, admission=True)
    write(
        output / "RUN.json",
        {
            "pid": os.getpid(),
            "unix": time.time(),
            "protocol_sha256": protocol["protocol_sha256"],
            "admission": admission,
            **FLAGS,
        },
    )
    state["torch"] = torch
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        protocol["cuda"]["allocator_limit_bytes"]
        / torch.cuda.get_device_properties(0).total_memory,
        0,
    )
    torch.manual_seed(protocol["seed"])
    manifest = load_json(protocol["manifest"])
    reused = load_json(protocol["training_capture_index"])
    fresh = load_json(protocol["original_execution"]["captures"])
    captures = merge_captures(payload, reused, fresh)
    ordered_ids = [case["id"] for case in payload["cases"]]
    validation_ids = {
        case["id"] for case in payload["cases"] if case["study_split"] == "validation"
    }
    source_before = capture_inventory(
        captures, ordered_ids, validation_ids, rehash_validation=False
    )
    recipient = output / "recipient"
    recipient.mkdir()
    write(recipient / "source-files-before.json", source_before)
    runtime = selected_layer_training.build_bf16_runtime(
        manifest["models"]["granite"],
        torch=torch,
        transformers=transformers,
        rendering=rendering,
        roster=roster,
    )
    state["runtime"] = runtime
    expected_model = source_driver.native_model_manifest(
        load_json(protocol["original_execution"]["protocol"])
    )
    before_model = roster.parameter_manifest(torch, runtime.model)
    if before_model != expected_model:
        raise RecoveryError("native Granite model differs from frozen execution domain")
    write(recipient / "parameter-before.json", before_model)
    with (output / "progress.jsonl").open("x") as progress:
        results = {
            label: evaluate_label(
                label,
                runtime,
                protocol,
                payload,
                captures,
                endpoints[label],
                source_driver,
                recipient / "evaluation" / label,
                torch,
                progress,
            )
            for label in LABELS
        }
    after_model = roster.parameter_manifest(torch, runtime.model)
    write(recipient / "parameter-after.json", after_model)
    if before_model != after_model:
        raise RecoveryError("native Granite model changed during recovery")
    source_after = capture_inventory(
        captures, ordered_ids, validation_ids, rehash_validation=True
    )
    write(recipient / "source-files-after.json", source_after)
    if source_before != source_after:
        raise RecoveryError("source captures changed during recovery")
    result = {
        "schema": RESULT_SCHEMA,
        "original_execution_failed": True,
        "original_success_synthesized": False,
        "source_training_reused": True,
        "training_performed": False,
        "capture_performed": False,
        "initialization_performed": False,
        "cohort_exposed": True,
        "decision_certified": False,
        "evaluation_candidates": 2,
        "evaluation_rows": 128,
        "training_endpoints": endpoints,
        "source_files_unchanged": True,
        "source_files_after": source_after,
        "models_frozen": True,
        "results": results,
        **FLAGS,
    }
    write(recipient / "result.json", result)
    return result


def execute(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    source_driver: Any,
    endpoints: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    import base_driver as base  # pyright: ignore[reportMissingImports]

    state: dict[str, Any] = {"torch": None, "runtime": None}
    primary: BaseException | None = None
    formatted: str | None = None
    result: dict[str, Any] | None = None
    try:
        result = _execute_body(
            protocol, payload, source_driver, endpoints, output, state
        )
    except BaseException as error:
        formatted = traceback.format_exc()
        primary = error.with_traceback(None)
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
    cleanup_error: BaseException | None = None
    if state["torch"] is not None:
        try:
            base.cleanup(
                state["torch"], state["runtime"], output / "recipient" / "cleanup.json"
            )
        except BaseException as error:
            cleanup_error = error
    primary_evidence_error: BaseException | None = None
    if primary is not None:
        try:
            write(
                output / "primary-error.json",
                {
                    "error_type": type(primary).__name__,
                    "error": str(primary),
                    "traceback": formatted,
                    **FLAGS,
                },
            )
        except BaseException as error:
            primary_evidence_error = error.with_traceback(None)
        if cleanup_error is not None:
            raise primary from cleanup_error
        if primary_evidence_error is not None:
            raise primary from primary_evidence_error
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
    if result is None:
        raise RecoveryError("recovery produced no result")
    return result


def fail(path: Path, error: BaseException, formatted: str) -> NoReturn:
    primary = error.with_traceback(None)
    try:
        write(
            path,
            {
                "error_type": type(primary).__name__,
                "error": str(primary),
                "traceback": formatted,
                **FLAGS,
            },
        )
    except BaseException as receipt_error:
        raise primary from receipt_error
    raise primary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload, frozen = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "protocol_sha256": args.protocol_sha256,
                    "cpu_validation_passed": True,
                    "gpu_started": False,
                },
                sort_keys=True,
            )
        )
        return 0
    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "USE_TF": "0",
            "USE_FLAX": "0",
        }
    )
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
        lock.close()
        raise RecoveryError("persistent GPU lock changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    created = False
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def expired(_signum: int, _frame: Any) -> None:
        raise TimeoutError("evaluation-only recovery exceeded 1800 seconds")

    try:
        output.mkdir(parents=True, exist_ok=False)
        created = True
        protocol["protocol_sha256"] = args.protocol_sha256
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, protocol["timeout_seconds"])
        source_driver, endpoints = frozen
        result = execute(protocol, payload, source_driver, endpoints, output)
        write(
            output / "result.json", {**result, "protocol_sha256": args.protocol_sha256}
        )
        write(
            output / "WORK-COMPLETE.json",
            {
                "pid": os.getpid(),
                "unix": time.time(),
                "protocol_sha256": args.protocol_sha256,
                "result_sha256": sha(output / "result.json"),
                "original_execution_failed": True,
                "original_success_synthesized": False,
                **FLAGS,
            },
        )
        return 0
    except BaseException as error:
        formatted = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        if created:
            fail(output / "FAILED.json", error, formatted)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
