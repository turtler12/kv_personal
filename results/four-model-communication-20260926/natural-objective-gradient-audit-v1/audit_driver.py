"""Frozen TRAIN-only, no-update Qwen-to-Phi objective-gradient audit."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time
import traceback
from typing import Any


SCHEMA = "natural-objective-gradient-audit-protocol/v1"
RESULT_SCHEMA = "natural-objective-gradient-audit-result/v1"
PARENT_SHA = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
ENDPOINT_SHA = "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"
DIMENSIONS = {"source_layers": 36, "source_width": 2048, "target_layers": 32,
              "target_width": 6144, "rank": 256, "residual_rank": 64}
ARMS = ["native_cached", "mapped_correct_source", "physical_source_zero",
        "shuffled_source", "frozen_untrained_mapper"]
CODE_FILES = {
    "driver": "audit_driver.py", "launch": "transfer_launch.py",
    "base_driver": "base_driver.py", "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py", "controls": "transfer_controls.py",
    "prepare": "prepare_data.py", "gradient_core": "gradient_core.py",
    "roster_runtime": "roster_runtime.py", "resource_guard": "resource_guard.py",
    "mesh_adapter": "mesh_adapter.py", "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py", "comparator": "compare_audit.py",
}


class StageTimeoutError(TimeoutError):
    """A declared source or recipient stage exceeded its wall-time bound."""


@contextmanager
def stage_deadline(seconds: int, label: str) -> Any:
    if (isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0
            or not isinstance(label, str) or not label):
        raise ValueError("stage deadline contract changed")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("an unrelated real-time alarm is already active")
    previous = signal.getsignal(signal.SIGALRM)

    def expired(_signum: int, _frame: Any) -> None:
        raise StageTimeoutError(f"{label} stage exceeded {seconds} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record["path"])
    if (set(record) != {"path", "bytes", "sha256"} or not path.is_absolute()
            or not path.is_file() or path.is_symlink() or path.stat().st_size != record["bytes"]
            or sha(path) != record["sha256"]):
        raise ValueError(f"file binding changed: {path}")
    return path


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected:
        raise ValueError("protocol changed")
    protocol = json.loads(path.read_text())
    if (protocol.get("schema") != SCHEMA or protocol.get("worker_id") != "gh200"
            or protocol.get("seed") != 2026100104 or protocol.get("case_count") != 32
            or protocol.get("train_cases") != 32 or protocol.get("dev_cases") != 0
            or protocol.get("scored_tokens") != 64 or protocol.get("timeout_seconds") != 1800
            or protocol.get("stage_timeout_seconds") != {"source": 600, "recipient": 1200}
            or protocol.get("training_authorized") is not False
            or protocol.get("optimizer_authorized") is not False
            or protocol.get("updates") != 0
            or protocol.get("checkpoint_labels") != ["parent", "endpoint"]
            or protocol.get("arms") != ARMS
            or protocol.get("dimensions") != DIMENSIONS
            or protocol.get("objective") != {"ce": 1.0, "kl_native_to_mapped": 1.0,
                                               "normalized_prefix_cache_mse": 0.02}
            or protocol.get("decision_rules") != {
                "analytic_equal_ce_kl_optimum_mean_kl_gate": 0.02,
                "required_buckets": ["approximately-256", "approximately-512"],
                "classification_if_both_bucket_means_strictly_above_gate":
                    "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH",
                "classification_otherwise":
                    "OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT"}
            or protocol.get("gradient_interpretation")
            != "descriptive_pre_optimizer_transmission_only"
            or protocol.get("quality_certified") is not False
            or protocol.get("promotion_allowed") is not False
            or protocol.get("checkpoints", {}).get("parent", {}).get("sha256") != PARENT_SHA
            or protocol.get("checkpoints", {}).get("parent", {}).get("bytes") != 392225205
            or protocol.get("checkpoints", {}).get("endpoint", {}).get("sha256") != ENDPOINT_SHA
            or protocol.get("checkpoints", {}).get("endpoint", {}).get("bytes") != 392225017
            or set(protocol.get("code", {})) != set(CODE_FILES)):
        raise ValueError("frozen audit contract changed")
    here = Path(__file__).resolve().parent
    for key, name in CODE_FILES.items():
        if check(protocol["code"][key]).resolve() != here / name:
            raise ValueError("bound dependency differs from sibling")
    for record in [protocol["manifest"], protocol["data"], protocol["plan"],
                   protocol["design_review"],
                   protocol["scale_comparison"], *protocol["checkpoints"].values()]:
        check(record)
    import resource_guard as guard
    if (protocol["cuda"] != {"device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "protected_pid": 25085, **guard.LIMITS}
            or protocol["runtime_versions"] != guard.VERSIONS
            or {key: importlib.metadata.version(key) for key in guard.VERSIONS} != guard.VERSIONS):
        raise ValueError("runtime or resource contract changed")
    scale = json.loads(check(protocol["scale_comparison"]).read_text())
    if (scale.get("decision", {}).get("classification")
            != "2048_UNIQUE_SCHEDULE_NOT_SUPPORTED"
            or scale.get("quality_certified") is not False):
        raise ValueError("scale prerequisite is not a valid negative")
    import prepare_data
    payload = json.loads(check(protocol["data"]).read_text())
    prepare_data.validate_payload(payload)
    return protocol, payload


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_adapter(
    record: dict[str, Any], label: str, manifest: dict[str, Any], torch: Any,
) -> Any:
    from mesh_adapter import PositionAwareAdapter
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH
    saved = torch.load(check(record), map_location="cpu", weights_only=True)
    expected_step = 4608 if label == "parent" else 2048
    if (saved.get("schema") != "mesh-directed-adapter/v2"
            or saved.get("step") != expected_step or saved.get("dimensions") != DIMENSIONS
            or saved.get("position_feature_schema") != POSITION_FEATURE_SCHEMA
            or saved.get("position_feature_width") != POSITION_FEATURE_WIDTH
            or saved.get("provenance", {}).get("source_identity")
            != manifest["models"]["qwen3"]["identity"]
            or saved.get("provenance", {}).get("target_identity")
            != manifest["models"]["phi3"]["identity"]
            or (label == "endpoint" and (
                saved.get("pilot_update") != 2048
                or saved.get("parent_checkpoint_sha256") != PARENT_SHA
                or saved.get("quality_certified") is not False
                or saved.get("promotion_allowed") is not False))):
        raise ValueError(f"{label} checkpoint lineage changed")
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    adapter.eval().requires_grad_(True)
    if any(not bool(torch.isfinite(value).all()) for value in adapter.state_dict().values()
           if value.is_floating_point()):
        raise ValueError(f"{label} adapter is nonfinite")
    return adapter


def verify_source_files(
    captures: dict[str, Any], payload: dict[str, Any], destination: Path,
) -> dict[str, Any]:
    if set(captures) != set(payload["case_ids"]):
        raise ValueError("source capture inventory changed before final rehash")
    records: dict[str, Any] = {}
    for case_id in payload["case_ids"]:
        record = captures[case_id].get("file")
        path = check(record)
        observed = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        if observed != record:
            raise ValueError("source capture changed before final rehash")
        records[case_id] = observed
    write(destination, {"case_ids": payload["case_ids"], "files": records,
                        "source_files_unchanged": True})
    return {"rows": len(records), "receipt": {
        "path": str(destination), "bytes": destination.stat().st_size,
        "sha256": sha(destination)}}


def recipient(
    protocol: dict[str, Any], payload: dict[str, Any], manifest: dict[str, Any],
    captures: dict[str, Any], output: Path, torch: Any, transformers: Any, monitor: Any,
) -> None:
    import base_driver as base
    import gradient_core  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering
    import resource_guard as guard
    import roster_runtime as roster
    import transfer_controls as controls
    from mesh_adapter import PositionAwareAdapter
    root = output / "recipient"
    root.mkdir()
    runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, "phi3", "cuda:0")
    model_before = roster.parameter_manifest(torch, runtime.model)
    write(root / "parameter-before.json", model_before)
    results: dict[str, Any] = {}
    try:
        for label in protocol["checkpoint_labels"]:
            destination = root / label
            destination.mkdir()
            adapter = load_adapter(protocol["checkpoints"][label], label, manifest, torch)
            untrained, metadata = controls.build_untrained_control(
                adapter, PositionAwareAdapter, torch
            )
            adapters = (adapter, untrained)
            before = [roster.parameter_manifest(torch, value) for value in adapters]
            write(destination / "adapter-before.json", before)
            write(destination / "default-weight-control.json", metadata)
            rows_path = destination / "measurements.jsonl"
            with rows_path.open("x") as stream:
                for index, case in enumerate(payload["cases"]):
                    with torch.no_grad():
                        preservation = base.measure_case(
                            runtime, case, protocol, payload, captures, adapters, torch
                        )
                    capture = captures[case["id"]]
                    saved = torch.load(check(capture["file"]), weights_only=True, map_location="cpu")
                    if (saved.get("case_id") != case["id"]
                            or saved.get("article_sha256") != case["article_sha256"]):
                        raise ValueError("audit source identity changed")
                    rendered = base.checked_render(runtime, case, rendering)
                    source = saved["source"].to("cuda:0").detach()
                    plan = rendering.alignment_plan(
                        saved["source_geometry"], rendered["geometry"], device="cuda:0"
                    )
                    audit = gradient_core.audit_case(
                        runtime, adapter, source, plan, rendered, torch,
                        case_id=case["id"], prefix_bucket=case["prefix_bucket"]
                    )
                    row = {"case_id": case["id"], "article_sha256": case["article_sha256"],
                           "prefix_bucket": case["prefix_bucket"], "checkpoint_label": label,
                           "checkpoint_sha256": protocol["checkpoints"][label]["sha256"],
                           "preservation": preservation, "gradient_audit": audit,
                           "optimizer_constructed": False, "optimizer_updates": 0,
                           "quality_certified": False, "promotion_allowed": False}
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    del audit, preservation, source, plan, rendered, saved
                    gc.collect()
                    torch.cuda.empty_cache()
                    monitor({"stage": label, "completed": index + 1, "total": 32})
            after = [roster.parameter_manifest(torch, value) for value in adapters]
            write(destination / "adapter-after.json", after)
            if before != after:
                raise ValueError(f"{label} audit changed a frozen adapter")
            results[label] = {"rows": 32, "checkpoint": protocol["checkpoints"][label],
                              "measurements": guard.binding(rows_path),
                              "candidate_manifest_sha256": before[0]["manifest_sha256"]}
            adapters = None
            del adapter, untrained
            gc.collect()
        base.frozen_after(torch, runtime, model_before, root / "parameter-after.json")
        source_files_after = verify_source_files(
            captures, payload, root / "source-files-after.json"
        )
        write(root / "result.json", {"models_frozen": True, "adapters_frozen": True,
              "source_files_unchanged": True, "source_files_after": source_files_after,
              "updates": 0, "results": results,
              "quality_certified": False, "promotion_allowed": False})
    except BaseException as error:
        write(root / "stage-error.json", {"error": str(error),
              "traceback": traceback.format_exc()})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        gc.collect()
        base.cleanup(torch, runtime, root / "cleanup.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": args.protocol_sha256,
                          "cpu_validation_passed": True, "gpu_started": False}))
        return
    import resource_guard as guard
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise ValueError("persistent lock changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    guard.ROOT = Path(protocol["output_root"])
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
        import torch
        import transformers  # pyright: ignore[reportMissingImports]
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
        torch.manual_seed(protocol["seed"])
        write(output / "runtime-controls.json", {"torch": torch.__version__,
              "cuda": getattr(getattr(torch, "version", None), "cuda", None),
              "deterministic": True, "tf32": False,
              "optimizer_constructed": False, "optimizer_updates": 0})
        manifest = json.loads(check(protocol["manifest"]).read_text())
        with (output / "resource-observations.jsonl").open("x") as stream:
            def monitor(progress: dict[str, Any]) -> None:
                stream.write(json.dumps({"unix": time.time(), "progress": progress,
                    "resources": guard.resources(protocol, admission=False)}, sort_keys=True) + "\n")
                stream.flush()
                print(json.dumps(progress), flush=True)
            import base_driver as base
            with stage_deadline(protocol["stage_timeout_seconds"]["source"], "source"):
                captures = base.capture_sources(
                    protocol, payload, manifest, output, torch, transformers, monitor
                )
            with stage_deadline(protocol["stage_timeout_seconds"]["recipient"], "recipient"):
                recipient(
                    protocol, payload, manifest, captures, output, torch, transformers, monitor
                )
        result = {"schema": RESULT_SCHEMA, "source_captures": 32,
                  "audit_cases_per_checkpoint": 32, "checkpoints": 2, "updates": 0,
                  "protocol_sha256": args.protocol_sha256,
                  "quality_certified": False, "promotion_allowed": False}
        write(output / "result.json", result)
        write(output / "WORK-COMPLETE.json", {"unix": time.time(), "pid": os.getpid(),
              "result_sha256": sha(output / "result.json"),
              "protocol_sha256": args.protocol_sha256,
              "quality_certified": False, "promotion_allowed": False})
    except BaseException as error:
        if created and not (output / "FAILED.json").exists():
            write(output / "FAILED.json", {"unix": time.time(), "error": str(error),
                  "traceback": traceback.format_exc(), "quality_certified": False})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
