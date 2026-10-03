"""TRAIN-only objective-fit diagnostic from the fixed Phi-to-Granite endpoint."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
import fcntl
import gc
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time
import traceback
from typing import Any
import weakref


SCHEMA = "phi-granite-training-fit-diagnostic-retry-v2-protocol/v1"
RESULT_SCHEMA = "phi-granite-training-fit-diagnostic-retry-v2-result/v1"
START_SHA = "ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff"
START_BYTES = 616454265
SOURCE_PROTOCOL_SHA = "947255dac3ad5fbb9eed0d5b20a54a962b4a4143b247da20143535ade9a02817"
TRAINING_ACCEPTANCE_SHA = "d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50"
EVALUATION_ACCEPTANCE_SHA = "13a341749330fbe7a444bd60770014b6c95f45235173eed618448b7e467837e0"
EVALUATION_COMPARISON_SHA = "c5bda842db672ffa15e88fcb7d263a1523eb69f47ae7d10f0c48dbbfa50d57f6"
ATTEMPT1_PROTOCOL_SHA = "3e3680b043a02f7a9ebcc5185efdc47f12f6997fe97382f54685cd68dd3820ce"
ATTEMPT1_FAILURE_SHA = "daa2090c0772a015e14208e8547e549a21ad2df69edc5840cd0ab5c7e5349530"
ATTEMPT1_FAILURE_ACCEPTANCE_SHA = "d775fa907ff4d7abefb175f12cb6569f403cf57bb2fb48dd778d337d18993fba"
ARMS = ("ce_kl_cache", "kl_cache", "pure_kl")
CANDIDATES = ("starting_checkpoint", *ARMS)
MEASUREMENT_ARMS = ("native_cached", "mapped_correct_source", "physical_source_zero",
                    "shuffled_source", "frozen_untrained_mapper")
CODE_FILES = {
    "driver": "pilot_driver.py",
    "base_driver": "base_driver.py", "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py", "controls": "transfer_controls.py",
    "prepare": "prepare_data.py", "training": "train_core.py",
    "comparator": "compare_fit.py",
    "objective_switch": "objective_switch.py", "roster_runtime": "roster_runtime.py",
    "resource_guard": "resource_guard.py", "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py", "mesh_rendering": "mesh_rendering.py",
    "checkpoint_source_driver": "checkpoint_source_driver.py",
    "initializer": "fresh_adapter_init.py",
}
DIMENSIONS = {"source_layers": 32, "source_width": 6144, "target_layers": 40,
              "target_width": 2048, "rank": 256, "residual_rank": 64}


class StageTimeoutError(TimeoutError):
    """A prospective execution stage exceeded its wall-time bound."""


@contextmanager
def stage_deadline(seconds: int, label: str) -> Any:
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("stage deadline changed")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("unrelated real-time alarm is active")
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
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record["path"])
    if (set(record) != {"path", "bytes", "sha256"} or not path.is_absolute()
            or not path.is_file() or path.is_symlink() or path.stat().st_size != record["bytes"]
            or sha(path) != record["sha256"]):
        raise ValueError(f"file binding changed: {path}")
    return path


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def lifetime_barrier(torch: Any) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    before = {"allocated": int(torch.cuda.memory_allocated()),
              "reserved": int(torch.cuda.memory_reserved())}
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = {"allocated": int(torch.cuda.memory_allocated()),
             "reserved": int(torch.cuda.memory_reserved())}
    return {"sequence": ["gc.collect", "cuda.synchronize", "cuda.empty_cache",
                         "cuda.synchronize"], "before": before, "after": after,
            "observed_peak_allocated": int(torch.cuda.max_memory_allocated()),
            "observed_peak_reserved": int(torch.cuda.max_memory_reserved())}


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected:
        raise ValueError("protocol changed")
    protocol = json.loads(path.read_text())
    import objective_switch
    required = {"attention", "case_count",
        "checkpoint_steps", "code", "comparison_baselines", "cuda", "data", "dev_cases",
        "dimensions", "endpoint_step", "evaluation_before_endpoints_frozen",
        "evaluation_candidates", "evaluation_case_ids_sha256", "fit_criterion_per_bucket",
        "fit_diagnostic_only", "interpretation", "lock", "manifest", "measurement_arms",
        "objectives", "operator_timeout_seconds", "optimizer", "output_root", "parity", "plan",
        "attempt1_protocol", "attempt1_failure_completion", "attempt1_failure_acceptance",
        "retry_amendment",
        "promotion_allowed", "qualification_allowed", "quality_certified", "route_qualified",
        "runtime_versions", "schema", "scored_tokens", "seed", "source_alias",
        "source_checkpoint_protocol", "source_evaluation_acceptance",
        "source_evaluation_comparison", "source_initialization_report",
        "source_solver_validation", "source_training_acceptance",
        "source_load_dtype", "stage_timeout_seconds", "starting_checkpoint", "target_alias",
        "target_execution_dtype", "target_load_dtype", "timeout_seconds", "train_cases",
        "training_arms", "training_authorized", "training_only", "training_schedule_sha256",
        "updates_per_arm", "worker_id"}
    if (not isinstance(protocol, dict) or set(protocol) != required
            or protocol.get("schema") != SCHEMA or protocol.get("worker_id") != "h100"
            or protocol.get("seed") != 2026100107 or protocol.get("case_count") != 16
            or protocol.get("train_cases") != 16 or protocol.get("dev_cases") != 0
            or protocol.get("updates_per_arm") != 512
            or protocol.get("training_arms") != list(ARMS)
            or protocol.get("evaluation_candidates") != list(CANDIDATES)
            or protocol.get("comparison_baselines") != ["starting_checkpoint"]
            or protocol.get("measurement_arms") != list(MEASUREMENT_ARMS)
            or protocol.get("source_alias") != "phi3" or protocol.get("target_alias") != "granite"
            or protocol.get("source_load_dtype") != "float16"
            or protocol.get("target_load_dtype") != "float16"
            or protocol.get("target_execution_dtype") != "float32"
            or protocol.get("attention") != "eager"
            or protocol.get("dimensions") != DIMENSIONS
            or protocol.get("scored_tokens") != 64 or protocol.get("timeout_seconds") != 5400
            or protocol.get("operator_timeout_seconds") != 5460
            or protocol.get("stage_timeout_seconds")
            != {"source": 600, "training": 3600, "evaluation": 900}
            or protocol.get("optimizer") != {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0}
            or protocol.get("objectives")
            != {label: objective_switch.specification(label) for label in ARMS}
            or protocol.get("checkpoint_steps") != [0, 128, 512]
            or protocol.get("endpoint_step") != 512
            or protocol.get("fit_criterion_per_bucket") != {"maximum_mean_native_kl": 0.02}
            or protocol.get("interpretation") != {"baseline_must_fail_same_bucket": True,
                "controls_descriptive_only": True, "winner_selected": False}
            or protocol.get("starting_checkpoint", {}).get("sha256") != START_SHA
            or protocol.get("starting_checkpoint", {}).get("bytes") != START_BYTES
            or protocol.get("quality_certified") is not False
            or protocol.get("promotion_allowed") is not False
            or protocol.get("training_authorized") is not True
            or protocol.get("evaluation_before_endpoints_frozen") is not False
            or protocol.get("training_only") is not True
            or protocol.get("fit_diagnostic_only") is not True
            or protocol.get("qualification_allowed") is not False
            or protocol.get("route_qualified") is not False
            or set(protocol.get("code", {})) != set(CODE_FILES)):
        raise ValueError("prospective TRAIN fitting contract changed")
    here = Path(__file__).resolve().parent
    for key, name in CODE_FILES.items():
        if check(protocol["code"][key]).resolve() != here / name:
            raise ValueError("bound code differs from sibling")
    for record in (protocol["manifest"], protocol["data"], protocol["plan"],
                   protocol["source_checkpoint_protocol"],
                   protocol["source_training_acceptance"],
                   protocol["source_evaluation_acceptance"],
                   protocol["source_evaluation_comparison"],
                   protocol["source_initialization_report"],
                   protocol["source_solver_validation"],
                   protocol["attempt1_protocol"], protocol["attempt1_failure_completion"],
                   protocol["attempt1_failure_acceptance"],
                   protocol["retry_amendment"],
                   protocol["starting_checkpoint"]):
        check(record)
    training_acceptance = json.loads(check(protocol["source_training_acceptance"]).read_text())
    evaluation_acceptance = json.loads(check(protocol["source_evaluation_acceptance"]).read_text())
    comparison = json.loads(check(protocol["source_evaluation_comparison"]).read_text())
    attempt1_failure = json.loads(check(protocol["attempt1_failure_completion"]).read_text())
    attempt1_acceptance = json.loads(check(protocol["attempt1_failure_acceptance"]).read_text())
    if (protocol["source_checkpoint_protocol"]["sha256"] != SOURCE_PROTOCOL_SHA
            or protocol["source_training_acceptance"]["sha256"] != TRAINING_ACCEPTANCE_SHA
            or protocol["source_evaluation_acceptance"]["sha256"] != EVALUATION_ACCEPTANCE_SHA
            or protocol["source_evaluation_comparison"]["sha256"] != EVALUATION_COMPARISON_SHA
            or protocol["attempt1_protocol"]["sha256"] != ATTEMPT1_PROTOCOL_SHA
            or protocol["attempt1_failure_completion"]["sha256"] != ATTEMPT1_FAILURE_SHA
            or protocol["attempt1_failure_acceptance"]["sha256"]
            != ATTEMPT1_FAILURE_ACCEPTANCE_SHA
            or attempt1_failure.get("protocol_sha256") != ATTEMPT1_PROTOCOL_SHA
            or attempt1_failure.get("training_updates") != 0
            or attempt1_failure.get("evaluation_rows") != 0
            or attempt1_failure.get("starting_checkpoint_preserved")
            != protocol["starting_checkpoint"]
            or len(attempt1_failure.get("source_captures", {})) != 16
            or attempt1_failure.get("quality_certified") is not False
            or attempt1_acceptance.get("verdict")
            != "PASS_FAILURE_EVIDENCE_EXECUTION_INVALID"
            or attempt1_acceptance.get("protocol_sha256") != ATTEMPT1_PROTOCOL_SHA
            or attempt1_acceptance.get("training_performed") is not False
            or attempt1_acceptance.get("evaluation_performed") is not False
            or attempt1_acceptance.get("execution_validated") is not False
            or attempt1_acceptance.get("quality_certified") is not False
            or training_acceptance.get("verdict")
            != "PASS_TRAINING_ARTIFACTS_WITH_EVALUATION_RESOURCE_FAILURE"
            or training_acceptance.get("training_complete") is not True
            or training_acceptance.get("checkpoints", {}).get("128")
            != {"bytes": START_BYTES, "sha256": START_SHA}
            or evaluation_acceptance.get("verdict")
            != "PASS_EXPOSED_COHORT_EVALUATION_EXECUTION"
            or evaluation_acceptance.get("execution_validated") is not True
            or evaluation_acceptance.get("descriptive_results", {}).get(
                "approximately-256", {}).get("absolute_mean_kl_at_most_0_02") is not False
            or evaluation_acceptance.get("descriptive_results", {}).get(
                "approximately-512", {}).get("absolute_mean_kl_at_most_0_02") is not False
            or comparison.get("classification") != "EXPOSED_COHORT_DESCRIPTIVE_ONLY"
            or comparison.get("descriptive_gate_replay", {}).get(
                "relative_pilot_criteria_passed") is not True
            or any(value.get("quality_certified") is not False for value in
                   (training_acceptance, evaluation_acceptance, comparison))):
        raise ValueError("fixed Phi-to-Granite endpoint prerequisite changed")
    import prepare_data
    payload = json.loads(check(protocol["data"]).read_text())
    prepare_data.validate_payload(payload)
    schedule = training_schedule(payload)
    if (protocol.get("training_schedule_sha256") != canonical(schedule)
            or protocol.get("evaluation_case_ids_sha256") != canonical(payload["case_ids"])):
        raise ValueError("frozen TRAIN schedule or evaluation inventory changed")
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    if (protocol["cuda"] != {"device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068, **guard.LIMITS}
            or protocol["runtime_versions"] != guard.VERSIONS
            or {key: importlib.metadata.version(key) for key in guard.VERSIONS}
            != guard.VERSIONS):
        raise ValueError("runtime or resource contract changed")
    return protocol, payload


def load_start(
    record: dict[str, Any], protocol: dict[str, Any], manifest: dict[str, Any], torch: Any,
) -> Any:
    import checkpoint_source_driver as source  # pyright: ignore[reportMissingImports]

    source_protocol = json.loads(check(protocol["source_checkpoint_protocol"]).read_text())
    report = json.loads(check(protocol["source_initialization_report"]).read_text())
    solver = json.loads(check(protocol["source_solver_validation"]).read_text())
    adapter = source.load_endpoint(
        record, 128, source_protocol, manifest, report, solver, torch
    )
    if any(value.is_floating_point() and not bool(torch.isfinite(value).all())
           for value in adapter.state_dict().values()):
        raise ValueError("starting adapter is nonfinite")
    return adapter.eval().requires_grad_(False)


def save_checkpoint(
    adapter: Any, label: str, protocol: dict[str, Any], destination: Path,
    manifest: dict[str, Any], torch: Any, step: int,
) -> dict[str, Any]:
    import objective_switch
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    state = {name: value.detach().cpu().clone() for name, value in adapter.state_dict().items()}
    if step not in (128, 512):
        raise ValueError("checkpoint step changed")
    saved = {"schema": "phi-granite-training-fit-adapter/v1", "step": step,
        "pilot_update": step, "arm": label, "objective": objective_switch.specification(label),
        "dimensions": DIMENSIONS, "state_dict": state,
        "starting_checkpoint_sha256": START_SHA,
        "training_data_sha256": protocol["data"]["sha256"], "seed": protocol["seed"],
        "provenance": {
            "source_identity": manifest["models"]["phi3"]["identity"],
            "target_identity": manifest["models"]["granite"]["identity"],
            "source_training_acceptance_sha256": TRAINING_ACCEPTANCE_SHA,
            "source_evaluation_acceptance_sha256": EVALUATION_ACCEPTANCE_SHA,
            "source_evaluation_comparison_sha256": EVALUATION_COMPARISON_SHA,
            "fresh_optimizer_restart": True,
            "optimizer_state_inherited": False,
        }, "quality_certified": False,
        "promotion_allowed": False}
    path = destination / f"step-{step:05d}.pt"
    with path.open("xb") as stream:
        torch.save(saved, stream)
        stream.flush()
        os.fsync(stream.fileno())
    record = guard.binding(path)
    write(destination / f"step-{step:05d}.json", record)
    return record


def validate_endpoint_payload(
    saved: dict[str, Any], label: str, protocol: dict[str, Any], manifest: dict[str, Any],
) -> None:
    import objective_switch
    if (set(saved) != {"schema", "step", "pilot_update", "arm", "objective",
            "dimensions", "state_dict", "starting_checkpoint_sha256",
            "training_data_sha256", "seed", "provenance", "quality_certified",
            "promotion_allowed"}
            or saved.get("schema") != "phi-granite-training-fit-adapter/v1"
            or saved.get("step") != 512 or saved.get("pilot_update") != 512
            or saved.get("arm") != label
            or saved.get("objective") != objective_switch.specification(label)
            or saved.get("dimensions") != DIMENSIONS
            or saved.get("starting_checkpoint_sha256") != START_SHA
            or saved.get("training_data_sha256") != protocol["data"]["sha256"]
            or saved.get("seed") != protocol["seed"]
            or set(saved.get("provenance", {})) != {
                "source_identity", "target_identity",
                "source_training_acceptance_sha256",
                "source_evaluation_acceptance_sha256",
                "source_evaluation_comparison_sha256",
                "fresh_optimizer_restart", "optimizer_state_inherited",
            }
            or saved.get("provenance", {}).get("source_identity")
            != manifest["models"]["phi3"]["identity"]
            or saved.get("provenance", {}).get("target_identity")
            != manifest["models"]["granite"]["identity"]
            or saved.get("provenance", {}).get("source_training_acceptance_sha256")
            != TRAINING_ACCEPTANCE_SHA
            or saved.get("provenance", {}).get("source_evaluation_acceptance_sha256")
            != EVALUATION_ACCEPTANCE_SHA
            or saved.get("provenance", {}).get("source_evaluation_comparison_sha256")
            != EVALUATION_COMPARISON_SHA
            or saved.get("provenance", {}).get("fresh_optimizer_restart") is not True
            or saved.get("provenance", {}).get("optimizer_state_inherited") is not False
            or not isinstance(saved.get("state_dict"), dict)
            or saved.get("quality_certified") is not False
            or saved.get("promotion_allowed") is not False):
        raise ValueError(f"{label} endpoint lineage changed")


def load_candidate(
    record: dict[str, Any], label: str, protocol: dict[str, Any],
    manifest: dict[str, Any], torch: Any,
) -> Any:
    if label == "starting_checkpoint":
        return load_start(record, protocol, manifest, torch)
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]
    saved = torch.load(check(record), weights_only=True, map_location="cpu")
    validate_endpoint_payload(saved, label, protocol, manifest)
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    return adapter.eval().requires_grad_(False)


def training_schedule(payload: dict[str, Any]) -> list[dict[str, Any]]:
    training = [case for case in payload["cases"] if case["study_split"] == "training"]
    if len(training) != 16 or payload["cases"] != training:
        raise ValueError("frozen training order changed")
    return list(payload["schedule"])


def train_arm(
    runtime: Any, protocol: dict[str, Any], payload: dict[str, Any], manifest: dict[str, Any],
    captures: dict[str, Any], recipient: Path, label: str, torch: Any, monitor: Any,
) -> tuple[dict[str, Any], str]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import objective_switch
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import train_core
    destination = recipient / "training" / label
    torch.manual_seed(protocol["seed"])
    torch.cuda.manual_seed_all(protocol["seed"])
    if torch.initial_seed() != protocol["seed"]:
        raise ValueError("arm RNG reset changed")
    adapter = load_start(protocol["starting_checkpoint"], protocol, manifest, torch)
    before = roster.parameter_manifest(torch, adapter)
    write(destination / "adapter-before.json", before)
    schedule = training_schedule(payload)
    write(destination / "arm-reset.json", {"seed": protocol["seed"],
        "starting_checkpoint": protocol["starting_checkpoint"],
        "starting_manifest_sha256": before["manifest_sha256"],
        "schedule_sha256": canonical(schedule), "optimizer_fresh": True,
        "optimizer_state_inherited": False,
        "restart_kind": "fresh_optimizer_from_fixed_step_128_endpoint",
        "rng_initial_seed": torch.initial_seed(),
        "objective": objective_switch.specification(label)})
    write(destination / "step-00000.json", protocol["starting_checkpoint"])
    adapter.train().requires_grad_(True)
    optimizer = train_core.build_optimizer(adapter, torch)
    indexed = {case["id"]: case for case in payload["cases"]}
    rows_path = destination / "updates.jsonl"
    with rows_path.open("x") as stream:
        def load_step(record: Mapping[str, Any]) -> tuple[Any, Any, Mapping[str, Any]]:
            case = indexed[record["case_id"]]
            if case["study_split"] != "training":
                raise ValueError("DEV entered optimization")
            capture = captures[case["id"]]
            saved = torch.load(check(capture["file"]), weights_only=True, map_location="cpu")
            if (saved.get("case_id") != case["id"]
                    or saved.get("article_sha256") != case["article_sha256"]):
                raise ValueError("source identity changed")
            rendered = base.checked_render(runtime, case, rendering)
            source = saved["source"].to("cuda:0").detach()
            plan = rendering.alignment_plan(
                saved["source_geometry"], rendered["geometry"], device="cuda:0")
            return source, plan, rendered

        def row_sink(row: Mapping[str, Any]) -> None:
            body = {**row, "source_file": captures[row["case_id"]]["file"]}
            stream.write(json.dumps(body, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            barrier = lifetime_barrier(torch)
            monitor({"stage": "training", "arm": label,
                     "completed": row["step"], "total": 512,
                     "post_update_memory_barrier": barrier})

        def checkpoint_sink(step: int, checkpoint_adapter: Any = adapter) -> None:
            save_checkpoint(
                checkpoint_adapter, label, protocol, destination, manifest, torch, step
            )

        summary = train_core.train_512(
            runtime, adapter, schedule, load_step, optimizer, torch, row_sink, label,
            checkpoint_sink)
    optimizer.zero_grad(set_to_none=True)
    optimizer_reference = weakref.ref(optimizer)
    del optimizer
    gc.collect()
    if optimizer_reference() is not None:
        raise ValueError(f"{label} optimizer survived arm cleanup")
    adapter.eval().requires_grad_(False)
    after = roster.parameter_manifest(torch, adapter)
    write(destination / "adapter-after.json", after)
    if after["manifest_sha256"] == before["manifest_sha256"] or not after["finite"]:
        raise ValueError(f"{label} endpoint unchanged or nonfinite")
    endpoint = json.loads((destination / "step-00512.json").read_text())
    reloaded = load_candidate(endpoint, label, protocol, manifest, torch)
    if roster.parameter_manifest(torch, reloaded) != after:
        raise ValueError(f"{label} saved endpoint differs from trained state")
    write(destination / "training-summary.json", {**summary, "checkpoint": endpoint,
        "starting_manifest_sha256": before["manifest_sha256"],
        "endpoint_manifest_sha256": after["manifest_sha256"],
        "schedule_sha256": canonical(schedule), "fresh_optimizer_restart": True,
        "optimizer_state_inherited": False, "quality_certified": False,
        "promotion_allowed": False})
    write(destination / "ARM-COMPLETE.json", {"arm": label, "updates": 512,
        "optimizer_deallocated": True, "optimizer_state_inherited": False,
        "checkpoint": endpoint,
        "quality_certified": False, "promotion_allowed": False})
    del reloaded, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return endpoint, before["manifest_sha256"]


def run_training_arm(
    protocol: dict[str, Any], payload: dict[str, Any], manifest: dict[str, Any],
    captures: dict[str, Any], recipient: Path, label: str, torch: Any,
    transformers: Any, monitor: Any,
) -> tuple[dict[str, Any], str]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    runtime = None
    destination = recipient / "training" / label
    destination.mkdir(parents=True)
    result: tuple[dict[str, Any], str] | None = None
    primary: tuple[BaseException, Any] | None = None
    try:
        runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, "granite", "cuda:0")
        model_before = roster.parameter_manifest(torch, runtime.model)
        result = train_arm(
            runtime, protocol, payload, manifest, captures, recipient, label, torch, monitor)
        write(destination / "model-before.json", model_before)
        base.frozen_after(torch, runtime, model_before, destination / "model-after.json")
    except BaseException as error:
        primary = (error, error.__traceback__)
        traceback.clear_frames(error.__traceback__)
    finally:
        gc.collect()
        cleanup_error: BaseException | None = None
        try:
            base.cleanup(torch, runtime, destination / "cleanup.json")
        except BaseException as error:
            cleanup_error = error
    if primary is not None:
        error, error_traceback = primary
        if cleanup_error is not None:
            write(destination / "cleanup-error.json", {"type": type(cleanup_error).__name__,
                  "error": str(cleanup_error)})
        raise error.with_traceback(error_traceback)
    if cleanup_error is not None:
        raise cleanup_error
    if result is None:
        raise RuntimeError(f"{label} training produced no result")
    return result


def evaluate(
    runtime: Any, protocol: dict[str, Any], payload: dict[str, Any], manifest: dict[str, Any],
    captures: dict[str, Any], recipient: Path, checkpoint: dict[str, Any], label: str,
    torch: Any, monitor: Any,
) -> dict[str, Any]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import transfer_controls as controls  # pyright: ignore[reportMissingImports]
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]
    destination = recipient / "evaluation" / label
    destination.mkdir(parents=True)
    candidate = load_candidate(checkpoint, label, protocol, manifest, torch)
    untrained, metadata = controls.build_untrained_control(candidate, PositionAwareAdapter, torch)
    adapters = (candidate, untrained)
    before = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-before.json", before)
    write(destination / "default-weight-control.json", metadata)
    validation = payload["cases"]
    if len(validation) != 16 or any(case["study_split"] != "training" for case in validation):
        raise ValueError("frozen TRAIN diagnostic order changed")
    rows_path = destination / "measurements.jsonl"
    memory_path = destination / "memory-observations.jsonl"
    with rows_path.open("x") as stream, memory_path.open("x") as memory:
        for index, case in enumerate(validation):
            with torch.no_grad():
                row = base.measure_case(
                    runtime, case, protocol, payload, captures, adapters, torch)
            row.update({"candidate": label, "checkpoint_sha256": checkpoint["sha256"],
                        "optimizer_updates": 0, "quality_certified": False,
                        "promotion_allowed": False})
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            del row
            barrier = lifetime_barrier(torch)
            memory.write(json.dumps({"candidate": label, "case_index": index + 1,
                "case_id": case["id"], "barrier": barrier}, sort_keys=True) + "\n")
            memory.flush()
            os.fsync(memory.fileno())
            monitor({"stage": "evaluation", "candidate": label,
                     "completed": index + 1, "total": 16,
                     "post_case_memory_barrier": barrier})
    after = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-after.json", after)
    if before != after:
        raise ValueError(f"{label} TRAIN evaluation changed frozen adapters")
    del adapters, candidate, untrained
    gc.collect()
    torch.cuda.empty_cache()
    return {"rows": 16, "checkpoint": checkpoint,
            "measurements": guard.binding(rows_path),
            "memory_observations": guard.binding(memory_path),
            "candidate_manifest_sha256": before[0]["manifest_sha256"]}


def verify_sources(
    captures: dict[str, Any], payload: dict[str, Any], destination: Path,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for case_id in payload["case_ids"]:
        path = check(captures[case_id]["file"])
        records[case_id] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        if records[case_id] != captures[case_id]["file"]:
            raise ValueError("source capture changed")
    write(destination, {"case_ids": payload["case_ids"], "files": records,
                        "source_files_unchanged": True})
    return {"rows": 16, "sha256": sha(destination), "bytes": destination.stat().st_size}


def recipient(
    protocol: dict[str, Any], payload: dict[str, Any], manifest: dict[str, Any],
    captures: dict[str, Any], output: Path, torch: Any, transformers: Any, monitor: Any,
) -> None:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    root = output / "recipient"
    root.mkdir()
    runtime = None
    try:
        endpoints: dict[str, dict[str, Any]] = {}
        start_manifests: dict[str, str] = {}
        with stage_deadline(protocol["stage_timeout_seconds"]["training"], "training"):
            for label in ARMS:
                endpoint, start_manifest = run_training_arm(
                    protocol, payload, manifest, captures, root, label, torch,
                    transformers, monitor)
                endpoints[label] = endpoint
                start_manifests[label] = start_manifest
        if len(set(start_manifests.values())) != 1:
            raise ValueError("training arms did not start from identical adapter state")
        write(root / "ENDPOINTS-FROZEN.json", {"unix": time.time(),
            "starting_checkpoint": protocol["starting_checkpoint"], "endpoints": endpoints,
            "starting_manifest_sha256": next(iter(start_manifests.values())),
            "train_evaluation_observed": False, "quality_certified": False})
        rendering = __import__("mesh_rendering")
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, manifest, "granite", "cuda:0")
        model_before = roster.parameter_manifest(torch, runtime.model)
        write(root / "parameter-before.json", model_before)
        candidates = {"starting_checkpoint": protocol["starting_checkpoint"], **endpoints}
        with stage_deadline(protocol["stage_timeout_seconds"]["evaluation"], "evaluation"):
            results = {label: evaluate(
                runtime, protocol, payload, manifest, captures, root, candidates[label], label,
                torch, monitor) for label in CANDIDATES}
        base.frozen_after(torch, runtime, model_before, root / "parameter-after.json")
        source_receipt = verify_sources(captures, payload, root / "source-files-after.json")
        write(root / "result.json", {"models_frozen": True, "source_files_unchanged": True,
            "source_files_after": source_receipt, "updates_per_arm": 512,
            "fresh_optimizer_restart_per_arm": True,
            "optimizer_state_inherited": False,
            "training_endpoints": endpoints, "results": results,
            "training_only": True, "fit_diagnostic_only": True,
            "qualification_allowed": False, "winner_selected": False,
            "quality_certified": False, "route_qualified": False,
            "promotion_allowed": False})
    except BaseException as error:
        write(root / "stage-error.json", {"error": str(error),
              "traceback": traceback.format_exc()})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        gc.collect()
        base.cleanup(torch, runtime, root / "cleanup.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": args.protocol_sha256,
                          "cpu_validation_passed": True, "gpu_started": False}))
        return 0
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise ValueError("persistent lock changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    guard.ROOT = Path(protocol["output_root"])
    created = False
    torch_module: Any | None = None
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
        import base_driver as base  # pyright: ignore[reportMissingImports]
        torch_module = torch
        for key, name in CODE_FILES.items():
            if key in {"driver", "launch"}:
                continue
            module = importlib.import_module(name[:-3])
            if module.__file__ is None or Path(module.__file__).resolve() != check(
                    protocol["code"][key]).resolve():
                raise ValueError("loaded module is not bound")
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
            protocol["cuda"]["allocator_limit_bytes"] / total, 0)
        torch.manual_seed(protocol["seed"])
        write(output / "runtime-controls.json", {"torch": torch.__version__,
              "cuda": getattr(getattr(torch, "version", None), "cuda", None),
              "deterministic": True, "tf32": False, "seed": protocol["seed"],
              "optimizer": protocol["optimizer"]})
        manifest = json.loads(check(protocol["manifest"]).read_text())
        with (output / "resource-observations.jsonl").open("x") as stream:
            def monitor(progress: dict[str, Any]) -> None:
                stream.write(json.dumps({"unix": time.time(), "progress": progress,
                    "resources": guard.resources(protocol, admission=False)}, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                if progress["completed"] % 16 == 0 or progress["completed"] == progress["total"]:
                    print(json.dumps(progress), flush=True)
            with stage_deadline(protocol["stage_timeout_seconds"]["source"], "source"):
                captures = base.capture_sources(
                    protocol, payload, manifest, output, torch, transformers, monitor)
            recipient(protocol, payload, manifest, captures, output, torch, transformers, monitor)
        for record in [*protocol["code"].values(), protocol["manifest"], protocol["data"],
                       protocol["plan"], protocol["source_checkpoint_protocol"],
                       protocol["source_training_acceptance"],
                       protocol["source_evaluation_acceptance"],
                       protocol["source_evaluation_comparison"],
                       protocol["source_initialization_report"],
                       protocol["source_solver_validation"],
                       protocol["attempt1_protocol"],
                       protocol["attempt1_failure_completion"],
                       protocol["attempt1_failure_acceptance"], protocol["retry_amendment"],
                       protocol["starting_checkpoint"]]:
            check(record)
        write(output / "result.json", {"schema": RESULT_SCHEMA, "source_captures": 16,
            "updates_per_arm": 512, "training_arms": 3,
            "fresh_optimizer_restart_per_arm": True,
            "optimizer_state_inherited": False,
            "train_cases_per_candidate": 16, "evaluation_candidates": 4,
            "protocol_sha256": args.protocol_sha256,
            "training_only": True, "winner_selected": False,
            "fit_diagnostic_only": True, "qualification_allowed": False,
            "quality_certified": False, "route_qualified": False,
            "promotion_allowed": False})
        write(output / "WORK-COMPLETE.json", {"unix": time.time(), "pid": os.getpid(),
            "result_sha256": sha(output / "result.json"),
            "protocol_sha256": args.protocol_sha256,
            "training_only": True, "fit_diagnostic_only": True,
            "fresh_optimizer_restart_per_arm": True,
            "optimizer_state_inherited": False,
            "qualification_allowed": False, "winner_selected": False,
            "quality_certified": False, "route_qualified": False,
            "promotion_allowed": False})
    except BaseException as error:
        formatted = traceback.format_exc()
        traceback.clear_frames(error.__traceback__)
        cleanup_error: BaseException | None = None
        if created and torch_module is not None:
            try:
                import roster_runtime as roster  # pyright: ignore[reportMissingImports]
                write(output / "failure-final-cleanup.json", roster._final_cleanup(torch_module, None))
            except BaseException as failure:
                cleanup_error = failure
        if created and not (output / "FAILED.json").exists():
            write(output / "FAILED.json", {"unix": time.time(), "error": str(error),
                  "traceback": formatted, "cleanup_error": None if cleanup_error is None else {
                      "type": type(cleanup_error).__name__, "error": str(cleanup_error)},
                  "quality_certified": False})
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
