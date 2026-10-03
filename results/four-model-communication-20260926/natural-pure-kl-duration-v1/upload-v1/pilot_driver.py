"""Four-epoch pure-KL duration producer from the pre-fit scale endpoint."""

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


SCHEMA = "natural-pure-kl-duration-protocol/v1"
RESULT_SCHEMA = "natural-pure-kl-duration-result/v1"
START_SHA = "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"
START_BYTES = 392225017
ORIGINAL_PARENT_SHA = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
ARMS = ("pure_kl",)
CANDIDATES = ("starting_checkpoint", "duration_endpoint")
MEASUREMENT_ARMS = (
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
)
CODE_FILES = {
    "driver": "pilot_driver.py",
    "launch": "transfer_launch.py",
    "base_driver": "base_driver.py",
    "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "controls": "transfer_controls.py",
    "prepare": "prepare_data.py",
    "training": "train_core.py",
    "prepare_base": "prepare_base.py",
    "comparator": "compare_generalization.py",
    "objective_switch": "objective_switch.py",
    "roster_runtime": "roster_runtime.py",
    "resource_guard": "resource_guard.py",
    "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py",
}
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 32,
    "target_width": 6144,
    "rank": 256,
    "residual_rank": 64,
}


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

    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record["path"])
    if (
        set(record) != {"path", "bytes", "sha256"}
        or not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError(f"file binding changed: {path}")
    return path


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected:
        raise ValueError("protocol changed")
    protocol = json.loads(path.read_text())
    import objective_switch

    required = {
        "attention",
        "audit_comparison",
        "audit_independent_acceptance",
        "case_count",
        "checkpoint_steps",
        "code",
        "comparison_baselines",
        "cuda",
        "data",
        "dev_cases",
        "dimensions",
        "endpoint_step",
        "evaluation_before_endpoints_frozen",
        "evaluation_candidates",
        "evaluation_case_ids_sha256",
        "generalization_gates",
        "absolute_references",
        "generalization_only",
        "interpretation",
        "lock",
        "manifest",
        "measurement_arms",
        "objectives",
        "operator_timeout_seconds",
        "optimizer",
        "output_root",
        "parity",
        "plan",
        "prior_generalization_acceptance",
        "promotion_allowed",
        "qualification_allowed",
        "quality_certified",
        "route_qualified",
        "runtime_versions",
        "schema",
        "scored_tokens",
        "seed",
        "source_alias",
        "source_load_dtype",
        "training_capture_index",
        "scale_independent_acceptance",
        "data_readiness",
        "stage_timeout_seconds",
        "starting_checkpoint",
        "target_alias",
        "target_execution_dtype",
        "target_load_dtype",
        "timeout_seconds",
        "train_cases",
        "training_arms",
        "training_authorized",
        "training_only",
        "training_schedule_sha256",
        "updates_per_arm",
        "worker_id",
    }
    if (
        not isinstance(protocol, dict)
        or set(protocol) != required
        or protocol.get("schema") != SCHEMA
        or protocol.get("worker_id") != "gh200"
        or protocol.get("seed") != 2026100112
        or protocol.get("case_count") != 2112
        or protocol.get("train_cases") != 2048
        or protocol.get("dev_cases") != 64
        or protocol.get("updates_per_arm") != 8192
        or protocol.get("training_arms") != list(ARMS)
        or protocol.get("evaluation_candidates") != list(CANDIDATES)
        or protocol.get("comparison_baselines") != ["starting_checkpoint"]
        or protocol.get("measurement_arms") != list(MEASUREMENT_ARMS)
        or protocol.get("source_alias") != "qwen3"
        or protocol.get("target_alias") != "phi3"
        or protocol.get("source_load_dtype") != "float16"
        or protocol.get("target_load_dtype") != "float16"
        or protocol.get("target_execution_dtype") != "float32"
        or protocol.get("attention") != "eager"
        or protocol.get("dimensions") != DIMENSIONS
        or protocol.get("scored_tokens") != 64
        or protocol.get("timeout_seconds") != 10800
        or protocol.get("operator_timeout_seconds") != 10860
        or protocol.get("stage_timeout_seconds")
        != {"source": 900, "training": 7800, "evaluation": 1200}
        or protocol.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        }
        or protocol.get("objectives")
        != {"pure_kl": objective_switch.specification("pure_kl")}
        or protocol.get("checkpoint_steps") != [0, 8192]
        or protocol.get("endpoint_step") != 8192
        or protocol.get("generalization_gates")
        != {
            "minimum_mean_kl_gain": 0.10,
            "minimum_paired_kl_improvements": 20,
            "maximum_mean_nll_degradation": 0.05,
            "maximum_large_nll_degradations": 8,
            "large_nll_degradation_threshold": 0.10,
            "minimum_cases_beating_all_controls": 20,
            "required_native_parity_passes": 32,
        }
        or protocol.get("absolute_references")
        != {"maximum_mean_native_kl": 0.02, "maximum_mean_mapped_nll_delta": 0.02}
        or protocol.get("interpretation")
        != {
            "heldout_generalization": True,
            "controls_required": True,
            "winner_selected": False,
        }
        or protocol.get("starting_checkpoint", {}).get("sha256") != START_SHA
        or protocol.get("starting_checkpoint", {}).get("bytes") != START_BYTES
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("training_authorized") is not True
        or protocol.get("evaluation_before_endpoints_frozen") is not False
        or protocol.get("training_only") is not False
        or protocol.get("generalization_only") is not True
        or protocol.get("qualification_allowed") is not False
        or protocol.get("route_qualified") is not False
        or set(protocol.get("code", {})) != set(CODE_FILES)
    ):
        raise ValueError("prospective TRAIN fitting contract changed")
    here = Path(__file__).resolve().parent
    for key, name in CODE_FILES.items():
        if check(protocol["code"][key]).resolve() != here / name:
            raise ValueError("bound code differs from sibling")
    for record in (
        protocol["manifest"],
        protocol["data"],
        protocol["plan"],
        protocol["audit_comparison"],
        protocol["audit_independent_acceptance"],
        protocol["training_capture_index"],
        protocol["scale_independent_acceptance"],
        protocol["data_readiness"],
        protocol["prior_generalization_acceptance"],
        protocol["starting_checkpoint"],
    ):
        check(record)
    audit = json.loads(check(protocol["audit_comparison"]).read_text())
    if (
        audit.get("decision", {}).get("classification")
        != "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH"
        or audit.get("quality_certified") is not False
    ):
        raise ValueError("gradient-audit prerequisite changed")
    acceptance = json.loads(check(protocol["audit_independent_acceptance"]).read_text())
    if (
        protocol["audit_independent_acceptance"].get("sha256")
        != "518be893ff696f32448dd898dc18db81de442a6855354ef5dc821daf75f7a31e"
        or acceptance.get("schema")
        != "natural-objective-gradient-audit-independent-completion-acceptance/v1"
        or acceptance.get("verdict") != "PASS_EXECUTION_AND_DIAGNOSTIC_REPLAY"
        or acceptance.get("execution_validated") is not True
        or acceptance.get("diagnostic_validated") is not True
        or acceptance.get("quality_certified") is not False
        or acceptance.get("promotion_allowed") is not False
    ):
        raise ValueError("gradient-audit independent acceptance changed")
    scale_acceptance = json.loads(
        check(protocol["scale_independent_acceptance"]).read_text()
    )
    scale_checks = scale_acceptance.get("checks", {})
    if (
        scale_acceptance.get("schema")
        != "natural-scale-pilot-independent-completion-acceptance/v1"
        or scale_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
        or scale_checks.get("training_updates") != 2048
        or scale_checks.get("unique_training_cases") != 2048
        or scale_checks.get("source_captures") != 2112
        or scale_checks.get("source_cleanup_strict_zero") is not True
        or scale_checks.get("recipient_cleanup_strict_zero") is not True
    ):
        raise ValueError("accepted scale prerequisite changed")
    readiness = json.loads(check(protocol["data_readiness"]).read_text())
    if (
        protocol["data_readiness"].get("sha256")
        != "03d39fef95f4435fcb46aaf53d5dc5ef8d002d78178ff1cb17c1affb1f00ca3b"
        or readiness.get("schema") != "natural-pure-kl-duration-data-readiness/v1"
        or readiness.get("verdict") != "READY_FOR_INDEPENDENT_REVIEW"
        or readiness.get("checks", {}).get("schedule_8192_exact") is not True
        or readiness.get("checks", {}).get("outcomes_inspected") is not False
        or readiness.get("quality_certified") is not False
        or readiness.get("promotion_allowed") is not False
        or readiness.get("bindings", {}).get("PLAN.md")
        != {
            "path": "PLAN.md",
            "bytes": protocol["plan"]["bytes"],
            "sha256": protocol["plan"]["sha256"],
        }
        or readiness.get("bindings", {}).get("cases-v1.json")
        != {
            "path": "cases-v1.json",
            "bytes": protocol["data"]["bytes"],
            "sha256": protocol["data"]["sha256"],
        }
        or readiness.get("bindings", {}).get("prepare_data.py")
        != {
            "path": "prepare_data.py",
            "bytes": protocol["code"]["prepare"]["bytes"],
            "sha256": protocol["code"]["prepare"]["sha256"],
        }
    ):
        raise ValueError("duration data readiness changed")
    prior_acceptance = json.loads(
        check(protocol["prior_generalization_acceptance"]).read_text()
    )
    if (
        protocol["prior_generalization_acceptance"].get("sha256")
        != "e1352cf2c337aa6c3ba6124043df7c5abfeeeec06498f39a600ad3118a39c6eb"
        or prior_acceptance.get("schema")
        != "natural-pure-kl-generalization-independent-acceptance/v1"
        or prior_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
        or prior_acceptance.get("execution_validated") is not True
        or prior_acceptance.get("scientific_result_validated") is not True
        or prior_acceptance.get("quality_certified") is not False
        or prior_acceptance.get("qualification_allowed") is not False
        or prior_acceptance.get("route_qualified") is not False
        or prior_acceptance.get("promotion_allowed") is not False
        or prior_acceptance.get("winner_selected") is not False
    ):
        raise ValueError("prior generalization acceptance changed")
    import prepare_data

    payload = json.loads(check(protocol["data"]).read_text())
    prepare_data.validate_payload(payload)
    schedule = training_schedule(payload)
    if protocol.get("training_schedule_sha256") != canonical(schedule) or protocol.get(
        "evaluation_case_ids_sha256"
    ) != canonical(payload["validation_ids"]):
        raise ValueError("frozen TRAIN schedule or evaluation inventory changed")
    import resource_guard as guard  # pyright: ignore[reportMissingImports]

    if (
        protocol["cuda"]
        != {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "protected_pid": 25085,
            **guard.LIMITS,
        }
        or protocol["runtime_versions"] != guard.VERSIONS
        or {key: importlib.metadata.version(key) for key in guard.VERSIONS}
        != guard.VERSIONS
    ):
        raise ValueError("runtime or resource contract changed")
    return protocol, payload


def _saved_start(
    record: dict[str, Any], manifest: dict[str, Any], torch: Any
) -> dict[str, Any]:
    saved = torch.load(check(record), weights_only=True, map_location="cpu")
    if (
        saved.get("schema") != "mesh-directed-adapter/v2"
        or saved.get("step") != 2048
        or saved.get("pilot_update") != 2048
        or saved.get("parent_checkpoint_sha256") != ORIGINAL_PARENT_SHA
        or saved.get("dimensions") != DIMENSIONS
        or saved.get("provenance", {}).get("source_identity")
        != manifest["models"]["qwen3"]["identity"]
        or saved.get("provenance", {}).get("target_identity")
        != manifest["models"]["phi3"]["identity"]
        or saved.get("quality_certified") is not False
        or saved.get("promotion_allowed") is not False
    ):
        raise ValueError("starting scale endpoint lineage changed")
    return saved


def load_start(record: dict[str, Any], manifest: dict[str, Any], torch: Any) -> Any:
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    saved = _saved_start(record, manifest, torch)
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    if any(
        value.is_floating_point() and not bool(torch.isfinite(value).all())
        for value in adapter.state_dict().values()
    ):
        raise ValueError("starting adapter is nonfinite")
    return adapter.eval().requires_grad_(False)


def save_checkpoint(
    adapter: Any,
    label: str,
    protocol: dict[str, Any],
    destination: Path,
    start: dict[str, Any],
    torch: Any,
    step: int,
) -> dict[str, Any]:
    import objective_switch
    import resource_guard as guard  # pyright: ignore[reportMissingImports]

    state = {
        name: value.detach().cpu().clone()
        for name, value in adapter.state_dict().items()
    }
    if step != 8192:
        raise ValueError("checkpoint step changed")
    saved = {
        "schema": "natural-pure-kl-duration-adapter/v1",
        "step": step,
        "pilot_update": step,
        "training_updates": 8192,
        "epochs": 4,
        "arm": label,
        "objective": objective_switch.specification(label),
        "dimensions": DIMENSIONS,
        "state_dict": state,
        "starting_checkpoint_sha256": START_SHA,
        "optimizer_state_resumed": False,
        "training_data_sha256": protocol["data"]["sha256"],
        "seed": protocol["seed"],
        "provenance": start["provenance"],
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    path = destination / f"endpoint-{step:05d}.pt"
    with path.open("xb") as stream:
        torch.save(saved, stream)
        stream.flush()
        os.fsync(stream.fileno())
    record = guard.binding(path)
    write(destination / f"endpoint-{step:05d}.json", record)
    return record


def validate_endpoint_payload(
    saved: dict[str, Any],
    label: str,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    import objective_switch

    if (
        set(saved)
        != {
            "schema",
            "step",
            "pilot_update",
            "training_updates",
            "epochs",
            "arm",
            "objective",
            "dimensions",
            "state_dict",
            "starting_checkpoint_sha256",
            "optimizer_state_resumed",
            "training_data_sha256",
            "seed",
            "provenance",
            "quality_certified",
            "qualification_allowed",
            "route_qualified",
            "promotion_allowed",
            "winner_selected",
        }
        or saved.get("schema") != "natural-pure-kl-duration-adapter/v1"
        or saved.get("step") != 8192
        or saved.get("pilot_update") != 8192
        or saved.get("training_updates") != 8192
        or saved.get("epochs") != 4
        or saved.get("arm") != label
        or saved.get("objective") != objective_switch.specification(label)
        or saved.get("dimensions") != DIMENSIONS
        or saved.get("starting_checkpoint_sha256") != START_SHA
        or saved.get("optimizer_state_resumed") is not False
        or saved.get("training_data_sha256") != protocol["data"]["sha256"]
        or saved.get("seed") != protocol["seed"]
        or saved.get("provenance", {}).get("source_identity")
        != manifest["models"]["qwen3"]["identity"]
        or saved.get("provenance", {}).get("target_identity")
        != manifest["models"]["phi3"]["identity"]
        or not isinstance(saved.get("state_dict"), dict)
        or saved.get("quality_certified") is not False
        or saved.get("qualification_allowed") is not False
        or saved.get("route_qualified") is not False
        or saved.get("promotion_allowed") is not False
        or saved.get("winner_selected") is not False
    ):
        raise ValueError(f"{label} endpoint lineage changed")


def load_candidate(
    record: dict[str, Any],
    label: str,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    torch: Any,
) -> Any:
    if label == "starting_checkpoint":
        return load_start(record, manifest, torch)
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    saved = torch.load(check(record), weights_only=True, map_location="cpu")
    validate_endpoint_payload(saved, label, protocol, manifest)
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    return adapter.eval().requires_grad_(False)


def training_schedule(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload["training_schedule"]
    if len(rows) != 8192 or len(payload.get("training_ids", [])) != 2048:
        raise ValueError("four-epoch TRAIN order changed")
    return [
        {
            "continuation_step": int(row["step"]),
            "cumulative_step": int(row["step"]),
            "epoch": int(row["epoch"]),
            "case_id": str(row["case_id"]),
        }
        for row in rows
    ]


def train_arm(
    runtime: Any,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    manifest: dict[str, Any],
    captures: dict[str, Any],
    recipient: Path,
    label: str,
    torch: Any,
    monitor: Any,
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
    adapter = load_start(protocol["starting_checkpoint"], manifest, torch)
    before = roster.parameter_manifest(torch, adapter)
    write(destination / "adapter-before.json", before)
    schedule = training_schedule(payload)
    write(
        destination / "arm-reset.json",
        {
            "seed": protocol["seed"],
            "starting_checkpoint": protocol["starting_checkpoint"],
            "starting_manifest_sha256": before["manifest_sha256"],
            "schedule_sha256": canonical(schedule),
            "optimizer_fresh": True,
            "optimizer_state_resumed": False,
            "rng_initial_seed": torch.initial_seed(),
            "objective": objective_switch.specification(label),
        },
    )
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
            saved = torch.load(
                check(capture["file"]), weights_only=True, map_location="cpu"
            )
            if (
                saved.get("case_id") != case["id"]
                or saved.get("article_sha256") != case["article_sha256"]
            ):
                raise ValueError("source identity changed")
            rendered = base.checked_render(runtime, case, rendering)
            source = saved["source"].to("cuda:0").detach()
            plan = rendering.alignment_plan(
                saved["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            return source, plan, rendered

        def row_sink(row: Mapping[str, Any]) -> None:
            body = {
                **row,
                "source_file": captures[row["case_id"]]["file"],
                "quality_certified": False,
                "qualification_allowed": False,
                "route_qualified": False,
                "promotion_allowed": False,
                "winner_selected": False,
            }
            stream.write(json.dumps(body, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            torch.cuda.synchronize()
            gc.collect()
            before_reserved = int(torch.cuda.memory_reserved())
            before_allocated = int(torch.cuda.memory_allocated())
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            monitor(
                {
                    "stage": "training",
                    "arm": label,
                    "completed": row["continuation_step"],
                    "total": 8192,
                    "post_update_memory_barrier": {
                        "before_allocated": before_allocated,
                        "before_reserved": before_reserved,
                        "after_allocated": int(torch.cuda.memory_allocated()),
                        "after_reserved": int(torch.cuda.memory_reserved()),
                    },
                }
            )

        start = _saved_start(protocol["starting_checkpoint"], manifest, torch)
        start.pop("state_dict")

        def checkpoint_sink(step: int, checkpoint_adapter: Any = adapter) -> None:
            save_checkpoint(
                checkpoint_adapter, label, protocol, destination, start, torch, step
            )

        summary = train_core.train_8192(
            runtime,
            adapter,
            schedule,
            load_step,
            optimizer,
            torch,
            row_sink,
            label,
            checkpoint_sink,
        )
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
    endpoint = json.loads((destination / "endpoint-08192.json").read_text())
    reloaded = load_candidate(endpoint, label, protocol, manifest, torch)
    if roster.parameter_manifest(torch, reloaded) != after:
        raise ValueError(f"{label} saved endpoint differs from trained state")
    write(
        destination / "training-summary.json",
        {
            **summary,
            "checkpoint": endpoint,
            "starting_manifest_sha256": before["manifest_sha256"],
            "endpoint_manifest_sha256": after["manifest_sha256"],
            "schedule_sha256": canonical(schedule),
            "quality_certified": False,
            "qualification_allowed": False,
            "route_qualified": False,
            "promotion_allowed": False,
            "winner_selected": False,
        },
    )
    write(
        destination / "ARM-COMPLETE.json",
        {
            "arm": label,
            "updates": 8192,
            "epochs": 4,
            "early_stopping_used": False,
            "optimizer_deallocated": True,
            "checkpoint": endpoint,
            "quality_certified": False,
            "qualification_allowed": False,
            "route_qualified": False,
            "promotion_allowed": False,
            "winner_selected": False,
        },
    )
    del reloaded, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return endpoint, before["manifest_sha256"]


def run_training_arm(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    manifest: dict[str, Any],
    captures: dict[str, Any],
    recipient: Path,
    label: str,
    torch: Any,
    transformers: Any,
    monitor: Any,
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
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, manifest, "phi3", "cuda:0"
        )
        model_before = roster.parameter_manifest(torch, runtime.model)
        result = train_arm(
            runtime,
            protocol,
            payload,
            manifest,
            captures,
            recipient,
            label,
            torch,
            monitor,
        )
        write(destination / "model-before.json", model_before)
        base.frozen_after(
            torch, runtime, model_before, destination / "model-after.json"
        )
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
            write(
                destination / "cleanup-error.json",
                {"type": type(cleanup_error).__name__, "error": str(cleanup_error)},
            )
        raise error.with_traceback(error_traceback)
    if cleanup_error is not None:
        raise cleanup_error
    if result is None:
        raise RuntimeError(f"{label} training produced no result")
    return result


def evaluate(
    runtime: Any,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    manifest: dict[str, Any],
    captures: dict[str, Any],
    recipient: Path,
    checkpoint: dict[str, Any],
    label: str,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    validation = [
        case for case in payload["cases"] if case["study_split"] == "validation"
    ]
    if len(validation) != 64:
        raise ValueError("frozen fresh DEV order changed")
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import transfer_controls as controls  # pyright: ignore[reportMissingImports]
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    destination = recipient / "evaluation" / label
    destination.mkdir(parents=True)
    candidate = load_candidate(
        checkpoint,
        "pure_kl" if label == "duration_endpoint" else label,
        protocol,
        manifest,
        torch,
    )
    untrained, metadata = controls.build_untrained_control(
        candidate, PositionAwareAdapter, torch
    )
    adapters = (candidate, untrained)
    before = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-before.json", before)
    write(destination / "default-weight-control.json", metadata)
    rows_path = destination / "measurements.jsonl"
    with rows_path.open("x") as stream:
        for index, case in enumerate(validation):
            with torch.no_grad():
                row = base.measure_case(
                    runtime, case, protocol, payload, captures, adapters, torch
                )
            row.update(
                {
                    "candidate": label,
                    "checkpoint_sha256": checkpoint["sha256"],
                    "optimizer_updates": 0,
                    "quality_certified": False,
                    "qualification_allowed": False,
                    "route_qualified": False,
                    "promotion_allowed": False,
                    "winner_selected": False,
                }
            )
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            torch.cuda.synchronize()
            gc.collect()
            before_allocated = int(torch.cuda.memory_allocated())
            before_reserved = int(torch.cuda.memory_reserved())
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            monitor(
                {
                    "stage": "evaluation",
                    "candidate": label,
                    "completed": index + 1,
                    "total": 64,
                    "post_case_memory_barrier": {
                        "before_allocated": before_allocated,
                        "before_reserved": before_reserved,
                        "after_allocated": int(torch.cuda.memory_allocated()),
                        "after_reserved": int(torch.cuda.memory_reserved()),
                    },
                }
            )
    after = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-after.json", after)
    if before != after:
        raise ValueError(f"{label} DEV evaluation changed frozen adapters")
    del adapters, candidate, untrained
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "rows": 64,
        "checkpoint": checkpoint,
        "measurements": guard.binding(rows_path),
        "candidate_manifest_sha256": before[0]["manifest_sha256"],
    }


def verify_sources(
    captures: dict[str, Any],
    case_ids: list[str],
    destination: Path,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for case_id in case_ids:
        path = check(captures[case_id]["file"])
        records[case_id] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha(path),
        }
        if records[case_id] != captures[case_id]["file"]:
            raise ValueError("source capture changed")
    write(
        destination,
        {
            "case_ids": case_ids,
            "files": records,
            "source_files_unchanged": True,
        },
    )
    return {
        "rows": len(case_ids),
        "sha256": sha(destination),
        "bytes": destination.stat().st_size,
    }


def recipient(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    manifest: dict[str, Any],
    captures: dict[str, Any],
    output: Path,
    torch: Any,
    transformers: Any,
    monitor: Any,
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
                    protocol,
                    payload,
                    manifest,
                    captures,
                    root,
                    label,
                    torch,
                    transformers,
                    monitor,
                )
                endpoints[label] = endpoint
                start_manifests[label] = start_manifest
        if len(set(start_manifests.values())) != 1:
            raise ValueError("training arms did not start from identical adapter state")
        write(
            root / "ENDPOINT-FROZEN.json",
            {
                "unix": time.time(),
                "starting_checkpoint": protocol["starting_checkpoint"],
                "endpoints": endpoints,
                "starting_manifest_sha256": next(iter(start_manifests.values())),
                "dev_evaluation_observed": False,
                "quality_certified": False,
                "qualification_allowed": False,
                "route_qualified": False,
                "promotion_allowed": False,
                "winner_selected": False,
            },
        )
        rendering = __import__("mesh_rendering")
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, manifest, "phi3", "cuda:0"
        )
        model_before = roster.parameter_manifest(torch, runtime.model)
        write(root / "parameter-before.json", model_before)
        candidates = {
            "starting_checkpoint": protocol["starting_checkpoint"],
            "duration_endpoint": endpoints["pure_kl"],
        }
        with stage_deadline(
            protocol["stage_timeout_seconds"]["evaluation"], "evaluation"
        ):
            results = {
                label: evaluate(
                    runtime,
                    protocol,
                    payload,
                    manifest,
                    captures,
                    root,
                    candidates[label],
                    label,
                    torch,
                    monitor,
                )
                for label in CANDIDATES
            }
        base.frozen_after(torch, runtime, model_before, root / "parameter-after.json")
        source_receipt = verify_sources(
            captures,
            [case["id"] for case in payload["cases"]],
            root / "source-files-after.json",
        )
        write(
            root / "result.json",
            {
                "models_frozen": True,
                "source_files_unchanged": True,
                "source_files_after": source_receipt,
                "updates_per_arm": 8192,
                "training_epochs": 4,
                "evaluation_rows": 128,
                "training_endpoints": endpoints,
                "results": results,
                "training_only": False,
                "generalization_only": True,
                "qualification_allowed": False,
                "winner_selected": False,
                "quality_certified": False,
                "route_qualified": False,
                "promotion_allowed": False,
            },
        )
    except BaseException as error:
        write(
            root / "stage-error.json",
            {"error": str(error), "traceback": traceback.format_exc()},
        )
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
        print(
            json.dumps(
                {
                    "protocol_sha256": args.protocol_sha256,
                    "cpu_validation_passed": True,
                    "gpu_started": False,
                }
            )
        )
        return 0
    import resource_guard as guard  # pyright: ignore[reportMissingImports]

    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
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
        write(
            output / "RUN.json",
            {
                "pid": os.getpid(),
                "unix": time.time(),
                "protocol_sha256": args.protocol_sha256,
                "admission": admission,
            },
        )
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "USE_TF": "0",
                "USE_FLAX": "0",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        import torch
        import transformers  # pyright: ignore[reportMissingImports]
        import base_driver as base  # pyright: ignore[reportMissingImports]

        torch_module = torch
        for key, name in CODE_FILES.items():
            if key in {"driver", "launch"}:
                continue
            module = importlib.import_module(name[:-3])
            if (
                module.__file__ is None
                or Path(module.__file__).resolve()
                != check(protocol["code"][key]).resolve()
            ):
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
            protocol["cuda"]["allocator_limit_bytes"] / total, 0
        )
        torch.manual_seed(protocol["seed"])
        write(
            output / "runtime-controls.json",
            {
                "torch": torch.__version__,
                "cuda": getattr(getattr(torch, "version", None), "cuda", None),
                "deterministic": True,
                "tf32": False,
                "seed": protocol["seed"],
                "optimizer": protocol["optimizer"],
            },
        )
        manifest = json.loads(check(protocol["manifest"]).read_text())
        with (output / "resource-observations.jsonl").open("x") as stream:

            def monitor(progress: dict[str, Any]) -> None:
                stream.write(
                    json.dumps(
                        {
                            "unix": time.time(),
                            "progress": progress,
                            "resources": guard.resources(protocol, admission=False),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.flush()
                if (
                    progress["completed"] % 16 == 0
                    or progress["completed"] == progress["total"]
                ):
                    print(json.dumps(progress), flush=True)

            old_capture_index = json.loads(
                check(protocol["training_capture_index"]).read_text()
            )
            train_captures = {
                case_id: old_capture_index[case_id]
                for case_id in payload["training_ids"]
            }
            if set(train_captures) != set(payload["training_ids"]):
                raise ValueError("reused TRAIN capture inventory changed")
            verify_sources(
                train_captures,
                payload["training_ids"],
                output / "source-files-before.json",
            )
            dev_cases = [
                case for case in payload["cases"] if case["study_split"] == "validation"
            ]
            dev_payload = dict(payload)
            dev_payload["cases"] = dev_cases
            dev_payload["case_ids"] = payload["validation_ids"]
            with stage_deadline(protocol["stage_timeout_seconds"]["source"], "source"):
                dev_captures = base.capture_sources(
                    protocol,
                    dev_payload,
                    manifest,
                    output,
                    torch,
                    transformers,
                    monitor,
                )
            captures = {**train_captures, **dev_captures}
            recipient(
                protocol,
                payload,
                manifest,
                captures,
                output,
                torch,
                transformers,
                monitor,
            )
        for record in [
            *protocol["code"].values(),
            protocol["manifest"],
            protocol["data"],
            protocol["plan"],
            protocol["audit_comparison"],
            protocol["audit_independent_acceptance"],
            protocol["training_capture_index"],
            protocol["scale_independent_acceptance"],
            protocol["data_readiness"],
            protocol["prior_generalization_acceptance"],
            protocol["starting_checkpoint"],
        ]:
            check(record)
        write(
            output / "result.json",
            {
                "schema": RESULT_SCHEMA,
                "training_captures_reused": 2048,
                "dev_captures": 64,
                "updates_per_arm": 8192,
                "training_epochs": 4,
                "training_arms": 1,
                "dev_cases_per_candidate": 64,
                "evaluation_rows": 128,
                "evaluation_candidates": 2,
                "protocol_sha256": args.protocol_sha256,
                "training_only": False,
                "winner_selected": False,
                "generalization_only": True,
                "qualification_allowed": False,
                "quality_certified": False,
                "route_qualified": False,
                "promotion_allowed": False,
            },
        )
        write(
            output / "WORK-COMPLETE.json",
            {
                "unix": time.time(),
                "pid": os.getpid(),
                "result_sha256": sha(output / "result.json"),
                "protocol_sha256": args.protocol_sha256,
                "training_only": False,
                "generalization_only": True,
                "qualification_allowed": False,
                "winner_selected": False,
                "quality_certified": False,
                "route_qualified": False,
                "promotion_allowed": False,
            },
        )
    except BaseException as error:
        formatted = traceback.format_exc()
        traceback.clear_frames(error.__traceback__)
        cleanup_error: BaseException | None = None
        if created and torch_module is not None:
            try:
                import roster_runtime as roster  # pyright: ignore[reportMissingImports]

                write(
                    output / "failure-final-cleanup.json",
                    roster._final_cleanup(torch_module, None),
                )
            except BaseException as failure:
                cleanup_error = failure
        if created and not (output / "FAILED.json").exists():
            write(
                output / "FAILED.json",
                {
                    "unix": time.time(),
                    "error": str(error),
                    "traceback": formatted,
                    "cleanup_error": None
                    if cleanup_error is None
                    else {
                        "type": type(cleanup_error).__name__,
                        "error": str(cleanup_error),
                    },
                    "quality_certified": False,
                },
            )
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
