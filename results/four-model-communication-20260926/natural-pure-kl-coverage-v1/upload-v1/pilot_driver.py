"""One-epoch pure-KL broad-coverage producer from the scale endpoint."""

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
import shutil
import signal
import time
import traceback
from typing import Any
import weakref


SCHEMA = "natural-pure-kl-coverage-protocol/v1"
RESULT_SCHEMA = "natural-pure-kl-coverage-result/v1"
START_SHA = "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"
START_BYTES = 392225017
DURATION_SHA = "59f56641b851e654d4cbf627401fab6848f244fc8cc9eaa7fe176138c280ac3b"
DURATION_BYTES = 392225209
INHERITED_UPDATES = 2048
LINEAGE_TOTAL_UPDATES = 10240
ORIGINAL_PARENT_SHA = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
ARMS = ("pure_kl",)
CANDIDATES = ("starting_checkpoint", "duration_endpoint", "coverage_endpoint")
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


def validate_plan_data_readiness(
    readiness: dict[str, Any], protocol: dict[str, Any]
) -> None:
    false_flags = (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
    if (
        readiness.get("schema") != "natural-pure-kl-coverage-plan-data-readiness/v1"
        or readiness.get("verdict") != "APPROVE_PROSPECTIVE_PLAN_AND_DATA"
        or readiness.get("launch_approved") is not False
        or any(readiness.get(flag) is not False for flag in false_flags)
        or {key: readiness.get("bindings", {}).get("plan", {}).get(key) for key in ("bytes", "sha256")}
        != {key: protocol["plan"][key] for key in ("bytes", "sha256")}
        or {key: readiness.get("bindings", {}).get("cases", {}).get(key) for key in ("bytes", "sha256")}
        != {key: protocol["data"][key] for key in ("bytes", "sha256")}
        or {key: readiness.get("bindings", {}).get("prepare", {}).get(key) for key in ("bytes", "sha256")}
        != {key: protocol["code"]["prepare"][key] for key in ("bytes", "sha256")}
        or any(
            {
                key: readiness.get("bindings", {}).get(name, {}).get(key)
                for key in ("bytes", "sha256")
            }
            != {key: bound[key] for key in ("bytes", "sha256")}
            for name, bound in (
                ("reuse_inventory", protocol["reuse_inventory"]),
                ("starting_checkpoint", protocol["starting_checkpoint"]),
                (
                    "supporting_scale_independent_acceptance",
                    protocol["scale_independent_acceptance"],
                ),
                ("prior_duration_acceptance", protocol["prior_duration_acceptance"]),
            )
        )
    ):
        raise ValueError("coverage plan-data readiness changed")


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
        "sequence": [
            "gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"
        ],
        "before": before,
        "after": {
            "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()),
        },
        "observed_peak_allocated": int(torch.cuda.max_memory_allocated()),
        "observed_peak_reserved": int(torch.cuda.max_memory_reserved()),
    }


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected:
        raise ValueError("protocol changed")
    protocol = json.loads(path.read_text())
    import objective_switch

    required = {
        "attention",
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
        "plan_data_readiness",
        "prior_duration_acceptance",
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
        "duration_checkpoint",
        "duration_adapter_manifest",
        "duration_prefix_reference",
        "reuse_inventory",
        "source_capture_storage_budget",
        "source_capture_timing_basis",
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
        or protocol.get("case_count") != 8256
        or protocol.get("train_cases") != 8192
        or protocol.get("dev_cases") != 64
        or protocol.get("updates_per_arm") != 8192
        or protocol.get("training_arms") != list(ARMS)
        or protocol.get("evaluation_candidates") != list(CANDIDATES)
        or protocol.get("comparison_baselines")
        != ["starting_checkpoint", "duration_endpoint"]
        or protocol.get("measurement_arms") != list(MEASUREMENT_ARMS)
        or protocol.get("source_alias") != "qwen3"
        or protocol.get("target_alias") != "phi3"
        or protocol.get("source_load_dtype") != "float16"
        or protocol.get("target_load_dtype") != "float16"
        or protocol.get("target_execution_dtype") != "float32"
        or protocol.get("attention") != "eager"
        or protocol.get("dimensions") != DIMENSIONS
        or protocol.get("scored_tokens") != 64
        or protocol.get("timeout_seconds") != 15600
        or protocol.get("operator_timeout_seconds") != 15660
        or protocol.get("stage_timeout_seconds")
        != {"source": 4500, "training": 7800, "evaluation": 1800}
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
        or protocol.get("checkpoint_steps") != [2048, 8192]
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
        or protocol.get("duration_checkpoint", {}).get("sha256") != DURATION_SHA
        or protocol.get("duration_checkpoint", {}).get("bytes") != DURATION_BYTES
        or protocol.get("source_capture_storage_budget")
        != {
            "minimum_free_bytes": 1 << 40,
            "checkpoint_output_allowance_bytes": 4 << 30,
            "bytes_per_source_element": 4,
            "publication_overhead_per_capture_bytes": 2 << 20,
            "fixed_metadata_allowance_bytes": 64 << 20,
            "disk_reserve_bytes": 30 << 30,
        }
        or protocol.get("source_capture_timing_basis")
        != {
            "observed_cases": 6208,
            "estimated_seconds": 1465.0,
            "source_stage_timeout_seconds": 4500,
            "descriptive_only": True,
        }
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
        protocol["training_capture_index"],
        protocol["scale_independent_acceptance"],
        protocol["plan_data_readiness"],
        protocol["prior_generalization_acceptance"],
        protocol["prior_duration_acceptance"],
        protocol["duration_checkpoint"],
        protocol["duration_adapter_manifest"],
        protocol["duration_prefix_reference"],
        protocol["reuse_inventory"],
        protocol["starting_checkpoint"],
    ):
        check(record)
    scale_acceptance = json.loads(
        check(protocol["scale_independent_acceptance"]).read_text()
    )
    scale_checks = scale_acceptance.get("checks", {})
    if (
        protocol["scale_independent_acceptance"].get("sha256")
        != "cb0381acedde36886199e8dd7278449cd1d0ae819330fa1efafe1e2e6febd9dc"
        or scale_acceptance.get("schema")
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
    readiness = json.loads(check(protocol["plan_data_readiness"]).read_text())
    validate_plan_data_readiness(readiness, protocol)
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
    duration_acceptance = json.loads(
        check(protocol["prior_duration_acceptance"]).read_text()
    )
    if (
        protocol["prior_duration_acceptance"].get("sha256")
        != "309585f5a3d1de4c2d768d81bd09a1438363198bbd3c6ddda674cda81d45238c"
        or duration_acceptance.get("schema")
        != "natural-pure-kl-duration-independent-acceptance/v1"
        or duration_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
        or duration_acceptance.get("bindings", {}).get("duration_endpoint", {}).get("sha256")
        != DURATION_SHA
        or duration_acceptance.get("quality_certified") is not False
        or duration_acceptance.get("qualification_allowed") is not False
        or duration_acceptance.get("route_qualified") is not False
        or duration_acceptance.get("promotion_allowed") is not False
        or duration_acceptance.get("winner_selected") is not False
    ):
        raise ValueError("prior duration acceptance changed")
    duration_manifest = json.loads(
        check(protocol["duration_adapter_manifest"]).read_text()
    )
    if (
        protocol["duration_adapter_manifest"].get("sha256")
        != "3bb1e45bd86f8afda5584edc4f37f0bb625c3c338bbe1a111a69583a48e20808"
        or set(duration_manifest) != {"finite", "manifest_sha256", "tensor_count", "tensors"}
        or duration_manifest.get("finite") is not True
        or duration_manifest.get("tensor_count") != 13
        or duration_manifest.get("manifest_sha256")
        != "4ed78f0e02a89eb88ace45819777652b4dca86320b56bb1048a5208d798f7e96"
        or not isinstance(duration_manifest.get("tensors"), list)
        or any(row.get("finite") is not True for row in duration_manifest["tensors"])
    ):
        raise ValueError("duration adapter manifest changed")
    duration_prefix = json.loads(
        check(protocol["duration_prefix_reference"]).read_text()
    )
    if (
        protocol["duration_prefix_reference"].get("sha256")
        != "6105339c7433269857165331424cbfa3c438d3a8ae0cba2245c09d8dba05657e"
        or duration_prefix.get("schema")
        != "natural-pure-kl-coverage-duration-prefix-reference/v1"
        or duration_prefix.get("prior_acceptance_sha256")
        != protocol["prior_duration_acceptance"]["sha256"]
        or duration_prefix.get("absolute_kl_tolerance") != 1e-5
        or duration_prefix.get("descriptive_only") is not True
        or duration_prefix.get("does_not_select_or_gate_candidates") is not True
        or not isinstance(duration_prefix.get("rows"), list)
        or len(duration_prefix["rows"]) != 2048
    ):
        raise ValueError("duration prefix reference changed")
    inventory = json.loads(check(protocol["reuse_inventory"]).read_text())
    if (
        protocol["reuse_inventory"].get("sha256")
        != "04bddcedeba3dd14e19ff2961e144758e3b556fa8023e26c61d343b30e4dd956"
        or inventory.get("schema") != "natural-pure-kl-coverage-reuse-inventory/v1"
        or inventory.get("starting_checkpoint", {}).get("sha256") != START_SHA
        or inventory.get("duration_endpoint", {}).get("sha256") != DURATION_SHA
        or inventory.get("capture_plan")
        != {
            "capture_new_dev": 64,
            "capture_new_train": 6144,
            "new_captures_total": 6208,
            "post_capture_inventory": 8256,
            "reuse_original_train": 2048,
        }
        or inventory.get("training_schedule", {}).get("updates") != 8192
        or inventory.get("training_schedule", {}).get("epochs") != 1
        or inventory.get("training_schedule", {}).get("duration_epoch1_replay_rows")
        != 2048
        or inventory.get("outcomes_observed_before_freeze") is not False
        or any(inventory.get(flag) is not False for flag in (
            "quality_certified", "qualification_allowed", "route_qualified",
            "promotion_allowed", "winner_selected",
        ))
    ):
        raise ValueError("coverage reuse inventory changed")
    import prepare_data

    payload = json.loads(check(protocol["data"]).read_text())
    prepare_data.validate_payload(payload, original_order=duration_prefix["rows"])
    if (
        inventory.get("capture_reuse_ids") != payload.get("capture_reuse_ids")
        or inventory.get("capture_required_ids") != payload.get("capture_required_ids")
        or inventory.get("training_schedule", {}).get("training_schedule_sha256")
        != payload.get("training_schedule_sha256")
        or inventory.get("training_schedule", {}).get("duration_epoch1_schedule_sha256")
        != payload.get("duration_epoch1_schedule_sha256")
    ):
        raise ValueError("coverage reuse inventory differs from data")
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
        "schema": "natural-pure-kl-coverage-adapter/v1",
        "step": step,
        "pilot_update": step,
        "training_updates": 8192,
        "epochs": 1,
        "inherited_updates": INHERITED_UPDATES,
        "lineage_total_updates": LINEAGE_TOTAL_UPDATES,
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
            "inherited_updates",
            "lineage_total_updates",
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
        or saved.get("schema") != "natural-pure-kl-coverage-adapter/v1"
        or saved.get("step") != 8192
        or saved.get("pilot_update") != 8192
        or saved.get("training_updates") != 8192
        or saved.get("epochs") != 1
        or saved.get("inherited_updates") != INHERITED_UPDATES
        or saved.get("lineage_total_updates") != LINEAGE_TOTAL_UPDATES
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
    import objective_switch

    if label == "starting_checkpoint":
        return load_start(record, manifest, torch)
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    saved = torch.load(check(record), weights_only=True, map_location="cpu")
    if label == "duration_endpoint":
        if (
            set(saved)
            != {
                "schema", "step", "pilot_update", "training_updates", "epochs",
                "arm", "objective", "dimensions", "state_dict",
                "starting_checkpoint_sha256", "optimizer_state_resumed",
                "training_data_sha256", "seed", "provenance", "quality_certified",
                "qualification_allowed", "route_qualified", "promotion_allowed",
                "winner_selected",
            }
            or saved.get("schema") != "natural-pure-kl-duration-adapter/v1"
            or saved.get("step") != 8192
            or saved.get("pilot_update") != 8192
            or saved.get("training_updates") != 8192
            or saved.get("epochs") != 4
            or saved.get("arm") != "pure_kl"
            or saved.get("objective") != objective_switch.specification("pure_kl")
            or saved.get("dimensions") != DIMENSIONS
            or saved.get("starting_checkpoint_sha256") != START_SHA
            or saved.get("optimizer_state_resumed") is not False
            or saved.get("training_data_sha256")
            != "9dafce7884ab428b259b1869e7dee3ed9fd2821115735f3ce39fda242bfb45c0"
            or saved.get("seed") != 2026100112
            or saved.get("provenance", {}).get("source_identity")
            != manifest["models"]["qwen3"]["identity"]
            or saved.get("provenance", {}).get("target_identity")
            != manifest["models"]["phi3"]["identity"]
            or not isinstance(saved.get("state_dict"), dict)
            or any(saved.get(flag) is not False for flag in (
                "quality_certified", "qualification_allowed", "route_qualified",
                "promotion_allowed", "winner_selected",
            ))
        ):
            raise ValueError("duration endpoint lineage changed")
    else:
        validate_endpoint_payload(saved, label, protocol, manifest)
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    if any(
        value.is_floating_point() and not bool(torch.isfinite(value).all())
        for value in adapter.state_dict().values()
    ):
        raise ValueError(f"{label} candidate is nonfinite")
    if label == "duration_endpoint":
        import roster_runtime as roster  # pyright: ignore[reportMissingImports]

        expected = json.loads(check(protocol["duration_adapter_manifest"]).read_text())
        if roster.parameter_manifest(torch, adapter) != expected:
            raise ValueError("duration endpoint differs from its frozen adapter manifest")
    return adapter.eval().requires_grad_(False)


def training_schedule(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload["training_schedule"]
    if len(rows) != 8192 or len(payload.get("training_ids", [])) != 8192:
        raise ValueError("one-epoch TRAIN order changed")
    return [
        {
            "continuation_step": int(row["step"]),
            "cumulative_step": INHERITED_UPDATES + int(row["step"]),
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
    write(destination / "starting-checkpoint.json", protocol["starting_checkpoint"])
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
            barrier = lifetime_barrier(torch)
            monitor(
                {
                    "stage": "training",
                    "arm": label,
                    "completed": row["continuation_step"],
                    "total": 8192,
                    "post_update_memory_barrier": barrier,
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
            "epochs": 1,
            "inherited_updates": INHERITED_UPDATES,
            "lineage_total_updates": LINEAGE_TOTAL_UPDATES,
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
        "pure_kl" if label == "coverage_endpoint" else label,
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
    memory_path = destination / "memory-observations.jsonl"
    with rows_path.open("x") as stream, memory_path.open("x") as memory:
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
            os.fsync(stream.fileno())
            del row
            barrier = lifetime_barrier(torch)
            memory.write(
                json.dumps(
                    {
                        "candidate": label,
                        "case_index": index + 1,
                        "case_id": case["id"],
                        "barrier": barrier,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            memory.flush()
            os.fsync(memory.fileno())
            monitor(
                {
                    "stage": "evaluation",
                    "candidate": label,
                    "completed": index + 1,
                    "total": 64,
                    "post_case_memory_barrier": barrier,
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
        "memory_observations": guard.binding(memory_path),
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


def source_capture_admission(
    protocol: dict[str, Any], cases: list[dict[str, Any]], output: Path
) -> dict[str, Any]:
    """Bind exact float32 source-capture storage arithmetic before capture."""

    budget = protocol["source_capture_storage_budget"]
    sizes: list[int] = []
    for case in cases:
        prefix_tokens = case.get("render_checks", {}).get("qwen3", {}).get(
            "prefix_tokens"
        )
        shape = [DIMENSIONS["source_layers"], prefix_tokens, DIMENSIONS["source_width"]]
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape):
            raise ValueError("source capture geometry declaration changed")
        sizes.append(shape[0] * shape[1] * shape[2] * budget["bytes_per_source_element"])
    if len(sizes) != 6208:
        raise ValueError("new source capture inventory changed")
    projected = sum(sizes)
    publication_overhead = len(sizes) * budget["publication_overhead_per_capture_bytes"]
    maximum_spool = max(sizes)
    calculated = (
        projected
        + publication_overhead
        + budget["fixed_metadata_allowance_bytes"]
        + maximum_spool
        + budget["checkpoint_output_allowance_bytes"]
        + budget["disk_reserve_bytes"]
    )
    required = max(budget["minimum_free_bytes"], calculated)
    free = shutil.disk_usage(output).free
    receipt = {
        "new_capture_cases": len(cases),
        "projected_source_capture_bytes": projected,
        "maximum_single_capture_spool_bytes": maximum_spool,
        "publication_overhead_bytes": publication_overhead,
        "fixed_metadata_allowance_bytes": budget["fixed_metadata_allowance_bytes"],
        "checkpoint_output_allowance_bytes": budget["checkpoint_output_allowance_bytes"],
        "disk_reserve_bytes": budget["disk_reserve_bytes"],
        "calculated_required_bytes": calculated,
        "minimum_free_bytes": budget["minimum_free_bytes"],
        "required_free_bytes": required,
        "observed_free_bytes": free,
        "admission_passed": free >= required,
        "timing_basis": protocol["source_capture_timing_basis"],
    }
    if not receipt["admission_passed"]:
        raise ValueError("prospective source-capture storage admission failed")
    return receipt


def validate_reused_capture_storage(captures: dict[str, Any]) -> None:
    for case_id, record in captures.items():
        shape = record.get("shape")
        file_record = record.get("file")
        if (
            not isinstance(case_id, str)
            or not isinstance(shape, list)
            or len(shape) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape)
            or not isinstance(file_record, dict)
        ):
            raise ValueError("reused source capture metadata changed")
        payload_bytes = shape[0] * shape[1] * shape[2] * 4
        if not payload_bytes <= file_record.get("bytes", -1) <= payload_bytes + (2 << 20):
            raise ValueError("reused source capture is not float32 payload-sized")


def partition_capture_inventory(
    payload: dict[str, Any], old_capture_index: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reuse_ids = payload.get("capture_reuse_ids")
    training_ids = payload.get("training_ids")
    cases = payload.get("cases")
    if (
        not isinstance(reuse_ids, list)
        or len(reuse_ids) != 2048
        or not isinstance(training_ids, list)
        or training_ids[:2048] != reuse_ids
        or not isinstance(cases, list)
        or not isinstance(old_capture_index, dict)
        or set(old_capture_index) != set(reuse_ids)
    ):
        raise ValueError("reused TRAIN capture inventory changed")
    new_cases = [case for case in cases if case.get("id") not in old_capture_index]
    new_train = [case for case in new_cases if case.get("study_split") == "training"]
    new_dev = [case for case in new_cases if case.get("study_split") == "validation"]
    if len(cases) != 8256 or len(new_cases) != 6208 or len(new_train) != 6144 or len(new_dev) != 64:
        raise ValueError("new source capture inventory changed")
    return dict(old_capture_index), new_cases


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
        candidates = {
            "starting_checkpoint": protocol["starting_checkpoint"],
            "duration_endpoint": protocol["duration_checkpoint"],
            "coverage_endpoint": endpoints["pure_kl"],
        }
        write(
            root / "ENDPOINT-FROZEN.json",
            {
                "unix": time.time(),
                "starting_checkpoint": protocol["starting_checkpoint"],
                "duration_checkpoint": protocol["duration_checkpoint"],
                "duration_adapter_manifest": protocol["duration_adapter_manifest"],
                "endpoints": endpoints,
                "candidates": candidates,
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
                "training_epochs": 1,
                "inherited_updates": INHERITED_UPDATES,
                "lineage_total_updates": LINEAGE_TOTAL_UPDATES,
                "evaluation_rows": 192,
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
            train_captures, new_cases = partition_capture_inventory(
                payload, old_capture_index
            )
            validate_reused_capture_storage(train_captures)
            verify_sources(
                train_captures,
                payload["capture_reuse_ids"],
                output / "source-files-before.json",
            )
            new_train = [case for case in new_cases if case["study_split"] == "training"]
            new_dev = [case for case in new_cases if case["study_split"] == "validation"]
            if len(new_train) != 6144 or len(new_dev) != 64:
                raise ValueError("partitioned source capture inventory changed")
            new_payload = dict(payload)
            new_payload["cases"] = new_cases
            new_payload["case_ids"] = [case["id"] for case in new_cases]
            admission = source_capture_admission(protocol, new_cases, output)
            write(output / "source-capture-admission.json", admission)
            with stage_deadline(protocol["stage_timeout_seconds"]["source"], "source"):
                new_captures = base.capture_sources(
                    protocol,
                    new_payload,
                    manifest,
                    output,
                    torch,
                    transformers,
                    monitor,
                )
            if set(new_captures) != {case["id"] for case in new_cases}:
                raise ValueError("new source capture publication changed")
            captures = {**train_captures, **new_captures}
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
            protocol["training_capture_index"],
            protocol["scale_independent_acceptance"],
            protocol["plan_data_readiness"],
            protocol["prior_generalization_acceptance"],
            protocol["prior_duration_acceptance"],
            protocol["duration_checkpoint"],
            protocol["duration_adapter_manifest"],
            protocol["duration_prefix_reference"],
            protocol["reuse_inventory"],
            protocol["starting_checkpoint"],
        ]:
            check(record)
        write(
            output / "result.json",
            {
                "schema": RESULT_SCHEMA,
                "training_captures_reused": 2048,
                "training_captures_new": 6144,
                "dev_captures": 64,
                "source_captures_new": 6208,
                "source_captures_total": 8256,
                "updates_per_arm": 8192,
                "training_epochs": 1,
                "inherited_updates": INHERITED_UPDATES,
                "lineage_total_updates": LINEAGE_TOTAL_UPDATES,
                "training_arms": 1,
                "dev_cases_per_candidate": 64,
                "evaluation_rows": 192,
                "evaluation_candidates": 3,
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
