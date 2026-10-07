"""Train one independently initialized fresh-map arm for exactly 960 updates."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

UPDATES = 960
SEED = 2026100222
ARMS = (
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
)
MAP_SHA256 = {
    ARMS[0]: "b86162795edf2ca903da3fbcd42915b2d9349868b98d3a82e1a8e72a0e8a9da4",
    ARMS[1]: "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class InitializedArmTrainingError(RuntimeError):
    pass


def _validate_optimizer(optimizer: Any, adapter: Any) -> None:
    groups = getattr(optimizer, "param_groups", None)
    parameters = list(adapter.parameters())
    if not isinstance(groups, list) or len(groups) != 1:
        raise InitializedArmTrainingError("fresh optimizer groups changed")
    group = groups[0]
    if (
        optimizer.__class__.__name__ != "AdamW"
        or [id(value) for value in group.get("params", ())]
        != [id(value) for value in parameters]
        or group.get("lr") != 1e-5
        or group.get("eps") != 1e-6
        or group.get("weight_decay") != 0.01
        or group.get("betas") != (0.9, 0.999)
        or group.get("foreach") is not False
    ):
        raise InitializedArmTrainingError("fresh AdamW contract changed")


def _state_manifest(
    adapter: Any, manifest: Callable[[Any], Mapping[str, Any]]
) -> Mapping[str, Any]:
    value = manifest(adapter)
    if not isinstance(value, Mapping) or not value:
        raise InitializedArmTrainingError("adapter state manifest changed")
    return value


def _optimizer_state_proof(
    phase: Any, optimizer: Any, adapter: Any, torch: Any, arm: str, step: int
) -> dict[str, Any]:
    inherited = phase.optimizer_state_proof(optimizer, adapter, torch, step)
    return {
        **inherited,
        "schema": "qwen-granite-fresh-map-initialization-training-optimizer-state/v1",
        "arm": arm,
        "prior_updates": 0,
        "cumulative_update": step,
    }


def _training_update_row(
    schedule_row: Mapping[str, Any], measured: Mapping[str, Any]
) -> dict[str, Any]:
    step = int(schedule_row["step"])
    if not 1 <= step <= UPDATES:
        raise InitializedArmTrainingError("training step changed")
    return {
        **schedule_row,
        **measured,
        "phase_update": step,
        "prior_updates": 0,
        "cumulative_update": step,
        **FLAGS,
    }


def train_initialized_arm(
    *,
    arm: str,
    adapter: Any,
    initialization_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
    transformers: Any,
    output: Path,
    endpoint_writer: Callable[[Mapping[str, Any], Path], Mapping[str, Any]],
    update_sink: Callable[[Mapping[str, Any]], None],
    resource_sink: Callable[[Mapping[str, Any]], None],
    adapter_manifest: Callable[[Any], Mapping[str, Any]],
) -> dict[str, Any]:
    """Train a reviewed CPU initialized arm without loading a prior endpoint."""

    if arm not in ARMS or MAP_SHA256[arm] != validated["mapping_sha256"][arm]:
        raise InitializedArmTrainingError("arm mapping changed")
    phase = modules["reference_training_phase"]
    pure_kl = modules["pure_kl_training"]
    required = {
        "reference_training_phase",
        "pure_kl_training",
        "selected_layer_training",
        "mesh_adapter",
        "mesh_rendering",
        "fit_probe",
        "train_core",
        "roster_runtime",
        "continuation_scoring",
        "mesh_architectures",
    }
    if not required <= set(modules):
        raise InitializedArmTrainingError("training module inventory changed")
    schedule: Sequence[Mapping[str, Any]] = validated["schedule"]
    source_rows = {
        str(row["case_id"]): row
        for row in validated["training_source_manifest"]["records"]
    }
    if len(schedule) != UPDATES or len(source_rows) != UPDATES:
        raise InitializedArmTrainingError("TRAIN960 inventory changed")
    if _state_manifest(adapter, adapter_manifest) != initialization_manifest:
        raise InitializedArmTrainingError("initialized arm changed before training")

    arm_dir = output / arm
    arm_dir.mkdir(parents=False, exist_ok=False)
    runtime = optimizer = None
    source_payload = source = plan = measured = keepalive = pre_clip = None
    primary: BaseException | None = None
    started = time.perf_counter()
    model_before: Mapping[str, Any] | None = None
    try:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        roster = modules["roster_runtime"]
        runtime = modules["selected_layer_training"].build_bf16_runtime(
            validated["frozen_manifest"]["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=modules["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        model_before = modules["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != validated["accepted_target_model_manifest"]:
            raise InitializedArmTrainingError("accepted Granite manifest changed")
        resource_sink(phase.resource_row(config, torch, f"{arm}-target-model-loaded"))
        adapter.to("cuda:0", dtype=torch.float32).train()
        optimizer = modules["train_core"].build_optimizer(adapter, torch)
        _validate_optimizer(optimizer, adapter)
        if optimizer.state:
            raise InitializedArmTrainingError("fresh AdamW did not start empty")
        first_optimizer = None
        for schedule_row in schedule:
            if time.perf_counter() - started > config["inner_timeout_seconds"]:
                raise TimeoutError("fresh-map arm inner deadline exceeded")
            case_id = str(schedule_row["case_id"])
            try:
                case = validated["indexed"][case_id]
                source_record = source_rows[case_id]
                source_payload = phase.load_source(source_record, torch)
                rendered = modules["fit_probe"]._render(
                    runtime, case, modules["mesh_rendering"]
                )
                source = source_payload["source"].to("cuda:0")
                plan = modules["mesh_rendering"].alignment_plan(
                    source_payload["source_geometry"],
                    rendered["geometry"],
                    device="cuda:0",
                )
                optimizer.zero_grad(set_to_none=True)
                measured = pure_kl.forward_backward_pure_kl(
                    runtime,
                    adapter,
                    source,
                    plan,
                    rendered,
                    modules,
                    torch,
                    arm=arm,
                    pass_index=1 if schedule_row["step"] == 1 else 2,
                )
                keepalive = measured.pop("_keepalive")
                if (
                    measured.get("loss_raw_equal_kl") is not True
                    or measured.get("teacher_use_cache") is not False
                    or measured.get("teacher_cache_materialized") is not False
                    or measured.get("native_prefix_content_used") is not False
                    or measured.get("cache_mse_computed") is not False
                    or measured.get("cache_supervision_contribution") != 0.0
                ):
                    raise InitializedArmTrainingError("pure-KL proof changed")
                pre_clip = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                if not bool(torch.isfinite(pre_clip)):
                    raise InitializedArmTrainingError("gradient clipping changed")
                pre_clip_value = float(pre_clip.detach().cpu().item())
                if not math.isfinite(pre_clip_value):
                    raise InitializedArmTrainingError("gradient clipping is nonfinite")
                measured.update(
                    {
                        "arm": arm,
                        "mapping_sha256": MAP_SHA256[arm],
                        "pre_clip_grad_norm": pre_clip_value,
                        "clip_norm": 1.0,
                        "clip_scale": min(1.0, 1.0 / (pre_clip_value + 1e-6)),
                        "clip_applied": pre_clip_value > 1.0,
                        "optimizer_updates": 1,
                    }
                )
                optimizer.step()
                keepalive = pre_clip = None
                phase.verify_stat_identity(
                    Path(str(source_record["file"]["path"])),
                    source_record["stat_identity"],
                )
                resource_sink(
                    phase.resource_row(
                        config, torch, f"{arm}-update-{schedule_row['step']}"
                    )
                )
                update_sink(_training_update_row(schedule_row, measured))
                if schedule_row["step"] == 1:
                    first_optimizer = _optimizer_state_proof(
                        phase, optimizer, adapter, torch, arm, 1
                    )
            finally:
                source_payload = source = plan = measured = keepalive = pre_clip = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        final_optimizer = _optimizer_state_proof(
            phase, optimizer, adapter, torch, arm, UPDATES
        )
        optimizer.zero_grad(set_to_none=True)
        optimizer = None
        adapter.eval().requires_grad_(False)
        final_manifest = _state_manifest(adapter, adapter_manifest)
        payload = {
            "schema": "qwen-granite-fresh-map-initialization-training-checkpoint/v1",
            "label": f"{arm}_endpoint_00960",
            "arm": arm,
            "mapping_sha256": MAP_SHA256[arm],
            "step": UPDATES,
            "state_dict": {
                name: value.detach().to("cpu")
                for name, value in adapter.state_dict().items()
            },
            "adapter_manifest": final_manifest,
            "initialization_manifest": dict(initialization_manifest),
            "optimizer_steps": UPDATES,
            "fresh_optimizer": True,
            **FLAGS,
        }
        model_after = modules["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_after != model_before:
            raise InitializedArmTrainingError("Granite model changed during training")
        adapter.to("cpu")
        gc.collect()
        cleanup = modules["fit_probe"]._cleanup(
            torch, roster, runtime, arm_dir / "cleanup.json"
        )
        runtime = None
        if cleanup.get("strict_zero") is not True:
            raise InitializedArmTrainingError("arm cleanup was not strict zero")
        resource_sink(phase.resource_row(config, torch, f"{arm}-completed"))
        if model_before is None:
            raise InitializedArmTrainingError("recipient manifest was not captured")
        endpoint = endpoint_writer(payload, arm_dir)
        return {
            "schema": "qwen-granite-fresh-map-initialization-arm-training-result/v1",
            "arm": arm,
            "mapping_sha256": MAP_SHA256[arm],
            "updates": UPDATES,
            "optimizer_steps": UPDATES,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "endpoints_written": 1,
            "historical_tensor_files_hashed": 0,
            "training_capture_files_statted": 960,
            "endpoint": dict(endpoint),
            "optimizer_state_after_first_update": first_optimizer,
            "optimizer_state_final": final_optimizer,
            "initialization_manifest": dict(initialization_manifest),
            "final_manifest": dict(final_manifest),
            "model_before": dict(model_before),
            "model_after": dict(model_after),
            "strict_zero_cleanup": True,
            "training_seconds": time.perf_counter() - started,
            **FLAGS,
        }
    except BaseException as error:
        primary = error
        raise
    finally:
        source_payload = source = plan = measured = keepalive = pre_clip = optimizer = (
            None
        )
        del keepalive
        gc.collect()
        if runtime is not None:
            try:
                modules["fit_probe"]._cleanup(
                    torch, modules["roster_runtime"], runtime, arm_dir / "cleanup.json"
                )
            except BaseException as cleanup_error:
                if primary is None:
                    raise
                if hasattr(primary, "add_note"):
                    primary.add_note(
                        f"secondary cleanup failure: {type(cleanup_error).__name__}: {cleanup_error}"
                    )
