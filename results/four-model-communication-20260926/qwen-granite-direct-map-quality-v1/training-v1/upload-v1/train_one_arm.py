"""Run the one authorized direct-map TRAIN960 arm over accepted N helpers."""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence


ARM = "direct_primary_monotone"
ENDPOINT_LABEL = "direct_map_endpoint_03456"
TRAINING_PHASE_SHA256 = (
    "c041ee5b699e117536edbf6c7277b6ba9fd307a47aa601f7a214f57fd7d05172"
)
INITIALIZER_SHA256 = "895a78ff7edee430a6bb16da7736049efec536e5c9d17a6fb5b657532a1295a6"
MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
DIRECT_MAP = (
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
)
SEED = 2026100222
UPDATES = 960
PRIOR_UPDATES = 2496
CUMULATIVE_UPDATES = 3456
SCHEDULE_SHA256 = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class OneArmTrainingError(RuntimeError):
    pass


def _binding(value: Any, label: str) -> Mapping[str, Any]:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value.get("path"), str)
        or type(value.get("bytes")) is not int
        or value["bytes"] <= 0
        or not isinstance(value.get("sha256"), str)
        or len(value["sha256"]) != 64
    ):
        raise OneArmTrainingError(label + " binding changed")
    return value


def validate_inputs(validated: Mapping[str, Any], phase: Any) -> None:
    schedule = validated.get("schedule")
    indexed = validated.get("indexed")
    source_manifest = validated.get("source_manifest")
    if (
        not isinstance(schedule, Sequence)
        or isinstance(schedule, (str, bytes))
        or len(schedule) != UPDATES
        or phase.canonical(schedule) != SCHEDULE_SHA256
        or not isinstance(indexed, Mapping)
        or not isinstance(source_manifest, Mapping)
        or len(source_manifest.get("records", ())) != UPDATES
    ):
        raise OneArmTrainingError(
            "accepted TRAIN960 schedule or source manifest changed"
        )
    case_ids = [str(row.get("case_id")) for row in schedule]
    records = source_manifest["records"]
    if (
        len(set(case_ids)) != UPDATES
        or set(case_ids) != set(indexed)
        or {str(row.get("case_id")) for row in records} != set(case_ids)
        or any(
            int(row.get("step", 0)) != index for index, row in enumerate(schedule, 1)
        )
    ):
        raise OneArmTrainingError("TRAIN960 identity or order changed")
    _binding(validated.get("historical_control"), "historical control")
    for key in ("starting_accepted_stat", "seeded_accepted_stat"):
        if not isinstance(validated.get(key), Mapping):
            raise OneArmTrainingError(key + " is absent")


def checkpoint_payload(
    adapter: Any,
    *,
    phase: Any,
    torch: Any,
    historical_control: Mapping[str, Any],
    initialization_proof: Mapping[str, Any],
    rng_reset_proof: Mapping[str, Any],
) -> dict[str, Any]:
    state = phase._plain_cpu_state(adapter, torch, phase.CONTROL)
    if tuple(int(value) for value in state["selected"].tolist()) != DIRECT_MAP:
        raise OneArmTrainingError("serialized endpoint direct map changed")
    return {
        "schema": "qwen-granite-direct-map-quality-training-checkpoint/v1",
        "label": ENDPOINT_LABEL,
        "step": CUMULATIVE_UPDATES,
        "prior_updates": PRIOR_UPDATES,
        "added_updates": UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "optimizer_steps": UPDATES,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "dimensions": dict(phase.DIMENSIONS),
        "mapping": ARM,
        "mapping_sha256": MAP_SHA256,
        "seed": SEED,
        "objective": "pure_kl",
        "historical_control": dict(_binding(historical_control, "historical control")),
        "initialization_proof": dict(initialization_proof),
        "rng_reset_proof": dict(rng_reset_proof),
        "state_dict": state,
        **FLAGS,
    }


def _validate_initialization_proofs(
    initialization: Mapping[str, Any], rng: Mapping[str, Any]
) -> None:
    selected = initialization.get("selected")
    if (
        initialization.get("schema")
        != "qwen-granite-direct-map-initialization-proof/v1"
        or initialization.get("strict_common_state_loaded") is not True
        or initialization.get("override_stage") != "cpu-before-device-optimizer-forward"
        or initialization.get("changed_state_entries") != ["selected"]
        or not isinstance(selected, Mapping)
        or selected.get("shape") != [40]
        or selected.get("dtype") != "torch.int64"
        or selected.get("device") != "cpu"
        or selected.get("source0_anchor") is not True
        or selected.get("canonical_map_sha256") != MAP_SHA256
    ):
        raise OneArmTrainingError("direct-map initialization proof changed")
    if (
        rng.get("schema") != "qwen-granite-direct-map-rng-reset-proof/v1"
        or rng.get("seed") != SEED
        or rng.get("lifecycle_boundary") != "before-runtime-and-adapter-construction"
    ):
        raise OneArmTrainingError("construction-boundary RNG proof changed")


def _validate_optimizer(optimizer: Any, adapter: Any) -> None:
    groups = getattr(optimizer, "param_groups", None)
    parameters = list(adapter.parameters())
    if not isinstance(groups, list) or len(groups) != 1:
        raise OneArmTrainingError("fresh optimizer groups changed")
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
        raise OneArmTrainingError("fresh AdamW contract changed")


def _validate_pure_kl(measured: Mapping[str, Any], objective_switch: Any) -> None:
    expected = objective_switch.specification("pure_kl_control")
    if (
        measured.get("objective") != expected
        or expected
        != {
            "label": "pure_kl_control",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "normalized_prefix_cache_mse_weight": 0.0,
            "weight_sweep": False,
        }
        or measured.get("cache_supervision_contribution") != 0.0
        or measured.get("objective_arithmetic_raw_equal") is not True
        or measured.get("scored_tokens") != 64
    ):
        raise OneArmTrainingError("pure-KL training proof changed")


def train_one_arm(
    *,
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
    transformers: Any,
    output: Path,
    endpoint_writer: Callable[[Mapping[str, Any], Path], Mapping[str, Any]],
    update_sink: Callable[[Mapping[str, Any]], None],
    resource_sink: Callable[[Mapping[str, Any]], None],
) -> dict[str, Any]:
    """Train exactly one direct-map arm and return metadata-only closure inputs.

    ``validated`` is produced by the future root-owned config validator. Historical
    checkpoints and TRAIN sources are opened only by the accepted N phase helpers.
    The endpoint writer owns the reviewed exclusive torch serialization boundary.
    """

    required = {
        "training_phase",
        "direct_map_initialization",
        "selected_layer_training",
        "mesh_adapter",
        "mesh_rendering",
        "fit_probe",
        "train_core",
        "roster_runtime",
        "continuation_scoring",
        "mesh_architectures",
        "objective_switch",
    }
    if not required <= set(modules):
        raise OneArmTrainingError("accepted helper inventory is incomplete")
    phase = modules["training_phase"]
    initializer = modules["direct_map_initialization"]
    validate_inputs(validated, phase)
    if (
        phase.UPDATES != UPDATES
        or phase.PRIOR_UPDATES != PRIOR_UPDATES
        or phase.CUMULATIVE_UPDATES != CUMULATIVE_UPDATES
        or phase.SCHEDULE_SHA256 != SCHEDULE_SHA256
        or initializer.DIRECT_MAP_SHA256 != MAP_SHA256
    ):
        raise OneArmTrainingError("accepted training constants changed")
    source_rows = {
        str(row["case_id"]): row for row in validated["source_manifest"]["records"]
    }
    arm_dir = output / ARM
    arm_dir.mkdir(parents=False, exist_ok=False)
    runtime = adapter = optimizer = None
    source_payload = source = plan = measured = keepalive = pre_clip = None
    primary: BaseException | None = None
    started = time.perf_counter()
    try:
        roster = modules["roster_runtime"]
        frozen_manifest = validated["frozen_manifest"]

        def construct() -> tuple[Any, Any]:
            target_runtime = modules["selected_layer_training"].build_bf16_runtime(
                frozen_manifest["models"]["granite"],
                torch=torch,
                transformers=transformers,
                rendering=modules["mesh_rendering"],
                roster=roster,
            )
            candidate = (
                modules["mesh_adapter"]
                .PositionAwareAdapter(**phase.DIMENSIONS)
                .to(device="cpu", dtype=torch.float32)
            )
            return target_runtime, candidate

        (runtime, adapter), rng_proof = initializer.reset_rng_then_construct(
            construct, torch=torch, seed=SEED
        )
        roster._validate_execution_domain(torch, runtime.model)
        model_before = modules["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != validated["accepted_target_model_manifest"]:
            raise OneArmTrainingError("accepted Granite manifest changed")
        resource_sink(phase.resource_row(config, torch, f"{ARM}-target-model-loaded"))
        starting_path = phase.stat_check(config["starting_checkpoint"])
        starting_before = phase.verify_stat_identity(
            starting_path, validated["starting_accepted_stat"]
        )
        seeded_path = phase.stat_check(config["seeded_control_checkpoint"])
        seeded_before = phase.verify_stat_identity(
            seeded_path, validated["seeded_accepted_stat"]
        )
        checkpoint, starting_before = phase.load_verified_torch(
            starting_path,
            validated["starting_accepted_stat"],
            torch,
            "fresh 2496 endpoint",
        )
        if (
            checkpoint.get("schema")
            != "qwen-granite-matched-fresh-coverage-training-checkpoint/v1"
            or checkpoint.get("label") != "fresh_coverage_endpoint_02496"
            or checkpoint.get("step") != PRIOR_UPDATES
        ):
            raise OneArmTrainingError("accepted common2496 checkpoint changed")
        initialization_proof = initializer.load_common_state_with_direct_map(
            adapter, checkpoint["state_dict"], torch=torch
        )
        _validate_initialization_proofs(initialization_proof, rng_proof)
        checkpoint = None
        adapter.to("cuda:0", dtype=torch.float32).train()
        if (
            sum(value.numel() for value in adapter.parameters())
            != phase.BASE_PARAMETERS
        ):
            raise OneArmTrainingError("adapter parameter inventory changed")
        optimizer = modules["train_core"].build_optimizer(adapter, torch)
        _validate_optimizer(optimizer, adapter)
        if optimizer.state:
            raise OneArmTrainingError("fresh AdamW did not start empty")
        first_optimizer = None
        for schedule_row in validated["schedule"]:
            if time.perf_counter() - started > config["inner_timeout_seconds"]:
                raise TimeoutError("direct-map training inner deadline exceeded")
            case_id = str(schedule_row["case_id"])
            try:
                case = validated["indexed"][case_id]
                source_payload = phase.load_source(source_rows[case_id], torch)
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
                measured = phase.forward_backward(
                    runtime,
                    adapter,
                    source,
                    plan,
                    rendered,
                    modules,
                    torch,
                    arm=phase.CONTROL,
                    pass_index=1 if schedule_row["step"] == 1 else 2,
                )
                keepalive = measured.pop("_keepalive")
                _validate_pure_kl(measured, modules["objective_switch"])
                pre_clip = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                if not bool(torch.isfinite(pre_clip)):
                    raise OneArmTrainingError("gradient clipping norm is nonfinite")
                pre_clip_value = float(pre_clip.detach().cpu().item())
                measured.update(
                    {
                        "arm": ARM,
                        "objective_arm": phase.CONTROL,
                        "mapping": ARM,
                        "mapping_sha256": MAP_SHA256,
                        "pre_clip_grad_norm": pre_clip_value,
                        "clip_norm": 1.0,
                        "clip_scale": min(1.0, 1.0 / (pre_clip_value + 1e-6)),
                        "clip_applied": pre_clip_value > 1.0,
                        "optimizer_updates": 1,
                    }
                )
                optimizer.step()
                keepalive = pre_clip = None
                source_record = source_rows[case_id]
                phase.verify_stat_identity(
                    Path(str(source_record["file"]["path"])),
                    source_record["stat_identity"],
                )
                resource_sink(
                    phase.resource_row(
                        config, torch, f"{ARM}-update-{schedule_row['step']}"
                    )
                )
                update_sink(phase.training_update_row(schedule_row, measured))
                if schedule_row["step"] == 1:
                    first_optimizer = phase.optimizer_state_proof(
                        optimizer, adapter, torch, 1
                    )
            finally:
                source_payload = source = plan = measured = keepalive = pre_clip = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        final_optimizer = phase.optimizer_state_proof(
            optimizer, adapter, torch, UPDATES
        )
        optimizer.zero_grad(set_to_none=True)
        optimizer = None
        adapter.eval().requires_grad_(False)
        payload = checkpoint_payload(
            adapter,
            phase=phase,
            torch=torch,
            historical_control=validated["historical_control"],
            initialization_proof=initialization_proof,
            rng_reset_proof=rng_proof,
        )
        endpoint = endpoint_writer(payload, arm_dir)
        _binding(endpoint.get("checkpoint"), "new endpoint checkpoint")
        starting_after = phase.verify_stat_identity(
            starting_path, validated["starting_accepted_stat"]
        )
        seeded_after = phase.verify_stat_identity(
            seeded_path, validated["seeded_accepted_stat"]
        )
        if starting_after != starting_before or seeded_after != seeded_before:
            raise OneArmTrainingError("historical checkpoint identity changed")
        model_after = modules["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_after != model_before:
            raise OneArmTrainingError(
                "Granite model changed during direct-map training"
            )
        adapter = None
        gc.collect()
        cleanup = modules["fit_probe"]._cleanup(
            torch, roster, runtime, arm_dir / "cleanup.json"
        )
        runtime = None
        if cleanup.get("strict_zero") is not True:
            raise OneArmTrainingError("direct-map cleanup was not strict zero")
        return {
            "schema": "qwen-granite-direct-map-quality-one-arm-training-result/v1",
            "arm": ARM,
            "objective": "pure_kl",
            "mapping": ARM,
            "mapping_sha256": MAP_SHA256,
            "updates": UPDATES,
            "prior_updates": PRIOR_UPDATES,
            "cumulative_updates": CUMULATIVE_UPDATES,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "endpoints_written": 1,
            "historical_tensor_files_hashed": 0,
            "historical_control": dict(validated["historical_control"]),
            "endpoint": dict(endpoint),
            "optimizer_state_after_first_update": first_optimizer,
            "optimizer_state_final": final_optimizer,
            "rng_reset_proof": rng_proof,
            "initialization_proof": initialization_proof,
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
        if adapter is not None:
            try:
                adapter.to("cpu")
            except BaseException:
                pass
        adapter = None
        gc.collect()
        if runtime is not None:
            try:
                modules["fit_probe"]._cleanup(
                    torch,
                    modules["roster_runtime"],
                    runtime,
                    arm_dir / "cleanup-error.json",
                )
            except BaseException:
                if primary is None:
                    raise
        runtime = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
