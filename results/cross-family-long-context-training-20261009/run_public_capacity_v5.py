#!/usr/bin/env python3
"""Public-model five-budget capacity ladder with fixed-block Qwen MLP execution.

This prospective successor preserves the v3 geometry, mapper arithmetic,
objective, optimizer, placement, and one-priming/one-full-update state machine.
It adds only the admitted expandable-segments allocator policy and the
receiver-local fixed-1024-token Qwen MLP wrapper supplied by runtime v4.
No parent checkpoint or private experiment case is accepted.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import gc
import math
import os
from pathlib import Path
import time
from typing import Any

import torch

import attention_recompute_v1 as attention_recompute
import long_context_runtime_v4 as implementation
import qualify_qwen_mlp_chunk_v1 as mlp_qualification
import qwen_mlp_chunk_v1 as mlp_chunk
import run_public_capacity_v3 as predecessor
import verify_qwen_mlp_qualification_v1 as mlp_verifier


SCHEMA = "long-context-public-capacity/v5"
ALLOCATOR_ENVIRONMENT = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_VALUE = "expandable_segments:True"
BUDGETS = predecessor.BUDGETS
CHUNK_TOKENS = predecessor.CHUNK_TOKENS
EOS_IDS = predecessor.EOS_IDS
RANDOM_MAPPER_SEED = predecessor.RANDOM_MAPPER_SEED
MLP_QUALIFICATION_RUNNER_SHA256 = (
    "a2b6567777f3f2ba1fc37ab6d9f890478ed7a7d816e722a1b027088a25526fda"
)
RUNTIME_V4_SHA256 = "86b5a18058662d5f052cf29b63e8e09e68fd7619785e07068efacf8c75582fcd"
MLP_CHUNK_SHA256 = "ce90353213b4c27ea1a155a80bd76a7d5893e0639e822718dffcd2e73686c3d8"
CANONICAL_METHOD = {
    **predecessor.CANONICAL_METHOD,
    "capture_runtime": "long_context_runtime_v4.capture_training_pair_cpu",
    "update_runtime": "long_context_runtime_v4.streamed_four_context_update",
    "receiver_mlp": "qwen_mlp_chunk_v1 fixed 1024 sequence-token blocks",
}
CAPACITY_ONLY = {
    **predecessor.CAPACITY_ONLY,
    "training_admissible": False,
    "fixed_qwen_mlp_chunking": True,
    "allocator_expandable_segments": True,
}
LIMITATIONS = [
    *predecessor.LIMITATIONS,
    "The MLP operation qualification is a tiny-model numerical check; this ladder alone establishes public-model capacity.",
    "Fixed-block MLP execution is a public runtime memory fix, not scientific tuning.",
]

smoke = predecessor.smoke
training = predecessor.training
preparation = predecessor.preparation
cases_helper = predecessor.cases_helper
read = predecessor.read
digest = predecessor.digest
file_stamps = predecessor.file_stamps
verify_public_inputs = predecessor.verify_public_inputs
scripted_base = predecessor.scripted_base
safe_geometry = predecessor.safe_geometry
LazyCaptures = predecessor.LazyCaptures
tensor_metadata = predecessor.tensor_metadata
prime_optimizer = predecessor.prime_optimizer
moment_storages = predecessor.moment_storages
optimizer_summary = predecessor.optimizer_summary
validate_metrics = predecessor.validate_metrics
validate_recompute_counters = predecessor.validate_recompute_counters
event = predecessor.event
peaks = predecessor.peaks
failure_record = predecessor.failure_record


def source_index(
    old_sources: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, dict[str, str]]:
    """Extend, without replacing, the exact frozen v3 source closure."""

    current_old_sources = predecessor.source_index()
    if old_sources is not None and dict(old_sources) != current_old_sources:
        raise ValueError("frozen v3 source closure changed")
    sources = {
        name: dict(value)
        for name, value in (
            current_old_sources if old_sources is None else old_sources
        ).items()
    }
    here = Path(__file__).resolve().parent
    additions = (
        (implementation, "long_context_runtime_v4.py", RUNTIME_V4_SHA256),
        (mlp_chunk, "qwen_mlp_chunk_v1.py", MLP_CHUNK_SHA256),
        (
            mlp_qualification,
            "qualify_qwen_mlp_chunk_v1.py",
            MLP_QUALIFICATION_RUNNER_SHA256,
        ),
    )
    for module, name, expected in additions:
        filename = getattr(module, "__file__", None)
        path = Path(filename).resolve() if isinstance(filename, str) else None
        if path is None or path != here / name or training.sha(path) != expected:
            raise ValueError("capacity v5 dependency source origin or bytes differ")
        sources[name] = {"path": str(path), "sha256": expected}
    runner = Path(__file__).resolve()
    sources[runner.name] = {"path": str(runner), "sha256": training.sha(runner)}
    verifier = Path(mlp_verifier.__file__).resolve()
    sources[verifier.name] = {"path": str(verifier), "sha256": training.sha(verifier)}
    return dict(sorted(sources.items()))


def capture_case(
    runtime: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    case: Mapping[str, Any],
    *,
    token_chunk_size: int,
) -> dict[str, torch.Tensor]:
    prefix = case["prefix"]
    source_encoding = source_tokenizer(
        prefix, add_special_tokens=False, return_offsets_mapping=True
    )
    target_encoding = target_tokenizer(
        prefix, add_special_tokens=False, return_offsets_mapping=True
    )
    plan = training.token_overlap_plan(
        source_encoding["offset_mapping"],
        target_encoding["offset_mapping"],
        text_length=len(prefix),
    )
    source_ids = torch.tensor(
        [source_encoding["input_ids"]],
        dtype=torch.long,
        device=training._model_input_device(runtime.source),
    )
    target_ids = torch.tensor(
        [target_encoding["input_ids"]],
        dtype=torch.long,
        device=training._model_input_device(runtime.target),
    )
    return implementation.capture_training_pair_cpu(
        runtime.source,
        runtime.target,
        source_ids,
        target_ids,
        plan,
        token_chunk_size=token_chunk_size,
    )


def initialize_random_mapper(mapper: Any) -> dict[str, Any]:
    torch.manual_seed(RANDOM_MAPPER_SEED)
    with torch.no_grad():
        mapper.x_mean.zero_()
        mapper.x_scale.fill_(1.0)
        mapper.y_mean.zero_()
        mapper.y_scale.fill_(1.0)
        mapper.weight.normal_(std=1.0 / math.sqrt(mapper.weight.shape[1]))
        mapper.bias.zero_()
        mapper.down.normal_(std=1.0 / math.sqrt(mapper.down.shape[1]))
        mapper.up.normal_(std=0.01)
    for parameter in mapper.parameters():
        parameter.grad = None
    implementation.predecessor.configure_residual_only(mapper)
    return {
        "initialization": "random-affine-and-residual",
        "seed": RANDOM_MAPPER_SEED,
        "rank": mapper.down.shape[-1],
        "parent_checkpoint_loaded": False,
        "affine_and_down_std": 1.0 / math.sqrt(mapper.weight.shape[1]),
        "up_std": 0.01,
    }


def full_update_with_resident_moments(
    mapper: Any,
    target: Any,
    captures: Any,
    groups: Any,
    optimizer: Any,
    resident_storages: tuple[tuple[Any, ...], ...],
) -> dict[str, Any]:
    before = optimizer_summary(optimizer, mapper, expected_step=1, require_gradients=False)
    if moment_storages(optimizer, mapper) != resident_storages:
        raise ValueError("primed AdamW moments were replaced before full backward")
    result = implementation.streamed_four_context_update(
        mapper,
        target,
        captures,
        groups,
        optimizer,
        token_chunk_size=CHUNK_TOKENS,
        mse_weight=0.05,
        margin_weight=0.1,
        margin=1.0,
        gradient_clip=1.0,
        use_checkpoint=True,
    )
    metrics = asdict(result)
    validate_metrics(metrics)
    after = optimizer_summary(optimizer, mapper, expected_step=2)
    if moment_storages(optimizer, mapper) != resident_storages:
        raise ValueError("AdamW moment storage was replaced during full backward")
    return {
        "metrics": metrics,
        "optimizer_state_before": before,
        "optimizer_state_after": after,
        "primed_moment_storages_retained": True,
        "moments_resident_during_capture_and_backward": True,
    }


def validate_mlp_counters(
    counters: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
    groups: Sequence[Sequence[Any]],
) -> dict[str, int]:
    if len(contexts) != 4 or len(groups) != 4 or any(len(group) != 8 for group in groups):
        raise ValueError("MLP counter geometry differs")
    layers = 80
    prefix_tokens = [int(context["target_prefix_tokens"]) for context in contexts]
    suffix_tokens = [int(question.input_ids.shape[-1]) for group in groups for question in group]
    if any(tokens <= CHUNK_TOKENS for tokens in prefix_tokens) or any(
        tokens <= 0 or tokens > CHUNK_TOKENS for tokens in suffix_tokens
    ):
        raise ValueError("MLP prefill/suffix branch geometry differs")
    expected = {
        "calls": layers * 36,
        "delegated_short_calls": layers * 32,
        "chunked_no_grad_calls": layers * 4,
        "chunked_grad_calls": 0,
        "original_forward_calls": layers
        * (sum(math.ceil(tokens / CHUNK_TOKENS) for tokens in prefix_tokens) + 32),
        "tokens": layers * (sum(prefix_tokens) + sum(suffix_tokens)),
        "max_sequence_tokens": max(prefix_tokens),
    }
    if dict(counters) != expected:
        raise ValueError("Qwen MLP chunking did not cover the exact full update")
    return expected


def verify_loaded_runtime(runtime: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    binding = predecessor.verify_loaded_runtime(runtime, config)
    policy = mlp_chunk.verify_qwen_mlp_chunking(runtime.target)
    if (
        getattr(runtime, "mlp_chunk_provenance", None) != policy
        or policy.get("chunk_tokens") != CHUNK_TOKENS
        or policy.get("modules") != 80
        or policy.get("hooked_modules") != 80
        or policy.get("parameters_unchanged") is not True
        or policy.get("placement_unchanged") is not True
        or policy.get("class_patch_used") is not False
    ):
        raise ValueError("runtime v4 Qwen MLP policy differs")
    return {**binding, "qwen_mlp_chunking": policy}


def execute_budgets(
    output: Path, run_one: Callable[[int], Mapping[str, Any]]
) -> list[dict[str, Any]]:
    completed = []
    for budget in BUDGETS:
        stage = output / f"budget-{budget:05d}"
        stage.mkdir()
        smoke.write_new(
            stage / "RESERVED.json",
            {
                "schema_version": SCHEMA,
                "budget": budget,
                "started": time.time(),
                "campaign_reservation_sha256": training.sha(output / "RESERVED.json"),
                **CAPACITY_ONLY,
            },
        )
        event("capacity_budget_started", budget=budget)
        try:
            report = dict(run_one(budget))
            validate_metrics(report["metrics"])
            report.update(
                schema_version=SCHEMA,
                status="capacity_passed",
                budget=budget,
                reservation_sha256=training.sha(stage / "RESERVED.json"),
                **CAPACITY_ONLY,
            )
            smoke.write_new(stage / "RESULT.json", report)
            done = {
                "schema_version": SCHEMA,
                "status": "complete",
                "budget": budget,
                "result_sha256": training.sha(stage / "RESULT.json"),
                "reservation_sha256": training.sha(stage / "RESERVED.json"),
                "finished": time.time(),
                **CAPACITY_ONLY,
            }
            smoke.write_new(stage / "DONE.json", done)
            completed.append(
                {
                    "budget": budget,
                    "done_sha256": training.sha(stage / "DONE.json"),
                    "result_sha256": done["result_sha256"],
                }
            )
            event("capacity_budget_completed", budget=budget)
        except BaseException as error:
            smoke.write_new(
                stage / "FAILED.json",
                {
                    "schema_version": SCHEMA,
                    "status": "failed",
                    "budget": budget,
                    "reservation_sha256": training.sha(stage / "RESERVED.json"),
                    **failure_record(error),
                    **CAPACITY_ONLY,
                },
            )
            raise
    return completed


def recorded_update(
    stage: Path,
    update: int,
    kind: str,
    run_update: Callable[[], Mapping[str, Any]],
) -> dict[str, Any]:
    folder = stage / f"update-{update:02d}"
    folder.mkdir()
    smoke.write_new(
        folder / "RESERVED.json",
        {
            "schema_version": SCHEMA,
            "update": update,
            "kind": kind,
            "started": time.time(),
            "budget_reservation_sha256": training.sha(stage / "RESERVED.json"),
            **CAPACITY_ONLY,
        },
    )
    try:
        report = dict(run_update())
        report.update(
            schema_version=SCHEMA,
            status="complete",
            update=update,
            kind=kind,
            reservation_sha256=training.sha(folder / "RESERVED.json"),
            **CAPACITY_ONLY,
        )
        smoke.write_new(folder / "RESULT.json", report)
        smoke.write_new(
            folder / "DONE.json",
            {
                "schema_version": SCHEMA,
                "status": "complete",
                "update": update,
                "kind": kind,
                "result_sha256": training.sha(folder / "RESULT.json"),
                "reservation_sha256": training.sha(folder / "RESERVED.json"),
                "finished": time.time(),
                **CAPACITY_ONLY,
            },
        )
        return {
            "report": report,
            "done_sha256": training.sha(folder / "DONE.json"),
            "result_sha256": training.sha(folder / "RESULT.json"),
        }
    except BaseException as error:
        failure = {
            "schema_version": SCHEMA,
            "status": "failed",
            "update": update,
            "kind": kind,
            "reservation_sha256": training.sha(folder / "RESERVED.json"),
            **failure_record(error),
            **CAPACITY_ONLY,
        }
        if torch.cuda.is_initialized():
            try:
                failure["cuda_peak_memory"] = peaks()
            except Exception:
                failure["cuda_peak_memory_unavailable"] = True
        smoke.write_new(folder / "FAILED.json", failure)
        raise


def run(
    *,
    output: Path,
    public_manifest: Path,
    source_model: Path,
    target_model: Path,
    canonical_qualification_done: Path,
    canonical_qualification_done_sha256: str,
    mlp_qualification_done: Path,
    mlp_qualification_done_sha256: str,
) -> dict[str, Any]:
    if (
        os.environ.get(ALLOCATOR_ENVIRONMENT) != ALLOCATOR_VALUE
        or torch.cuda.is_initialized()
        or training.sha(Path("/etc/machine-id")) != smoke.MACHINE_SHA256
    ):
        raise ValueError("capacity v5 requires allocator/original-host pre-CUDA admission")
    leases = smoke.verify_leases(os.environ)
    output = smoke.validate_output(output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA device numbering must remain 0..7")

    # Replay the old qualification against its exact old source inventory
    # before extending the capacity source closure with runtime v4.
    old_sources = predecessor.source_index()
    canonical_proof = predecessor.verify_canonical_qualification(
        canonical_qualification_done,
        canonical_qualification_done_sha256,
        old_sources,
    )
    mlp_proof = mlp_verifier.verify_mlp_qualification(
        mlp_qualification_done, mlp_qualification_done_sha256
    )
    sources = source_index(old_sources)
    if any(not Path(item["path"]).is_relative_to(predecessor.ROOT) for item in sources.values()):
        raise ValueError("capacity helpers must originate in the campaign root")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    numerical["capacity_mapper_seed"] = RANDOM_MAPPER_SEED
    integration = {
        "canonical_qualification": canonical_proof,
        "qwen_mlp_operation_qualification": mlp_proof,
    }
    if training.sha(public_manifest) != training.PUBLIC_MANIFEST_SHA256:
        raise ValueError("pinned public manifest differs")
    output.mkdir()
    smoke.write_new(
        output / "RESERVED.json",
        {
            "schema_version": SCHEMA,
            "status": "reserved",
            "started": time.time(),
            "source_sha256": sources,
            "public_manifest_sha256": training.sha(public_manifest),
            "public_model_paths": {"source": str(source_model), "target": str(target_model)},
            **integration,
            "canonical_method": CANONICAL_METHOD,
            "runtime_versions": versions,
            "numerical_policy": numerical,
            "allocator_policy": {
                "environment": ALLOCATOR_ENVIRONMENT,
                "value": ALLOCATOR_VALUE,
                "set_before_cuda": True,
                "empty_cache_between_budgets": False,
            },
            "budgets": list(BUDGETS),
            "token_chunk_size": CHUNK_TOKENS,
            "leases": leases,
            "limitations": LIMITATIONS,
            **CAPACITY_ONLY,
        },
    )
    phase: dict[str, Any] = {
        "stage": "public_model_rehash",
        "budget": None,
        "update": None,
        "context": None,
    }
    try:
        config, inventory = verify_public_inputs(public_manifest, source_model, target_model)
        stamps = file_stamps(inventory)
        smoke.write_new(
            output / "PUBLIC-INVENTORY.json",
            {
                "schema_version": SCHEMA,
                "public_manifest_sha256": training.sha(public_manifest),
                "inventory": inventory,
                "fresh_content_rehash": True,
                "cuda_initialized": torch.cuda.is_initialized(),
            },
        )
        source_tokenizer, target_tokenizer = preparation.load_tokenizers(
            source_model, target_model, EOS_IDS
        )
        base = scripted_base(target_tokenizer)
        all_cases = {
            budget: cases_helper.extend_training_base(
                base, budget, 0, source_tokenizer, target_tokenizer
            )
            for budget in BUDGETS
        }
        geometry = {
            str(budget): safe_geometry(contexts, budget)
            for budget, contexts in all_cases.items()
        }
        smoke.write_new(
            output / "GEOMETRY.json",
            {
                "schema_version": SCHEMA,
                "geometry": geometry,
                "scripted_base_sha256": digest(base),
                "frozen_before_cuda": not torch.cuda.is_initialized(),
                **CAPACITY_ONLY,
            },
        )
        if torch.cuda.is_initialized():
            raise ValueError("public admission/data construction initialized CUDA")
        phase["stage"] = "public_model_load"
        if torch.cuda.device_count() != 8 or any(
            "A100" not in torch.cuda.get_device_name(index) for index in range(8)
        ):
            raise ValueError("eight admitted A100 GPUs are required")
        runtime = implementation.LongContextRuntime.from_pretrained(
            str(source_model), str(target_model), rank=64, local_files_only=True
        )
        binding = verify_loaded_runtime(runtime, config)
        model_metadata = {
            name: tensor_metadata(getattr(runtime, name)) for name in ("source", "target")
        }
        smoke.write_new(
            output / "MODELS.json",
            {
                "schema_version": SCHEMA,
                "binding": binding,
                "public_inventory_sha256": training.sha(output / "PUBLIC-INVENTORY.json"),
                "parameter_metadata_sha256": digest(model_metadata),
                "model_state_copied_to_cpu": False,
                "attention_recompute": attention_recompute.attention_recompute_registration(),
                "qwen_mlp_chunking": getattr(runtime, "mlp_chunk_provenance"),
                **CAPACITY_ONLY,
            },
        )

        def run_one(budget: int) -> Mapping[str, Any]:
            phase.update(stage="initialize_budget", budget=budget, update=None, context=None)
            gc.collect()
            initialized = initialize_random_mapper(runtime.mapper)
            frozen_mapper = {
                name: value
                for name, value in tensor_metadata(runtime.mapper).items()
                if name not in {"down", "up"}
            }
            optimizer = torch.optim.AdamW(
                [runtime.mapper.down, runtime.mapper.up], **smoke.OPTIMIZER
            )
            contexts = all_cases[budget]
            stage = output / f"budget-{budget:05d}"

            def reset_peaks() -> None:
                for gpu in range(8):
                    torch.cuda.synchronize(gpu)
                    torch.cuda.reset_peak_memory_stats(gpu)

            def priming_update() -> Mapping[str, Any]:
                phase.update(stage="optimizer_state_priming", update=1, context=None)
                reset_peaks()
                started = time.time()
                report = prime_optimizer(optimizer, runtime.mapper)
                for gpu in range(8):
                    torch.cuda.synchronize(gpu)
                return {
                    **report,
                    "cuda_peak_memory": peaks(),
                    "elapsed_seconds": time.time() - started,
                }

            try:
                priming = recorded_update(
                    stage, 1, "zero_gradient_optimizer_priming", priming_update
                )
                resident_storages = moment_storages(optimizer, runtime.mapper)

                def full_update() -> Mapping[str, Any]:
                    phase.update(stage="full_update_with_resident_moments", update=2, context=None)
                    attention_recompute.reset_attention_recompute_counters()
                    mlp_chunk.reset_qwen_mlp_chunk_counters(runtime.target)
                    reset_peaks()
                    started = time.time()
                    groups = [
                        training.question_batches(case, target_tokenizer, EOS_IDS[0])
                        for case in contexts
                    ]

                    def capture(index: int) -> Mapping[str, torch.Tensor]:
                        phase.update(stage="capture_context", context=index)
                        result = capture_case(
                            runtime,
                            source_tokenizer,
                            target_tokenizer,
                            contexts[index],
                            token_chunk_size=CHUNK_TOKENS,
                        )
                        if (
                            result["source"].shape[1]
                            != contexts[index]["target_prefix_tokens"]
                            or result["target"].shape[1]
                            != contexts[index]["target_prefix_tokens"]
                        ):
                            raise ValueError("actual capacity capture length differs")
                        phase["stage"] = "four_context_backward"
                        return result

                    captures = LazyCaptures(4, capture)
                    update = full_update_with_resident_moments(
                        runtime.mapper,
                        runtime.target,
                        captures,
                        groups,
                        optimizer,
                        resident_storages,
                    )
                    recompute_counters = validate_recompute_counters(
                        attention_recompute.attention_recompute_counters()
                    )
                    mlp_counters = validate_mlp_counters(
                        mlp_chunk.qwen_mlp_chunk_counters(runtime.target), contexts, groups
                    )
                    if captures.visited != [0, 1, 2, 3]:
                        raise ValueError("not every capacity context was captured exactly once")
                    current_frozen = {
                        name: value
                        for name, value in tensor_metadata(runtime.mapper).items()
                        if name not in {"down", "up"}
                    }
                    if current_frozen != frozen_mapper or any(
                        parameter.grad is not None
                        for parameter in runtime.mapper.parameters()
                        if not parameter.requires_grad
                    ):
                        raise ValueError("frozen mapper parameters changed")
                    for name in ("source", "target"):
                        model = getattr(runtime, name)
                        if tensor_metadata(model) != model_metadata[name] or any(
                            parameter.grad is not None for parameter in model.parameters()
                        ):
                            raise ValueError("frozen public model metadata or gradients changed")
                    for gpu in range(8):
                        torch.cuda.synchronize(gpu)
                    if (
                        source_index(old_sources) != sources
                        or smoke.verify_leases(os.environ) != leases
                        or file_stamps(inventory) != stamps
                    ):
                        raise ValueError("source, leases or public files changed")
                    return {
                        **update,
                        "cuda_peak_memory": peaks(),
                        "elapsed_seconds": time.time() - started,
                        "attention_recompute_counters": recompute_counters,
                        "attention_recompute_policy": attention_recompute.attention_recompute_policy(),
                        "qwen_mlp_chunk_counters": mlp_counters,
                        "qwen_mlp_chunk_policy": mlp_chunk.verify_qwen_mlp_chunking(
                            runtime.target
                        ),
                        "frozen_model_gradients_absent": True,
                        "frozen_parameter_versions_unchanged": True,
                        "cpu_capture_policy": "on-demand; no capture list; the prior loop item may overlap the next capture",
                        "frozen_parameter_verification": "in-process version/storage metadata; no full-model CPU copy",
                        "model_state_copied_to_cpu": False,
                        "allocator_cache_cleared_between_budgets": False,
                    }

                full = recorded_update(
                    stage,
                    2,
                    "full_four_context_update_with_resident_moments",
                    full_update,
                )
                return {
                    "metrics": full["report"]["metrics"],
                    "geometry": geometry[str(budget)],
                    "random_mapper": initialized,
                    "optimizer": smoke.OPTIMIZER,
                    "optimizer_priming": priming,
                    "full_update": full,
                    "optimizer_steps": 2,
                    "full_objective_updates": 1,
                    "moments_resident_during_capture_and_backward": True,
                    "cuda_peak_memory": full["report"]["cuda_peak_memory"],
                }
            finally:
                for parameter in runtime.mapper.parameters():
                    parameter.grad = None

        completed = execute_budgets(output, run_one)
        if predecessor.verify_canonical_qualification(
            canonical_qualification_done,
            canonical_qualification_done_sha256,
            old_sources,
        ) != canonical_proof:
            raise ValueError("canonical qualification evidence changed during capacity")
        if mlp_verifier.verify_mlp_qualification(
            mlp_qualification_done, mlp_qualification_done_sha256
        ) != mlp_proof:
            raise ValueError("MLP qualification evidence changed during capacity")
        done = {
            "schema_version": SCHEMA,
            "status": "complete",
            "capacity_passed": True,
            "optimizer_steps_per_budget": 2,
            "full_objective_updates_per_budget": 1,
            "moment_allocation_policy": "real zero-gradient AdamW step before full backward; state step1 -> step2",
            "completed_budgets": completed,
            "source_sha256": sources,
            "canonical_method": CANONICAL_METHOD,
            **integration,
            "reservation_sha256": training.sha(output / "RESERVED.json"),
            "public_inventory_sha256": training.sha(output / "PUBLIC-INVENTORY.json"),
            "geometry_sha256": training.sha(output / "GEOMETRY.json"),
            "models_sha256": training.sha(output / "MODELS.json"),
            "finished": time.time(),
            "limitations": LIMITATIONS,
            **CAPACITY_ONLY,
        }
        smoke.write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        failure = {
            "schema_version": SCHEMA,
            "status": "failed",
            "phase": phase,
            "reservation_sha256": training.sha(output / "RESERVED.json"),
            "completed_budget_done_sha256": {
                str(budget): training.sha(output / f"budget-{budget:05d}" / "DONE.json")
                for budget in BUDGETS
                if (output / f"budget-{budget:05d}" / "DONE.json").exists()
            },
            **failure_record(error),
            **CAPACITY_ONLY,
        }
        if torch.cuda.is_initialized():
            try:
                failure["cuda_peak_memory"] = peaks()
            except Exception:
                failure["cuda_peak_memory_unavailable"] = True
        smoke.write_new(output / "FAILED.json", failure)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path, required=True)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--canonical-qualification-done", type=Path, required=True)
    parser.add_argument("--canonical-qualification-done-sha256", required=True)
    parser.add_argument("--mlp-qualification-done", type=Path, required=True)
    parser.add_argument("--mlp-qualification-done-sha256", required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
