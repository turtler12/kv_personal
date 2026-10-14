#!/usr/bin/env python3
"""Public-model capacity ladder for detached receiver-cache mapper VJPs.

This successor preserves v7 public captures/models, placement, mapper arithmetic,
objective, optimizer, BF16 operations, and the one-priming/one-full-update state
machine.  Only the already-qualified detached receiver-cache VJP gradient path
changes.  Success is capacity evidence, not a scientific quality result.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import gc
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

import torch  # noqa: E402
import attention_recompute_v1 as attention_recompute  # noqa: E402
import long_context_runtime_v7 as implementation  # noqa: E402
import run_public_capacity_v7 as predecessor  # noqa: E402
import verify_vjp_qualification_v1 as vjp_verifier  # noqa: E402
import vjp_qualification_runner_v1 as vjp_qualification  # noqa: E402


SCHEMA = "long-context-public-capacity/v8"
ALLOCATOR_ENVIRONMENT = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_VALUE = "expandable_segments:True"
BUDGETS = predecessor.BUDGETS
CHUNK_TOKENS = predecessor.CHUNK_TOKENS
EOS_IDS = predecessor.EOS_IDS
RANDOM_MAPPER_SEED = predecessor.RANDOM_MAPPER_SEED
CAPACITY_V7_SHA256 = "161b7df70a9dbed0bbc09b6e0ec7e5d07c4860379a980e31cbb9a3b2d6a1a9c5"
RUNTIME_V7_SHA256: str | None = "1ff3a2a165135dbf07d155b8a3bac1a1a6b3db58495447f9feee2b222e2ed70a"
VJP_QUALIFICATION_RUNNER_SHA256 = "80d1aeee49d24081624e43c960e667ab662c3ff5452703b6aa5555700336814f"
VERIFY_VJP_QUALIFICATION_SHA256: str | None = (
    "eb2ec9f8f20bd80aea3dd9a47659562f62e4145b9a5103ae7f1b61ed245b9e28"
)
VJP_QUALIFICATION_DONE_SHA256: str | None = (
    "51a0d94b03057ca116294aed3acd99c8714fb988483d7adf45742e30c709e064"
)
PLACEMENT_POLICY = {
    "source_device_map": {"": 0},
    "mapper_device": "cuda:0",
    "target_layer_counts": [10, 12, 12, 12, 12, 11, 11],
    "target_device_map": implementation.contiguous_rebalanced_qwen_device_map(80),
    "embedding_device": 1,
    "norm_and_head_device": 7,
    "contiguous_layer_ranges": True,
    "placement_change_only": True,
    "native_qwen_mlp": True,
    "bf16_reduced_precision_reduction": True,
}
CAPACITY_MATRIX = {
    "budgets": list(BUDGETS),
    "contexts_per_budget": 4,
    "questions_per_context": 8,
    "questions_per_full_update": 32,
    "supervised_tokens_per_full_update": 64,
    "optimizer_steps_per_budget": 2,
    "full_objective_updates_per_budget": 1,
    "canonical_token_chunk_size": 1024,
}
CANONICAL_METHOD = {
    **predecessor.CANONICAL_METHOD,
    "capture_runtime": "long_context_runtime_v7.capture_training_pair_cpu",
    "update_runtime": "long_context_runtime_v7.streamed_four_context_update",
    "receiver_mlp": "unchanged native Qwen2MLP.forward",
    "receiver_cache_gradient": implementation.vjp_policy(),
}
CAPACITY_ONLY = {
    **predecessor.CAPACITY_ONLY,
    "training_admissible": False,
    "fixed_qwen_mlp_chunking": False,
    "allocator_expandable_segments": True,
    "rebalanced_receiver_placement": True,
    "detached_receiver_cache_vjp": True,
}
LIMITATIONS = [
    *predecessor.LIMITATIONS,
    "The separate tiny-model VJP qualification establishes numerical parity; this ladder separately tests full public-model capacity.",
    "The receiver map is fixed before this public ladder; success does not establish scientific quality or a speed comparison.",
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
    """Extend the exact frozen v7 closure with only the VJP successor."""

    sha_value = predecessor.predecessor._sha256_value
    if not all(
        sha_value(value)
        for value in (
            RUNTIME_V7_SHA256,
            VERIFY_VJP_QUALIFICATION_SHA256,
            VJP_QUALIFICATION_RUNNER_SHA256,
        )
    ):
        raise ValueError("capacity v8 dependency source pin is unresolved")
    here = Path(__file__).resolve().parent
    additions = (
        (predecessor, "run_public_capacity_v7.py", CAPACITY_V7_SHA256),
        (implementation, "long_context_runtime_v7.py", RUNTIME_V7_SHA256),
        (
            vjp_qualification,
            "vjp_qualification_runner_v1.py",
            VJP_QUALIFICATION_RUNNER_SHA256,
        ),
        (
            vjp_verifier,
            "verify_vjp_qualification_v1.py",
            VERIFY_VJP_QUALIFICATION_SHA256,
        ),
    )
    for module, name, expected in additions:
        filename = getattr(module, "__file__", None)
        path = Path(filename).resolve() if isinstance(filename, str) else None
        if path is None or path != here / name or training.sha(path) != expected:
            raise ValueError("capacity v8 dependency source origin or bytes differ")
    current_old_sources = predecessor.source_index(
        predecessor.predecessor.source_index()
    )
    if old_sources is not None and dict(old_sources) != current_old_sources:
        raise ValueError("frozen v7 source closure changed")
    sources = {name: dict(value) for name, value in current_old_sources.items()}
    for filename in (
        implementation.__file__,
        vjp_qualification.__file__,
        vjp_verifier.__file__,
        __file__,
    ):
        path = Path(filename).resolve()
        sources[path.name] = {"path": str(path), "sha256": training.sha(path)}
    return dict(sorted(sources.items()))


def verify_execution_policy() -> dict[str, Any]:
    if (
        os.environ.get(ALLOCATOR_ENVIRONMENT) != ALLOCATOR_VALUE
        or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not True
    ):
        raise ValueError("expandable allocator and default BF16 reduction are required")
    return {
        "environment": ALLOCATOR_ENVIRONMENT,
        "value": ALLOCATOR_VALUE,
        "bf16_reduced_precision_reduction": True,
        "empty_cache_between_budgets": False,
    }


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
    implementation.configure_residual_only(mapper)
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
    prefix_tokens: Sequence[int],
) -> dict[str, Any]:
    before = optimizer_summary(optimizer, mapper, expected_step=1, require_gradients=False)
    if moment_storages(optimizer, mapper) != resident_storages:
        raise ValueError("primed AdamW moments were replaced before full backward")
    implementation.reset_vjp_counters()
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
    counters = implementation.vjp_counters()
    vjp_qualification.validate_vjp_counters(
        counters,
        [int(value) for value in prefix_tokens],
        layers=int(target.config.num_hidden_layers),
    )
    after = optimizer_summary(optimizer, mapper, expected_step=2)
    if moment_storages(optimizer, mapper) != resident_storages:
        raise ValueError("AdamW moment storage was replaced during full backward")
    return {
        "metrics": metrics,
        "optimizer_state_before": before,
        "optimizer_state_after": after,
        "primed_moment_storages_retained": True,
        "moments_resident_during_capture_and_backward": True,
        "detached_cache_vjp_policy": implementation.vjp_policy(),
        "detached_cache_vjp_counters": counters,
        "detached_cache_vjp_validated": True,
    }


def verify_loaded_runtime(runtime: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    verify_execution_policy()
    binding = implementation.verify_vjp_runtime(runtime, config)
    if {str(parameter.device) for parameter in runtime.source.parameters()} != {"cuda:0"}:
        raise ValueError("public source parameters must remain on cuda:0")
    if (
        binding.get("actual_target_device_map") != PLACEMENT_POLICY["target_device_map"]
        or binding.get("qwen_mlp", {}).get("chunk_wrapper_installed") is not False
        or binding.get("bf16_reduced_precision_reduction") is not True
        or binding.get("placement_change_only") is not True
        or binding.get("detached_cache_vjp_policy") != implementation.vjp_policy()
    ):
        raise ValueError("native rebalanced VJP receiver binding differs")
    return binding


def static_runtime_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Remove only live execution counters from immutable runtime identity."""

    if "detached_cache_vjp_counters" not in binding:
        raise ValueError("VJP runtime binding lacks live counters")
    result = dict(binding)
    result.pop("detached_cache_vjp_counters")
    return result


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
    vjp_qualification_done: Path,
    vjp_qualification_done_sha256: str,
) -> dict[str, Any]:
    if (
        torch.cuda.is_initialized()
        or training.sha(Path("/etc/machine-id")) != smoke.MACHINE_SHA256
    ):
        raise ValueError("capacity v8 requires original-host pre-CUDA admission")
    execution_policy = verify_execution_policy()
    leases = smoke.verify_leases(os.environ)
    output = smoke.validate_output(output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA device numbering must remain 0..7")

    if (
        not predecessor.predecessor._sha256_value(VJP_QUALIFICATION_DONE_SHA256)
        or vjp_qualification_done_sha256 != VJP_QUALIFICATION_DONE_SHA256
    ):
        raise ValueError("completed VJP qualification DONE pin is unresolved or differs")
    # Replay the canonical proof against its exact v3 closure, then replay the
    # detached-cache VJP proof before extending the frozen v7 source closure.
    canonical_sources = predecessor.predecessor.source_index()
    canonical_proof = predecessor.predecessor.verify_canonical_qualification(
        canonical_qualification_done,
        canonical_qualification_done_sha256,
        canonical_sources,
    )
    vjp_proof = vjp_verifier.verify_vjp_qualification(
        vjp_qualification_done, vjp_qualification_done_sha256
    )
    old_sources = predecessor.source_index(canonical_sources)
    sources = source_index(old_sources)
    if any(
        not Path(item["path"]).is_relative_to(predecessor.predecessor.ROOT)
        for item in sources.values()
    ):
        raise ValueError("capacity helpers must originate in the campaign root")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    numerical["capacity_mapper_seed"] = RANDOM_MAPPER_SEED
    numerical["bf16_reduced_precision_reduction"] = verify_execution_policy()[
        "bf16_reduced_precision_reduction"
    ]
    integration = {
        "canonical_qualification": canonical_proof,
        "vjp_qualification": vjp_proof,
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
            "allocator_policy": {**execution_policy, "set_before_cuda": True},
            "placement_policy": PLACEMENT_POLICY,
            "capacity_matrix": CAPACITY_MATRIX,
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
        event("capacity_public_inventory_started")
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
        event("capacity_public_inventory_completed")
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
        event("capacity_model_load_started")
        runtime = implementation.LongContextRuntime.from_pretrained(
            str(source_model), str(target_model), rank=64, local_files_only=True
        )
        binding = verify_loaded_runtime(runtime, config)
        static_binding = static_runtime_binding(binding)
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
                "placement_policy": PLACEMENT_POLICY,
                **CAPACITY_ONLY,
            },
        )
        event("capacity_model_load_completed")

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
                    reset_peaks()
                    started = time.time()
                    groups = [
                        training.question_batches(case, target_tokenizer, EOS_IDS[0])
                        for case in contexts
                    ]

                    def capture(index: int) -> Mapping[str, torch.Tensor]:
                        phase.update(stage="capture_context", context=index)
                        event("capacity_context_capture_started", budget=budget, context=index)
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
                        event("capacity_context_capture_completed", budget=budget, context=index)
                        return result

                    captures = LazyCaptures(4, capture)
                    update = full_update_with_resident_moments(
                        runtime.mapper,
                        runtime.target,
                        captures,
                        groups,
                        optimizer,
                        resident_storages,
                        [int(case["target_prefix_tokens"]) for case in contexts],
                    )
                    recompute_counters = validate_recompute_counters(
                        attention_recompute.attention_recompute_counters()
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
                        or verify_execution_policy() != execution_policy
                        or static_runtime_binding(
                            verify_loaded_runtime(runtime, config)
                        )
                        != static_binding
                    ):
                        raise ValueError("source, leases or public files changed")
                    return {
                        **update,
                        "cuda_peak_memory": peaks(),
                        "elapsed_seconds": time.time() - started,
                        "attention_recompute_counters": recompute_counters,
                        "attention_recompute_policy": attention_recompute.attention_recompute_policy(),
                        "detached_cache_vjp_policy": implementation.vjp_policy(),
                        "detached_cache_vjp_counters": update[
                            "detached_cache_vjp_counters"
                        ],
                        "placement_policy": PLACEMENT_POLICY,
                        "runtime_binding_unchanged": True,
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
                    "placement_policy": PLACEMENT_POLICY,
                    "capacity_matrix": CAPACITY_MATRIX,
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
        if predecessor.predecessor.verify_canonical_qualification(
            canonical_qualification_done,
            canonical_qualification_done_sha256,
            canonical_sources,
        ) != canonical_proof:
            raise ValueError("canonical qualification evidence changed during capacity")
        if vjp_verifier.verify_vjp_qualification(
            vjp_qualification_done, vjp_qualification_done_sha256
        ) != vjp_proof:
            raise ValueError("VJP qualification evidence changed during capacity")
        if (
            source_index(old_sources) != sources
            or smoke.verify_leases(os.environ) != leases
            or file_stamps(inventory) != stamps
            or verify_execution_policy() != execution_policy
            or static_runtime_binding(verify_loaded_runtime(runtime, config))
            != static_binding
        ):
            raise ValueError("final source, runtime, leases or public files changed")
        done = {
            "schema_version": SCHEMA,
            "status": "complete",
            "capacity_passed": True,
            "optimizer_steps_per_budget": 2,
            "full_objective_updates_per_budget": 1,
            "moment_allocation_policy": "real zero-gradient AdamW step before full backward; state step1 -> step2",
            "completed_budgets": completed,
            "capacity_matrix": CAPACITY_MATRIX,
            "placement_policy": PLACEMENT_POLICY,
            "runtime_binding": binding,
            "detached_cache_vjp_policy": implementation.vjp_policy(),
            "last_detached_cache_vjp_counters": implementation.vjp_counters(),
            "allocator_policy": execution_policy,
            "postrun_source_runtime_leases_verified": True,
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
    parser.add_argument("--vjp-qualification-done", type=Path, required=True)
    parser.add_argument("--vjp-qualification-done-sha256", required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
