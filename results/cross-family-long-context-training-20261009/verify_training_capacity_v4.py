#!/usr/bin/env python3
"""Fail-closed verifier for the public capacity-v9 terminal evidence.

The public capacity run is a prerequisite for training admission, not a quality
result.  Its terminal DONE digest is intentionally unresolved until the full
ladder completes, so ``verify_training_capacity`` cannot admit a run yet.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping


SCHEMA = "long-context-public-capacity/v9"
CAPACITY_RUNNER_SHA256: str | None = "a9fce41a83bf8f7814855b5e9117f93bb16cce42d4a549c31c5ad663b21d4882"
CAPACITY_SOURCE_MANIFEST_SHA256: str | None = "dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858"
RUNTIME_V6_SHA256 = "08983e8f1743dde85a4d7ad5b34849ab3074bfd5406037b4e8f119041498779a"
CAPACITY_V7_SHA256 = "161b7df70a9dbed0bbc09b6e0ec7e5d07c4860379a980e31cbb9a3b2d6a1a9c5"
RUNTIME_V7_SHA256 = "1ff3a2a165135dbf07d155b8a3bac1a1a6b3db58495447f9feee2b222e2ed70a"
VJP_QUALIFICATION_RUNNER_SHA256 = "80d1aeee49d24081624e43c960e667ab662c3ff5452703b6aa5555700336814f"
VERIFY_VJP_QUALIFICATION_SHA256: str | None = "8c2da292a0c38d04697b76eacae2dd179b25d0efa7650368a52f9c1339566c7a"
VJP_QUALIFICATION_DONE_SHA256: str | None = "51a0d94b03057ca116294aed3acd99c8714fb988483d7adf45742e30c709e064"
FROZEN_CAPACITY_V3_SOURCES = {
    "NUMERICAL-METHOD-v2.md": "c496d155fc9fbc0c56ecc13a0378502463d1ff5ed8f08792e28386633f26b51a",
    "attention_recompute_v1.py": "1e6054688156ebcd0cbe54ba07aaab5e0174e24ac588be1e161f3b809981dde3",
    "canonical_mapper.py": "986de00fe88b40fa877a22658ac3bfb3be717fa048e8d845bbf0b0dc934d45dd",
    "canonical_qualification_policy.json": "e6b21307e7dd4d8858913cfc6d92333f3287d43f53e0324da5919a21793ee290",
    "canonical_qualification_policy_v2.json": "71d84212e2e7b71cdb902f08fa8533981c66e9304503a1fa94e2b300c34251f3",
    "canonical_qualification_policy_v3.json": "0680967e52cbaad281b2fcd7861a17f8652cb3645cc378ff095c2874307f2498",
    "canonical_qualification_runner.py": "d92b3f29abe973588a4c487c8afeeccddd2e3ad3bde90b026b14476bc0f4f2e2",
    "canonical_qualification_runner_v2.py": "40986a6c3308587a2c6fa84dbb5f2558e13ac0647dff338399b23393bfe7feef",
    "canonical_qualification_runner_v3.py": "4e90a729b26b582b35e3a5f3839a6602414478c1e69f26d6b5e75bfb6f7c5f69",
    "cross_family_alignment_fast.py": "112e25621400919c1a8bbd1d37f13d37ff84c8191d3c7385f413e03c3e8f8bf2",
    "cross_family_multigpu.py": "0b8b851da77f2a998543ebca55f967644cf02cd5f64e72e743db9f1b003186d6",
    "cross_family_prefill.py": "7d806b59b98a90b94541538e634229170243e12e37adcd428eba36df53b1d32c",
    "cross_family_training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "diagnose_sdpa_checkpoint_v1.py": "edd5de4c43051d3ad85fa7a166d99e30f362cb769f924113e76857b43d52e51d",
    "gpu_parity_diagnostic.py": "a7eda431b6bca3c17dcd5a69cb4a4b3915b6686eafd1fc1bb4f2f912dcf09c0b",
    "gpu_parity_smoke.py": "a4ba35a735af48ed78bc6443ee23f07a3e7461474dd8428ddb1da6311ad3c354",
    "hardest_record_color_objective_v1.py": "7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def",
    "long_context_runtime.py": "b429213ddcdeaba563968e7efcf7d8af379984235769e44521699a91f0c0c31e",
    "long_context_runtime_v2.py": "10ed1dba10a61a3df2e3a45f2b3eefcdd914ee55754c325dd9ae190c70eeb9a6",
    "long_context_runtime_v3.py": "b60182c27abfe925aa36f2d3e9a80fd9a6ffe5afa149a772df564fe48fb9bc65",
    "numerical_qualification_policy.json": "2cb76314ea8c401b8fc0403622ab7653939142c4f7aaa29b49790e19c53c7d61",
    "numerical_qualification_runner.py": "37ffd92db15d0aeb1571d8655dad894fdad7506e2753062ec8fcc3b3d7f15dfb",
    "prepare_campaign.py": "b4534aacd9215af22be91ec5d78f8c7674725867804009312661dac2b4006e25",
    "prepare_cases.py": "21c7d8b2b102a09130288c80d055a3c78206854397f385f90768cf09ab95616c",
    "run_public_capacity.py": "fd7dc59397aee523bfb07b8e96242f945fc6e3d9dac2182b5c68bfc2ef98d033",
    "run_public_capacity_v2.py": "1ba348f89694b117bde7be61193efa3cae2dc55485e5b5c7f98443edacdd3164",
    "run_public_capacity_v3.py": "909f0a2a85b402c33ea30948393d29d659c2f6a6066c6fc228a01bae2d7d0263",
    "run_training.py": "fd2f639d4159aa20755a2fe86173bd4869a8f618c46c64e04876e63b2a54c08b",
    "streamed_mapper.py": "b1324b61b5f1897c73a8a62c94a342ef40386631306cf080673e875b94088bf1",
    "test_hardest_record_color_objective_v1.py": "b33a03672242cd89f50887f28d5a134703502285e28be8564d28667d3888f6ed",
}
CANONICAL_QUALIFICATION_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
CAPACITY_V8_SHA256 = "8d32dee3ebdbe63c8c970622580838c86e870a67200be2f84eb72613d699ca32"
VERIFY_VJP_QUALIFICATION_V1_SHA256 = "eb2ec9f8f20bd80aea3dd9a47659562f62e4145b9a5103ae7f1b61ed245b9e28"
CAPACITY_DONE_SHA256: str | None = None
BUDGETS = (8192, 16384, 32768, 49152, 65536)
CAPACITY_ONLY = {
    "capacity_only": True,
    "scientific_quality_result": False,
    "parent_checkpoint_loaded": False,
    "experiment_split_read": False,
    "synthetic_cases_from_this_script_only": True,
    "canonical_method_only": True,
    "legacy_parity_claimed": False,
    "attention_recompute_enabled": True,
    "training_admissible": False,
    "fixed_qwen_mlp_chunking": False,
    "allocator_expandable_segments": True,
    "rebalanced_receiver_placement": True,
    "detached_receiver_cache_vjp": True,
}
VJP_POLICY = {
    "schema": "scale72-detached-receiver-cache-vjp/v1",
    "receiver_cache": "detached-bf16-key-value-leaves",
    "receiver_backward": "autograd-grad-cache-leaves-only",
    "cotangent_storage": "detached-cpu-original-dtype",
    "mapper_replay": "exact-canonical-mapper-to-kv-transform",
    "replay_order": "reverse-layer-reverse-token-chunk",
    "token_chunk_size": 1024,
    "max_live_mapper_chunk_graphs": 1,
    "source_offload": False,
    "model_placement_change": False,
    "native_baseline_change": False,
}
TARGET_RUNTIME_CONFIG = {
    "max_position_embeddings": 65536,
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 32768,
    },
}
ALLOCATOR_POLICY = {
    "environment": "PYTORCH_CUDA_ALLOC_CONF",
    "value": "expandable_segments:True",
    "bf16_reduced_precision_reduction": True,
    "empty_cache_between_budgets": False,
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


def rebalanced_target_device_map() -> dict[str, int]:
    result = {"model.embed_tokens": 1}
    start = 0
    for device, count in zip(range(1, 8), (10, 12, 12, 12, 12, 11, 11), strict=True):
        for layer in range(start, start + count):
            result[f"model.layers.{layer}"] = device
        start += count
    result.update({"model.norm": 7, "lm_head": 7})
    return result


PLACEMENT_POLICY = {
    "source_device_map": {"": 0},
    "mapper_device": "cuda:0",
    "target_layer_counts": [10, 12, 12, 12, 12, 11, 11],
    "target_device_map": rebalanced_target_device_map(),
    "embedding_device": 1,
    "norm_and_head_device": 7,
    "contiguous_layer_ranges": True,
    "placement_change_only": True,
    "native_qwen_mlp": True,
    "bf16_reduced_precision_reduction": True,
}
CANONICAL_METHOD = {
    "name": "fixed-token-block-v2",
    "block_tokens": 1024,
    "block_origin": 0,
    "tail_padding": "raw BF16 zeros before FP32 normalization; padding discarded",
    "legacy_parity_claimed": False,
    "reference_tie_rule": "lowest sorted negative token ID",
    "capture_runtime": "long_context_runtime_v7.capture_training_pair_cpu",
    "update_runtime": "long_context_runtime_v7.streamed_four_context_update",
    "target_attention": "attention_recompute_v1.sdpa_recompute_kv_forward",
    "checkpoint_boundary": "attention-interface-after-cache-update",
    "receiver_mlp": "unchanged native Qwen2MLP.forward",
    "receiver_cache_gradient": VJP_POLICY,
}
QUALIFIED_CANONICAL_METHOD = {
    key: value for key, value in CANONICAL_METHOD.items()
    if key not in {"receiver_mlp", "receiver_cache_gradient"}
}
QUALIFIED_CANONICAL_METHOD.update(
    capture_runtime="long_context_runtime_v3.capture_training_pair_cpu",
    update_runtime="long_context_runtime_v3.streamed_four_context_update",
)
SHARED_HELPERS = {
    "canonical_mapper.py": "canonical_mapper.py",
    "long_context_runtime_v6.py": "long_context_runtime_v6.py",
    "long_context_runtime_v7.py": "long_context_runtime_v7.py",
    "attention_recompute_v1.py": "attention_recompute_v1.py",
    "cross_family_alignment_fast.py": "research/router/research/real_kv_transfer/cross_family_alignment_fast.py",
    "cross_family_multigpu.py": "research/router/research/real_kv_transfer/cross_family_multigpu.py",
    "cross_family_prefill.py": "research/router/research/real_kv_transfer/cross_family_prefill.py",
    "cross_family_training.py": "research/router/research/real_kv_transfer/cross_family_training.py",
}
PROHIBITED_SOURCES = {"qwen_mlp_chunk_v1.py", "qualify_qwen_mlp_chunk_v1.py", "qualify_qwen_mlp_chunk_v2.py"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def _finite_nonnegative(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _source_digests(value: Any) -> dict[str, str]:
    """Validate historical source paths without equating them to local paths."""

    require(isinstance(value, dict) and bool(value), "capacity source inventory is absent")
    result: dict[str, str] = {}
    for name, record in value.items():
        require(
            isinstance(name, str)
            and isinstance(record, dict)
            and set(record) == {"path", "sha256"}
            and isinstance(record["path"], str)
            and Path(record["path"]).is_absolute()
            and Path(record["path"]).name == name
            and is_sha256(record["sha256"]),
            "capacity historical source entry differs",
        )
        result[name] = record["sha256"]
    return result


def _check_capacity_only(value: Mapping[str, Any]) -> None:
    require(all(value.get(key) is expected for key, expected in CAPACITY_ONLY.items()), "capacity-only flags differ")


def expected_capacity_sources() -> dict[str, str]:
    require(is_sha256(CAPACITY_RUNNER_SHA256) and is_sha256(VERIFY_VJP_QUALIFICATION_SHA256),
            "capacity VJP source pins are unresolved")
    assert isinstance(CAPACITY_RUNNER_SHA256, str)
    assert isinstance(VERIFY_VJP_QUALIFICATION_SHA256, str)
    return {
        **FROZEN_CAPACITY_V3_SOURCES,
        "long_context_runtime_v6.py": RUNTIME_V6_SHA256,
        "run_public_capacity_v7.py": CAPACITY_V7_SHA256,
        "long_context_runtime_v7.py": RUNTIME_V7_SHA256,
        "vjp_qualification_runner_v1.py": VJP_QUALIFICATION_RUNNER_SHA256,
        "verify_vjp_qualification_v1.py": VERIFY_VJP_QUALIFICATION_V1_SHA256,
        "run_public_capacity_v8.py": CAPACITY_V8_SHA256,
        "verify_vjp_qualification_v2.py": VERIFY_VJP_QUALIFICATION_SHA256,
        "run_public_capacity_v9.py": CAPACITY_RUNNER_SHA256,
    }


def validate_vjp_counters(value: Any, prefix_tokens: Any) -> dict[str, int]:
    """Independently count all 80-layer receiver leaves and canonical replays."""

    require(isinstance(prefix_tokens, list) and len(prefix_tokens) == 4
            and all(type(length) is int and length > 0 for length in prefix_tokens),
            "VJP counters require exact four-context prefix geometry")
    chunks = 8 * 80 * sum((length + 1023) // 1024 for length in prefix_tokens)
    expected = {
        "receiver_backward_calls": 32,
        "receiver_leaf_groups": 2560,
        "receiver_leaf_tensors": 5120,
        "cotangent_tensors_cpu": 5120,
        "mapper_replay_chunks": chunks,
        "mapper_vjp_calls": chunks,
        "live_mapper_chunks": 0,
        "max_live_mapper_chunks": 1,
    }
    require(isinstance(value, dict) and value == expected
            and all(type(count) is int for count in value.values()),
            "VJP execution did not cover every receiver leaf and bounded canonical replay")
    return dict(value)


def validate_vjp_policy(value: Any) -> None:
    require(isinstance(value, dict) and value == VJP_POLICY
            and all(type(value[key]) is type(expected) for key, expected in VJP_POLICY.items()),
            "detached-cache VJP policy differs")


def _verify_update(folder: Path, *, budget: int, update: int, kind: str, stage_sha256: str) -> Mapping[str, Any]:
    require(not (folder / "FAILED.json").exists(), "capacity update did not complete cleanly")
    for name in ("RESERVED.json", "RESULT.json", "DONE.json"):
        path = folder / name
        require(path.is_file() and not path.is_symlink(), "capacity update receipt is absent")
    reserved, result, done = (read(folder / name) for name in ("RESERVED.json", "RESULT.json", "DONE.json"))
    require(
        reserved.get("schema_version") == SCHEMA
        and reserved.get("update") == update
        and reserved.get("kind") == kind
        and reserved.get("budget_reservation_sha256") == stage_sha256,
        "capacity update reservation differs",
    )
    for value in (reserved, result, done):
        _check_capacity_only(value)
    require(
        result.get("schema_version") == SCHEMA
        and result.get("status") == "complete"
        and result.get("update") == update
        and result.get("kind") == kind
        and result.get("reservation_sha256") == sha(folder / "RESERVED.json")
        and done.get("schema_version") == SCHEMA
        and done.get("status") == "complete"
        and done.get("update") == update
        and done.get("kind") == kind
        and done.get("result_sha256") == sha(folder / "RESULT.json")
        and done.get("reservation_sha256") == sha(folder / "RESERVED.json"),
        "capacity update terminal chain differs",
    )
    return result


_ATTENTION_COUNTERS = {
    "wrapper_calls", "masked_calls", "delegated_calls", "checkpointed_calls",
    "kernel_forward_calls", "kernel_recompute_calls",
}


def _verify_attention_execution(value: Any, *, module_sha256: str) -> None:
    """Bind live v3 SDPA-recompute counters and the cache-safe mask path."""

    require(isinstance(value, dict) and set(value) == _ATTENTION_COUNTERS,
            "capacity attention recompute counter inventory differs")
    require(all(type(count) is int and count >= 0 for count in value.values()),
            "capacity attention recompute counters are invalid")
    checkpointed = 4 * 8 * 80
    delegated = 4 * 80
    require(
        value == {
            "wrapper_calls": checkpointed + delegated,
            "masked_calls": checkpointed,
            "delegated_calls": delegated,
            "checkpointed_calls": checkpointed,
            "kernel_forward_calls": checkpointed,
            "kernel_recompute_calls": checkpointed,
        },
        "capacity attention recompute did not cover the exact masked full update",
    )


def _verify_attention_policy(value: Any, *, module_sha256: str) -> None:
    require(isinstance(value, dict), "capacity attention recompute policy is absent")
    required = {
        "schema": "scale72-attention-recompute-policy/v1",
        "alias": "sdpa_recompute_kv",
        "transformers_version": "4.57.3",
        "checkpoint_use_reentrant": False,
        "checkpoint_boundary": "attention-interface-after-cache-update",
        "dropout": 0.0,
        "scope": "qwen-target-only",
        "module_source_sha256": module_sha256,
    }
    require(all(value.get(key) == expected for key, expected in required.items())
            and is_sha256(value.get("kernel_source_sha256"))
            and value.get("kernel") == "transformers.integrations.sdpa_attention.sdpa_attention_forward",
            "capacity attention recompute policy/mask path differs")


def _verify_budget(root: Path, *, budget: int, campaign_reservation_sha256: str, attention_module_sha256: str,
                   expected_geometry: Mapping[str, Any] | None = None) -> dict[str, str]:
    stage = root / f"budget-{budget:05d}"
    require(stage.is_dir() and not (stage / "FAILED.json").exists(), "capacity budget did not complete cleanly")
    for name in ("RESERVED.json", "RESULT.json", "DONE.json"):
        require((stage / name).is_file() and not (stage / name).is_symlink(), "capacity budget receipt is absent")
    reserved, result, done = (read(stage / name) for name in ("RESERVED.json", "RESULT.json", "DONE.json"))
    _check_capacity_only(reserved)
    _check_capacity_only(result)
    _check_capacity_only(done)
    require(
        reserved.get("schema_version") == SCHEMA
        and reserved.get("budget") == budget
        and reserved.get("campaign_reservation_sha256") == campaign_reservation_sha256
        and result.get("schema_version") == SCHEMA
        and result.get("status") == "capacity_passed"
        and result.get("budget") == budget
        and result.get("reservation_sha256") == sha(stage / "RESERVED.json")
        and done.get("schema_version") == SCHEMA
        and done.get("status") == "complete"
        and done.get("budget") == budget
        and done.get("result_sha256") == sha(stage / "RESULT.json")
        and done.get("reservation_sha256") == sha(stage / "RESERVED.json"),
        "capacity budget terminal chain differs",
    )
    priming = _verify_update(
        stage / "update-01",
        budget=budget,
        update=1,
        kind="zero_gradient_optimizer_priming",
        stage_sha256=sha(stage / "RESERVED.json"),
    )
    full = _verify_update(
        stage / "update-02",
        budget=budget,
        update=2,
        kind="full_four_context_update_with_resident_moments",
        stage_sha256=sha(stage / "RESERVED.json"),
    )
    for name, receipt, report in (
        ("optimizer_priming", priming, priming),
        ("full_update", full, full),
    ):
        bound = result.get(name)
        update_folder = stage / ("update-01" if name == "optimizer_priming" else "update-02")
        require(
            isinstance(bound, dict)
            and set(bound) == {"report", "done_sha256", "result_sha256"}
            and bound["report"] == receipt
            and bound["done_sha256"] == sha(update_folder / "DONE.json")
            and bound["result_sha256"] == sha(update_folder / "RESULT.json"),
            "capacity stage result is not bound to update receipts",
        )
    _verify_attention_execution(full.get("attention_recompute_counters"), module_sha256=attention_module_sha256)
    _verify_attention_policy(full.get("attention_recompute_policy"), module_sha256=attention_module_sha256)
    require(full.get("frozen_model_gradients_absent") is True
            and full.get("frozen_parameter_versions_unchanged") is True
            and full.get("model_state_copied_to_cpu") is False,
            "capacity v9 frozen-model execution evidence differs")
    require(
        full.get("placement_policy") == PLACEMENT_POLICY
        and full.get("runtime_binding_unchanged") is True
        and full.get("allocator_cache_cleared_between_budgets") is False
        and result.get("placement_policy") == PLACEMENT_POLICY
        and result.get("capacity_matrix") == CAPACITY_MATRIX,
        "capacity rebalanced placement or allocator execution differs",
    )
    before, after = full.get("optimizer_state_before"), full.get("optimizer_state_after")
    metrics = full.get("metrics")
    require(
        priming.get("method") == "real-zero-gradient-adamw-step"
        and priming.get("optimizer_step") == 1
        and priming.get("zero_moments_verified") is True
        and priming.get("model_forward_or_backward_performed") is False
        and result.get("optimizer_steps") == 2
        and result.get("full_objective_updates") == 1
        and result.get("moments_resident_during_capture_and_backward") is True
        and result.get("metrics") == full.get("metrics")
        and result.get("cuda_peak_memory") == full.get("cuda_peak_memory")
        and full.get("primed_moment_storages_retained") is True
        and full.get("moments_resident_during_capture_and_backward") is True
        and isinstance(before, dict)
        and isinstance(after, dict)
        and before.get("state_entries") == after.get("state_entries") == 2
        and before.get("moment_bytes", 0) > 0
        and after.get("moment_bytes", 0) > 0
        and all(before.get("parameters", {}).get(name, {}).get("step") == 1 for name in ("down", "up"))
        and all(after.get("parameters", {}).get(name, {}).get("step") == 2 for name in ("down", "up"))
        and isinstance(metrics, dict)
        and all(metrics.get(key) == value for key, value in {"contexts": 4, "questions": 32, "supervised_tokens": 64}.items())
        and all(_finite_nonnegative(metrics.get(key)) for key in ("ce", "mse", "hinge", "loss", "gradient_norm"))
        and metrics["gradient_norm"] > 0,
        "capacity priming/full-update evidence differs",
    )
    peaks = full.get("cuda_peak_memory")
    require(
        isinstance(peaks, dict)
        and set(peaks) == {str(index) for index in range(8)}
        and all(
            isinstance(row, dict)
            and _finite_nonnegative(row.get("allocated_bytes"))
            and _finite_nonnegative(row.get("reserved_bytes"))
            and row["reserved_bytes"] >= row["allocated_bytes"]
            for row in peaks.values()
        ),
        "capacity full-update memory evidence differs",
    )
    geometry = result.get("geometry")
    require(
        isinstance(geometry, dict)
        and all(geometry.get(key) == value for key, value in {"total_token_budget": budget, "contexts": 4, "questions": 32, "supervised_tokens": 64}.items()),
        "capacity budget geometry differs",
    )
    require(expected_geometry is None or geometry == expected_geometry,
            "capacity update geometry differs from pre-CUDA frozen geometry")
    context_geometry = geometry.get("context_rows")
    require(isinstance(context_geometry, list) and len(context_geometry) == 4
            and all(isinstance(row, dict) for row in context_geometry),
            "capacity VJP context geometry is absent")
    assert isinstance(context_geometry, list)
    prefix_tokens = [row.get("target_prefix_tokens") for row in context_geometry]
    validate_vjp_policy(full.get("detached_cache_vjp_policy"))
    validate_vjp_counters(full.get("detached_cache_vjp_counters"), prefix_tokens)
    require(full.get("detached_cache_vjp_validated") is True,
            "capacity VJP execution validation is absent")
    return {"done_sha256": sha(stage / "DONE.json"), "result_sha256": sha(stage / "RESULT.json")}


def _verify_capacity_payload(root: Path, *, expected_done_sha256: str) -> dict[str, Any]:
    require(is_sha256(expected_done_sha256), "capacity DONE pin is unresolved")
    done_path = root / "DONE.json"
    require(done_path.is_file() and not done_path.is_symlink() and sha(done_path) == expected_done_sha256, "capacity DONE pin differs")
    require(not any((root / name).exists() for name in ("FAILED.json", "PARTIAL.json")), "capacity did not complete cleanly")
    paths = {name: root / name for name in ("RESERVED.json", "PUBLIC-INVENTORY.json", "GEOMETRY.json", "MODELS.json", "DONE.json")}
    require(all(path.is_file() and not path.is_symlink() for path in paths.values()), "capacity terminal evidence is absent")
    reserved, inventory, geometry, models, done = (read(paths[name]) for name in paths)
    for value in (reserved, geometry, models, done):
        _check_capacity_only(value)
    require(
        reserved.get("schema_version") == SCHEMA
        and reserved.get("status") == "reserved"
        and reserved.get("budgets") == list(BUDGETS)
        and reserved.get("token_chunk_size") == 1024
        and reserved.get("canonical_method") == CANONICAL_METHOD
        and isinstance(reserved.get("canonical_qualification"), dict)
        and reserved["canonical_qualification"].get("done_sha256") == CANONICAL_QUALIFICATION_DONE_SHA256
        and reserved["canonical_qualification"].get("configurations") == 12
        and reserved["canonical_qualification"].get("attention_recompute_qualified") is True
        and reserved["canonical_qualification"].get("one_step_numerical_qualification_only") is True
        and isinstance(reserved["canonical_qualification"].get("reports_sha256"), dict)
        and set(reserved["canonical_qualification"]["reports_sha256"])
        == {f"configuration-{index:02d}.json" for index in range(12)}
        and all(is_sha256(value) for value in reserved["canonical_qualification"]["reports_sha256"].values())
        and reserved["canonical_qualification"].get("canonical_method")
        == QUALIFIED_CANONICAL_METHOD
        and bool(_source_digests(reserved["canonical_qualification"].get("source_sha256")))
        and bool(_source_digests(reserved["canonical_qualification"].get("current_runtime_source_sha256")))
        and reserved.get("allocator_policy") == {**ALLOCATOR_POLICY, "set_before_cuda": True}
        and reserved.get("placement_policy") == PLACEMENT_POLICY
        and reserved.get("capacity_matrix") == CAPACITY_MATRIX
        and is_sha256(reserved.get("public_manifest_sha256"))
        and isinstance(reserved.get("runtime_versions"), dict)
        and isinstance(reserved.get("numerical_policy"), dict)
        and done.get("schema_version") == SCHEMA
        and done.get("status") == "complete"
        and done.get("capacity_passed") is True
        and done.get("optimizer_steps_per_budget") == 2
        and done.get("full_objective_updates_per_budget") == 1
        and done.get("canonical_method") == CANONICAL_METHOD
        and done.get("canonical_qualification") == reserved["canonical_qualification"]
        and isinstance(reserved.get("vjp_qualification"), dict)
        and is_sha256(VJP_QUALIFICATION_DONE_SHA256)
        and reserved["vjp_qualification"].get("done_sha256") == VJP_QUALIFICATION_DONE_SHA256
        and reserved["vjp_qualification"].get("configurations") == 16
        and reserved["vjp_qualification"].get("precisions") == ["fp32", "bf16"]
        and reserved["vjp_qualification"].get("all_predeclared_configurations_passed") is True
        and reserved["vjp_qualification"].get("capacity_claimed") is False
        and done.get("vjp_qualification") == reserved["vjp_qualification"]
        and done.get("allocator_policy") == ALLOCATOR_POLICY
        and done.get("placement_policy") == PLACEMENT_POLICY
        and done.get("capacity_matrix") == CAPACITY_MATRIX
        and done.get("postrun_source_runtime_leases_verified") is True
        and done.get("reservation_sha256") == sha(paths["RESERVED.json"])
        and done.get("public_inventory_sha256") == sha(paths["PUBLIC-INVENTORY.json"])
        and done.get("geometry_sha256") == sha(paths["GEOMETRY.json"])
        and done.get("models_sha256") == sha(paths["MODELS.json"]),
        "capacity root terminal chain/configuration differs",
    )
    historical_sources = _source_digests(reserved.get("source_sha256"))
    require(_source_digests(done.get("source_sha256")) == historical_sources, "capacity historical source digest differs")
    qualified_sources = _source_digests(
        reserved["canonical_qualification"]["current_runtime_source_sha256"]
    )
    expected_sources = expected_capacity_sources()
    require(
        historical_sources == expected_sources
        and all(FROZEN_CAPACITY_V3_SOURCES.get(name) == digest for name, digest in qualified_sources.items())
        and not ({"long_context_runtime_v6.py", "run_public_capacity_v9.py"} & set(qualified_sources))
        and not (set(historical_sources) & PROHIBITED_SOURCES),
        "capacity v9 source closure differs",
    )
    require(
        inventory.get("schema_version") == SCHEMA
        and inventory.get("public_manifest_sha256") == reserved["public_manifest_sha256"]
        and inventory.get("fresh_content_rehash") is True
        and inventory.get("cuda_initialized") is False
        and isinstance(inventory.get("inventory"), dict)
        and models.get("schema_version") == SCHEMA
        and models.get("public_inventory_sha256") == sha(paths["PUBLIC-INVENTORY.json"])
        and isinstance(models.get("binding"), dict)
        and models["binding"].get("prepared_target_runtime_config") == TARGET_RUNTIME_CONFIG
        and models["binding"].get("actual_target_runtime_config") == TARGET_RUNTIME_CONFIG
        and models["binding"].get("source_device_map") == {"": 0}
        and models["binding"].get("source_parameter_devices") == ["cuda:0"]
        and models["binding"].get("expected_target_device_map") == PLACEMENT_POLICY["target_device_map"]
        and models["binding"].get("actual_target_device_map") == PLACEMENT_POLICY["target_device_map"]
        and models["binding"].get("bf16_reduced_precision_reduction") is True
        and models["binding"].get("placement_change_only") is True
        and models["binding"].get("qwen_mlp", {}).get("chunk_wrapper_installed") is False
        and models.get("placement_policy") == PLACEMENT_POLICY
        and isinstance(models.get("attention_recompute"), dict)
        and models["attention_recompute"].get("registered") is True
        and models["attention_recompute"].get("mask_is_sdpa_mask") is True
        and models["attention_recompute"].get("alias") == "sdpa_recompute_kv"
        and geometry.get("schema_version") == SCHEMA
        and geometry.get("frozen_before_cuda") is True
        and isinstance(geometry.get("geometry"), dict)
        and set(geometry["geometry"]) == {str(budget) for budget in BUDGETS}
        and all(isinstance(item, dict) for item in geometry["geometry"].values()),
        "capacity public model/configuration evidence differs",
    )
    validate_vjp_policy(models["binding"].get("detached_cache_vjp_policy"))
    completed = done.get("completed_budgets")
    require(isinstance(completed, list) and [item.get("budget") for item in completed] == list(BUDGETS), "capacity budget order differs")
    attention_sha256 = historical_sources.get("attention_recompute_v1.py")
    require(is_sha256(attention_sha256), "capacity v3 attention helper source is absent")
    assert isinstance(attention_sha256, str)
    verified = {
        _budget: _verify_budget(root, budget=_budget, campaign_reservation_sha256=sha(paths["RESERVED.json"]),
                                attention_module_sha256=attention_sha256,
                                expected_geometry=geometry["geometry"][str(_budget)])
        for _budget in BUDGETS
    }
    for item in completed:
        budget = item["budget"]
        require(item == {"budget": budget, **verified[budget]}, "capacity completed budget hash differs")
    return {
        "capacity_done_sha256": expected_done_sha256,
        "capacity_reservation_sha256": sha(paths["RESERVED.json"]),
        "capacity_result_source_sha256": historical_sources,
        "capacity_result_source_inventory": reserved["source_sha256"],
        "capacity_public_manifest_sha256": reserved["public_manifest_sha256"],
        "capacity_target_runtime_config": models["binding"]["actual_target_runtime_config"],
        "capacity_target_placement": models["binding"].get("actual_target_device_map"),
        "capacity_allocator_policy": done["allocator_policy"],
        "capacity_placement_policy": done["placement_policy"],
        "capacity_canonical_qualification": done["canonical_qualification"],
        "capacity_vjp_qualification": done["vjp_qualification"],
        "capacity_vjp_policy": VJP_POLICY,
        "capacity_budget_receipts": verified,
        "capacity_only": True,
    }


def _replay_vjp_qualification(proof: Mapping[str, Any]) -> None:
    """Recount raw numerical reports with the independently pinned verifier."""

    verifier = importlib.import_module("verify_vjp_qualification_v2")
    filename = verifier.__file__
    require(isinstance(filename, str), "VJP qualification verifier source origin is absent")
    assert isinstance(filename, str)
    origin = Path(filename).resolve()
    require(origin == Path(__file__).resolve().parent / "verify_vjp_qualification_v2.py"
            and sha(origin) == VERIFY_VJP_QUALIFICATION_SHA256,
            "VJP qualification verifier source origin or bytes differ")
    path = proof.get("done_path")
    require(isinstance(path, str) and Path(path).is_absolute(),
            "VJP qualification terminal path is absent")
    assert isinstance(path, str)
    require(verifier.verify_vjp_qualification(Path(path), VJP_QUALIFICATION_DONE_SHA256) == proof,
            "capacity VJP qualification no longer matches independently replayed evidence")


def verify_training_capacity(
    *, capacity_root: Path, capacity_source: Path, capacity_source_manifest: Path
) -> dict[str, Any]:
    """Verify source deployment first, then a pinned successful capacity terminal."""

    if not all(
        is_sha256(value)
        for value in (
            CAPACITY_DONE_SHA256,
            CAPACITY_RUNNER_SHA256,
            CAPACITY_SOURCE_MANIFEST_SHA256,
            VERIFY_VJP_QUALIFICATION_SHA256,
            VJP_QUALIFICATION_DONE_SHA256,
        )
    ):
        raise ValueError("capacity source/manifest/DONE pins are unresolved; public-capacity-v9 is not admissible")
    assert isinstance(CAPACITY_DONE_SHA256, str)
    assert isinstance(CAPACITY_RUNNER_SHA256, str)
    assert isinstance(CAPACITY_SOURCE_MANIFEST_SHA256, str)
    require(
        sha(capacity_source) == CAPACITY_RUNNER_SHA256
        and sha(capacity_source_manifest) == CAPACITY_SOURCE_MANIFEST_SHA256,
        "capacity source deployment bytes differ",
    )
    manifest = read(capacity_source_manifest)
    require(
        manifest.get("version") == "public-capacity-src-v9"
        and isinstance(manifest.get("files"), dict)
        and manifest["files"].get("run_public_capacity_v9.py") == CAPACITY_RUNNER_SHA256
        and all(
            isinstance(relative, str)
            and isinstance(digest, str)
            and not Path(relative).is_absolute()
            and ".." not in Path(relative).parts
            and is_sha256(digest)
            for relative, digest in manifest["files"].items()
        ),
        "capacity source manifest content differs",
    )
    evidence = _verify_capacity_payload(capacity_root, expected_done_sha256=CAPACITY_DONE_SHA256)
    helper_hashes: dict[str, str] = {}
    deployed_sources: dict[str, str] = {}
    for name, digest in evidence["capacity_result_source_sha256"].items():
        # Capacity receipt paths belong to its frozen source-bundle namespace.
        # They are deliberately not compared with the later training directory.
        historical = next(
            record["path"] for record_name, record in evidence["capacity_result_source_inventory"].items()
            if record_name == name
        )
        try:
            relative = Path(historical).relative_to(capacity_source.parent).as_posix()
        except ValueError as error:
            raise ValueError("capacity historical source path escapes its source bundle") from error
        actual = capacity_source.parent / relative
        require(
            manifest["files"].get(relative) == digest
            and actual.is_file()
            and sha(actual) == digest,
            "capacity historical source digest is not bound to its deployment manifest",
        )
        require(relative not in deployed_sources, "capacity source bundle path is duplicated")
        deployed_sources[relative] = digest
        for helper_name, helper_relative in SHARED_HELPERS.items():
            if relative == helper_relative:
                helper_hashes[helper_name] = digest
    for relative, digest in manifest["files"].items():
        path = capacity_source.parent / relative
        require(path.is_file() and not path.is_symlink() and sha(path) == digest,
                "capacity deployment manifest file differs")
    require(
        all(manifest["files"].get(relative) == digest for relative, digest in deployed_sources.items())
        and set(helper_hashes) == set(SHARED_HELPERS),
        "capacity deployed source closure differs",
    )
    # Recount all sixteen FP32/BF16 reports and preserved failures using the
    # separately reviewed verifier.  Its imported qualification source closure
    # is rehashed independently; historical paths are retained, not rewritten.
    _replay_vjp_qualification(evidence["capacity_vjp_qualification"])
    evidence["capacity_shared_helper_sha256"] = helper_hashes
    return evidence


def verify_training_capacity_compatibility(
    evidence: Mapping[str, Any], *, current_source_inventory: Mapping[str, Mapping[str, str]],
    training_config: Mapping[str, Any], expected_target_placement: Mapping[str, int],
    execution_policy: Mapping[str, Any]
) -> None:
    """Compare helper bytes across the capacity and training bundle namespaces."""

    expected = evidence.get("capacity_shared_helper_sha256")
    require(isinstance(expected, dict) and set(expected) == set(SHARED_HELPERS), "capacity helper evidence differs")
    assert isinstance(expected, dict)
    require(
        all(current_source_inventory.get(name, {}).get("sha256") == digest for name, digest in expected.items())
        and evidence.get("capacity_public_manifest_sha256") == training_config.get("public_model_manifest_sha256")
        and evidence.get("capacity_target_runtime_config") == training_config.get("target_runtime_config") == TARGET_RUNTIME_CONFIG
        and evidence.get("capacity_target_placement") == expected_target_placement
        and evidence.get("capacity_placement_policy") == PLACEMENT_POLICY
        and evidence.get("capacity_vjp_policy") == VJP_POLICY
        and evidence.get("capacity_allocator_policy") == dict(execution_policy) == ALLOCATOR_POLICY,
        "training runtime/helper closure differs from reviewed capacity evidence",
    )
