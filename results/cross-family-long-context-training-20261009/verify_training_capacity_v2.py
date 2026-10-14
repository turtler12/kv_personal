#!/usr/bin/env python3
"""Fail-closed verifier for the public capacity-v3 terminal evidence.

The public capacity run is a prerequisite for training admission, not a quality
result.  Its terminal DONE digest is intentionally unresolved while the remote
supervisor is running, so ``verify_training_capacity`` cannot admit a run yet.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping


SCHEMA = "long-context-public-capacity/v3"
CAPACITY_RUNNER_SHA256 = "909f0a2a85b402c33ea30948393d29d659c2f6a6066c6fc228a01bae2d7d0263"
CAPACITY_SOURCE_MANIFEST_SHA256 = "046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27"
CANONICAL_QUALIFICATION_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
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
}
TARGET_RUNTIME_CONFIG = {
    "max_position_embeddings": 65536,
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 32768,
    },
}
CANONICAL_METHOD = {
    "name": "fixed-token-block-v2",
    "block_tokens": 1024,
    "block_origin": 0,
    "tail_padding": "raw BF16 zeros before FP32 normalization; padding discarded",
    "legacy_parity_claimed": False,
    "reference_tie_rule": "lowest sorted negative token ID",
    "capture_runtime": "long_context_runtime_v3.capture_training_pair_cpu",
    "update_runtime": "long_context_runtime_v3.streamed_four_context_update",
    "target_attention": "attention_recompute_v1.sdpa_recompute_kv_forward",
    "checkpoint_boundary": "attention-interface-after-cache-update",
}
SHARED_HELPERS = {
    "canonical_mapper.py": "canonical_mapper.py",
    "long_context_runtime_v3.py": "long_context_runtime_v3.py",
    "attention_recompute_v1.py": "attention_recompute_v1.py",
    "cross_family_alignment_fast.py": "research/router/research/real_kv_transfer/cross_family_alignment_fast.py",
    "cross_family_multigpu.py": "research/router/research/real_kv_transfer/cross_family_multigpu.py",
    "cross_family_prefill.py": "research/router/research/real_kv_transfer/cross_family_prefill.py",
    "cross_family_training.py": "research/router/research/real_kv_transfer/cross_family_training.py",
}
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


def _verify_budget(root: Path, *, budget: int, campaign_reservation_sha256: str, attention_module_sha256: str) -> dict[str, str]:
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
            "capacity v3 frozen-model execution evidence differs")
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
        and is_sha256(reserved.get("public_manifest_sha256"))
        and isinstance(reserved.get("runtime_versions"), dict)
        and isinstance(reserved.get("numerical_policy"), dict)
        and done.get("schema_version") == SCHEMA
        and done.get("status") == "complete"
        and done.get("capacity_passed") is True
        and done.get("optimizer_steps_per_budget") == 2
        and done.get("full_objective_updates_per_budget") == 1
        and done.get("canonical_method") == CANONICAL_METHOD
        and done.get("reservation_sha256") == sha(paths["RESERVED.json"])
        and done.get("public_inventory_sha256") == sha(paths["PUBLIC-INVENTORY.json"])
        and done.get("geometry_sha256") == sha(paths["GEOMETRY.json"])
        and done.get("models_sha256") == sha(paths["MODELS.json"]),
        "capacity root terminal chain/configuration differs",
    )
    historical_sources = _source_digests(reserved.get("source_sha256"))
    require(_source_digests(done.get("source_sha256")) == historical_sources, "capacity historical source digest differs")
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
        and isinstance(models.get("attention_recompute"), dict)
        and models["attention_recompute"].get("registered") is True
        and models["attention_recompute"].get("mask_is_sdpa_mask") is True
        and models["attention_recompute"].get("alias") == "sdpa_recompute_kv"
        and geometry.get("schema_version") == SCHEMA
        and geometry.get("frozen_before_cuda") is True
        and isinstance(geometry.get("geometry"), dict)
        and set(geometry["geometry"]) == {str(budget) for budget in BUDGETS},
        "capacity public model/configuration evidence differs",
    )
    completed = done.get("completed_budgets")
    require(isinstance(completed, list) and [item.get("budget") for item in completed] == list(BUDGETS), "capacity budget order differs")
    attention_sha256 = historical_sources.get("attention_recompute_v1.py")
    require(is_sha256(attention_sha256), "capacity v3 attention helper source is absent")
    assert isinstance(attention_sha256, str)
    verified = {
        _budget: _verify_budget(root, budget=_budget, campaign_reservation_sha256=sha(paths["RESERVED.json"]),
                                attention_module_sha256=attention_sha256)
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
        "capacity_budget_receipts": verified,
        "capacity_only": True,
    }


def verify_training_capacity(
    *, capacity_root: Path, capacity_source: Path, capacity_source_manifest: Path
) -> dict[str, Any]:
    """Verify source deployment first, then a pinned successful capacity terminal."""

    if CAPACITY_DONE_SHA256 is None:
        raise ValueError("capacity DONE pin is unresolved; public-capacity-v3 is not admissible")
    require(
        sha(capacity_source) == CAPACITY_RUNNER_SHA256
        and sha(capacity_source_manifest) == CAPACITY_SOURCE_MANIFEST_SHA256,
        "capacity source deployment bytes differ",
    )
    manifest = read(capacity_source_manifest)
    require(
        manifest.get("version") == "public-capacity-src-v3"
        and isinstance(manifest.get("files"), dict)
        and manifest["files"].get("run_public_capacity_v3.py") == CAPACITY_RUNNER_SHA256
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
        for helper_name, helper_relative in SHARED_HELPERS.items():
            if relative == helper_relative:
                helper_hashes[helper_name] = digest
    require(set(helper_hashes) == set(SHARED_HELPERS), "capacity shared helper closure differs")
    evidence["capacity_shared_helper_sha256"] = helper_hashes
    return evidence


def verify_training_capacity_compatibility(
    evidence: Mapping[str, Any], *, current_source_inventory: Mapping[str, Mapping[str, str]],
    training_config: Mapping[str, Any], expected_target_placement: Mapping[str, int]
) -> None:
    """Compare helper bytes across the capacity and training bundle namespaces."""

    expected = evidence.get("capacity_shared_helper_sha256")
    require(isinstance(expected, dict) and set(expected) == set(SHARED_HELPERS), "capacity helper evidence differs")
    assert isinstance(expected, dict)
    require(
        all(current_source_inventory.get(name, {}).get("sha256") == digest for name, digest in expected.items())
        and evidence.get("capacity_public_manifest_sha256") == training_config.get("public_model_manifest_sha256")
        and evidence.get("capacity_target_runtime_config") == training_config.get("target_runtime_config") == TARGET_RUNTIME_CONFIG
        and evidence.get("capacity_target_placement") == expected_target_placement,
        "training runtime/helper closure differs from reviewed capacity evidence",
    )
