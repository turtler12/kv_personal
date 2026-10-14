#!/usr/bin/env python3
"""Strict CPU tests for the unresolved public-capacity-v7 training gate."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import verify_training_capacity_v3 as capacity


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def _build_budget(
    root: Path, budget: int, campaign_sha256: str, attention_sha256: str = "a" * 64
) -> None:
    stage = root / f"budget-{budget:05d}"
    flags = capacity.CAPACITY_ONLY
    _write(
        stage / "RESERVED.json",
        {
            "schema_version": capacity.SCHEMA,
            "budget": budget,
            "campaign_reservation_sha256": campaign_sha256,
            **flags,
        },
    )
    reports = []
    for update, kind in (
        (1, "zero_gradient_optimizer_priming"),
        (2, "full_four_context_update_with_resident_moments"),
    ):
        folder = stage / f"update-{update:02d}"
        _write(
            folder / "RESERVED.json",
            {
                "schema_version": capacity.SCHEMA,
                "update": update,
                "kind": kind,
                "budget_reservation_sha256": capacity.sha(stage / "RESERVED.json"),
                **flags,
            },
        )
        if update == 1:
            report = {
                "method": "real-zero-gradient-adamw-step",
                "optimizer_step": 1,
                "zero_moments_verified": True,
                "model_forward_or_backward_performed": False,
            }
        else:
            counters = {
                "wrapper_calls": 2880,
                "masked_calls": 2560,
                "delegated_calls": 320,
                "checkpointed_calls": 2560,
                "kernel_forward_calls": 2560,
                "kernel_recompute_calls": 2560,
            }
            optimizer = {
                "state_entries": 2,
                "moment_bytes": 8,
                "parameters": {"down": {"step": 1}, "up": {"step": 1}},
            }
            after = json.loads(json.dumps(optimizer))
            after["parameters"]["down"]["step"] = 2
            after["parameters"]["up"]["step"] = 2
            report = {
                "attention_recompute_counters": counters,
                "attention_recompute_policy": {
                    "schema": "scale72-attention-recompute-policy/v1",
                    "alias": "sdpa_recompute_kv",
                    "transformers_version": "4.57.3",
                    "checkpoint_use_reentrant": False,
                    "checkpoint_boundary": "attention-interface-after-cache-update",
                    "dropout": 0.0,
                    "scope": "qwen-target-only",
                    "module_source_sha256": attention_sha256,
                    "kernel_source_sha256": "b" * 64,
                    "kernel": "transformers.integrations.sdpa_attention.sdpa_attention_forward",
                },
                "frozen_model_gradients_absent": True,
                "frozen_parameter_versions_unchanged": True,
                "model_state_copied_to_cpu": False,
                "placement_policy": capacity.PLACEMENT_POLICY,
                "runtime_binding_unchanged": True,
                "allocator_cache_cleared_between_budgets": False,
                "optimizer_state_before": optimizer,
                "optimizer_state_after": after,
                "metrics": {
                    "contexts": 4,
                    "questions": 32,
                    "supervised_tokens": 64,
                    "ce": 1.0,
                    "mse": 1.0,
                    "hinge": 1.0,
                    "loss": 1.0,
                    "gradient_norm": 1.0,
                },
                "primed_moment_storages_retained": True,
                "moments_resident_during_capture_and_backward": True,
                "cuda_peak_memory": {
                    str(index): {"allocated_bytes": 1, "reserved_bytes": 1}
                    for index in range(8)
                },
            }
        result = {
            **report,
            "schema_version": capacity.SCHEMA,
            "status": "complete",
            "update": update,
            "kind": kind,
            "reservation_sha256": capacity.sha(folder / "RESERVED.json"),
            **flags,
        }
        _write(folder / "RESULT.json", result)
        _write(
            folder / "DONE.json",
            {
                "schema_version": capacity.SCHEMA,
                "status": "complete",
                "update": update,
                "kind": kind,
                "result_sha256": capacity.sha(folder / "RESULT.json"),
                "reservation_sha256": capacity.sha(folder / "RESERVED.json"),
                **flags,
            },
        )
        reports.append(
            {
                "report": result,
                "done_sha256": capacity.sha(folder / "DONE.json"),
                "result_sha256": capacity.sha(folder / "RESULT.json"),
            }
        )
    full = reports[1]["report"]
    _write(
        stage / "RESULT.json",
        {
            "schema_version": capacity.SCHEMA,
            "status": "capacity_passed",
            "budget": budget,
            "reservation_sha256": capacity.sha(stage / "RESERVED.json"),
            "optimizer_priming": reports[0],
            "full_update": reports[1],
            "optimizer_steps": 2,
            "full_objective_updates": 1,
            "moments_resident_during_capture_and_backward": True,
            "metrics": full["metrics"],
            "cuda_peak_memory": full["cuda_peak_memory"],
            "geometry": {
                "total_token_budget": budget,
                "contexts": 4,
                "questions": 32,
                "supervised_tokens": 64,
            },
            "placement_policy": capacity.PLACEMENT_POLICY,
            "capacity_matrix": capacity.CAPACITY_MATRIX,
            **flags,
        },
    )
    _write(
        stage / "DONE.json",
        {
            "schema_version": capacity.SCHEMA,
            "status": "complete",
            "budget": budget,
            "result_sha256": capacity.sha(stage / "RESULT.json"),
            "reservation_sha256": capacity.sha(stage / "RESERVED.json"),
            **flags,
        },
    )


def _build_complete_capacity(root: Path) -> None:
    flags = capacity.CAPACITY_ONLY
    source_digests = {
        **capacity.FROZEN_CAPACITY_V3_SOURCES,
        "run_public_capacity_v7.py": capacity.CAPACITY_RUNNER_SHA256,
        "long_context_runtime_v6.py": capacity.RUNTIME_V6_SHA256,
    }
    sources = {
        name: {"path": str(root / "src" / name), "sha256": digest}
        for name, digest in source_digests.items()
    }
    qualified_sources = {"attention_recompute_v1.py": sources["attention_recompute_v1.py"]}
    qualification = {
        "done_sha256": capacity.CANONICAL_QUALIFICATION_DONE_SHA256,
        "configurations": 12,
        "attention_recompute_qualified": True,
        "one_step_numerical_qualification_only": True,
        "reports_sha256": {
            f"configuration-{index:02d}.json": f"{index + 1:x}" * 64
            for index in range(12)
        },
        "canonical_method": capacity.QUALIFIED_CANONICAL_METHOD,
        "source_sha256": qualified_sources,
        "current_runtime_source_sha256": qualified_sources,
    }
    _write(
        root / "RESERVED.json",
        {
            "schema_version": capacity.SCHEMA,
            "status": "reserved",
            "budgets": list(capacity.BUDGETS),
            "token_chunk_size": 1024,
            "canonical_method": capacity.CANONICAL_METHOD,
            "canonical_qualification": qualification,
            "allocator_policy": {**capacity.ALLOCATOR_POLICY, "set_before_cuda": True},
            "placement_policy": capacity.PLACEMENT_POLICY,
            "capacity_matrix": capacity.CAPACITY_MATRIX,
            "public_manifest_sha256": "f" * 64,
            "runtime_versions": {"python": "3.10.0"},
            "numerical_policy": {"seed": 1},
            "source_sha256": sources,
            **flags,
        },
    )
    _write(
        root / "PUBLIC-INVENTORY.json",
        {
            "schema_version": capacity.SCHEMA,
            "public_manifest_sha256": "f" * 64,
            "fresh_content_rehash": True,
            "cuda_initialized": False,
            "inventory": {"source": {}, "target": {}},
        },
    )
    binding = {
        "prepared_target_runtime_config": capacity.TARGET_RUNTIME_CONFIG,
        "actual_target_runtime_config": capacity.TARGET_RUNTIME_CONFIG,
        "source_device_map": {"": 0},
        "source_parameter_devices": ["cuda:0"],
        "expected_target_device_map": capacity.PLACEMENT_POLICY["target_device_map"],
        "actual_target_device_map": capacity.PLACEMENT_POLICY["target_device_map"],
        "bf16_reduced_precision_reduction": True,
        "placement_change_only": True,
        "qwen_mlp": {"chunk_wrapper_installed": False},
    }
    _write(
        root / "MODELS.json",
        {
            "schema_version": capacity.SCHEMA,
            "public_inventory_sha256": capacity.sha(root / "PUBLIC-INVENTORY.json"),
            "binding": binding,
            "placement_policy": capacity.PLACEMENT_POLICY,
            "attention_recompute": {
                "registered": True,
                "mask_is_sdpa_mask": True,
                "alias": "sdpa_recompute_kv",
            },
            **flags,
        },
    )
    _write(
        root / "GEOMETRY.json",
        {
            "schema_version": capacity.SCHEMA,
            "frozen_before_cuda": True,
            "geometry": {str(budget): {} for budget in capacity.BUDGETS},
            **flags,
        },
    )
    campaign_sha = capacity.sha(root / "RESERVED.json")
    completed = []
    for budget in capacity.BUDGETS:
        _build_budget(
            root,
            budget,
            campaign_sha,
            capacity.FROZEN_CAPACITY_V3_SOURCES["attention_recompute_v1.py"],
        )
        stage = root / f"budget-{budget:05d}"
        completed.append(
            {
                "budget": budget,
                "done_sha256": capacity.sha(stage / "DONE.json"),
                "result_sha256": capacity.sha(stage / "RESULT.json"),
            }
        )
    _write(
        root / "DONE.json",
        {
            "schema_version": capacity.SCHEMA,
            "status": "complete",
            "capacity_passed": True,
            "optimizer_steps_per_budget": 2,
            "full_objective_updates_per_budget": 1,
            "canonical_method": capacity.CANONICAL_METHOD,
            "canonical_qualification": qualification,
            "allocator_policy": capacity.ALLOCATOR_POLICY,
            "placement_policy": capacity.PLACEMENT_POLICY,
            "capacity_matrix": capacity.CAPACITY_MATRIX,
            "postrun_source_runtime_leases_verified": True,
            "source_sha256": sources,
            "completed_budgets": completed,
            "reservation_sha256": capacity.sha(root / "RESERVED.json"),
            "public_inventory_sha256": capacity.sha(root / "PUBLIC-INVENTORY.json"),
            "geometry_sha256": capacity.sha(root / "GEOMETRY.json"),
            "models_sha256": capacity.sha(root / "MODELS.json"),
            **flags,
        },
    )


class CapacityGateTests(unittest.TestCase):
    def test_complete_five_budget_terminal_chain_is_replayed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _build_complete_capacity(root)
            done_sha = capacity.sha(root / "DONE.json")
            evidence = capacity._verify_capacity_payload(
                root, expected_done_sha256=done_sha
            )
            self.assertEqual(
                list(evidence["capacity_budget_receipts"]), list(capacity.BUDGETS)
            )
            self.assertEqual(
                evidence["capacity_target_placement"],
                capacity.PLACEMENT_POLICY["target_device_map"],
            )
            models = json.loads((root / "MODELS.json").read_text())
            models["binding"]["source_parameter_devices"] = ["cuda:1"]
            (root / "MODELS.json").write_text(json.dumps(models, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "terminal chain/configuration differs"):
                capacity._verify_capacity_payload(root, expected_done_sha256=done_sha)

    def test_running_capacity_with_unresolved_done_pin_fails_before_any_evidence_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "run_public_capacity_v7.py"
            manifest = root / "source.json"
            source.write_text("not read while DONE is unresolved")
            manifest.write_text("not read while DONE is unresolved")
            with self.assertRaisesRegex(ValueError, "source/manifest/DONE pins are unresolved"):
                capacity.verify_training_capacity(
                    capacity_root=root, capacity_source=source, capacity_source_manifest=manifest
                )

    def test_historical_source_paths_are_validated_by_name_and_digest_without_local_path_equality(self) -> None:
        inventory = {
            "run_public_capacity_v7.py": {
                "path": "/home/ubuntu/public-capacity-src-v7/run_public_capacity_v7.py",
                "sha256": "a" * 64,
            }
        }
        self.assertEqual(capacity._source_digests(inventory), {"run_public_capacity_v7.py": "a" * 64})
        bad = json.loads(json.dumps(inventory))
        bad["run_public_capacity_v7.py"]["path"] = "/home/ubuntu/public-capacity-src-v7/not-that-name.py"
        with self.assertRaisesRegex(ValueError, "historical source"):
            capacity._source_digests(bad)

    def test_capacity_flags_and_future_done_argument_are_strict(self) -> None:
        with self.assertRaisesRegex(ValueError, "capacity-only"):
            capacity._check_capacity_only({**capacity.CAPACITY_ONLY, "capacity_only": False})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "DONE pin differs"):
                capacity._verify_capacity_payload(root, expected_done_sha256="b" * 64)


class CapacitySourceAndReceiptTests(unittest.TestCase):
    def test_complete_budget_replays_priming_full_update_and_rebalanced_policy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _build_budget(root, 8192, "c" * 64)
            verified = capacity._verify_budget(
                root,
                budget=8192,
                campaign_reservation_sha256="c" * 64,
                attention_module_sha256="a" * 64,
            )
            self.assertEqual(
                verified,
                {
                    "done_sha256": capacity.sha(root / "budget-08192" / "DONE.json"),
                    "result_sha256": capacity.sha(root / "budget-08192" / "RESULT.json"),
                },
            )
            full = root / "budget-08192" / "update-02" / "RESULT.json"
            tampered = json.loads(full.read_text())
            tampered["placement_policy"]["target_layer_counts"] = [80]
            full.write_text(json.dumps(tampered, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "terminal chain differs"):
                capacity._verify_budget(
                    root,
                    budget=8192,
                    campaign_reservation_sha256="c" * 64,
                    attention_module_sha256="a" * 64,
                )

    def test_nested_failed_update_is_rejected_before_receipt_interpretation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "update-01"
            folder.mkdir()
            (folder / "FAILED.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "did not complete cleanly"):
                capacity._verify_update(
                    folder, budget=8192, update=1, kind="zero_gradient_optimizer_priming", stage_sha256="a" * 64
                )

    def test_real_relative_source_manifest_shape_binds_original_bundle_paths(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "run_public_capacity_v7.py"
            source.write_text("runner")
            files = {"run_public_capacity_v7.py": capacity.sha(source)}
            inventory = {}
            for index, (name, relative) in enumerate(capacity.SHARED_HELPERS.items()):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"helper-{index}")
                files[relative] = capacity.sha(path)
                inventory[name] = {"path": str(path), "sha256": files[relative]}
            manifest = root / "source-manifest.json"
            manifest.write_text(json.dumps({"version": "public-capacity-src-v7", "files": files}, sort_keys=True))
            evidence = {
                "capacity_result_source_sha256": {name: row["sha256"] for name, row in inventory.items()},
                "capacity_result_source_inventory": inventory,
            }
            with (
                patch.object(capacity, "CAPACITY_DONE_SHA256", "b" * 64),
                patch.object(capacity, "CAPACITY_RUNNER_SHA256", capacity.sha(source)),
                patch.object(capacity, "CAPACITY_SOURCE_MANIFEST_SHA256", capacity.sha(manifest)),
                patch.object(capacity, "_verify_capacity_payload", return_value=evidence),
            ):
                verified = capacity.verify_training_capacity(
                    capacity_root=root, capacity_source=source, capacity_source_manifest=manifest
                )
            self.assertEqual(verified["capacity_shared_helper_sha256"], evidence["capacity_result_source_sha256"])

    def test_current_training_helpers_must_match_capacity_bytes_and_placement(self) -> None:
        helpers = {name: "a" * 64 for name in capacity.SHARED_HELPERS}
        evidence = {
            "capacity_shared_helper_sha256": helpers,
            "capacity_public_manifest_sha256": "b" * 64,
            "capacity_target_runtime_config": capacity.TARGET_RUNTIME_CONFIG,
            "capacity_target_placement": capacity.PLACEMENT_POLICY["target_device_map"],
            "capacity_placement_policy": capacity.PLACEMENT_POLICY,
            "capacity_allocator_policy": capacity.ALLOCATOR_POLICY,
        }
        current = {name: {"sha256": digest} for name, digest in helpers.items()}
        capacity.verify_training_capacity_compatibility(
            evidence,
            current_source_inventory=current,
            training_config={"public_model_manifest_sha256": "b" * 64, "target_runtime_config": capacity.TARGET_RUNTIME_CONFIG},
            expected_target_placement=capacity.PLACEMENT_POLICY["target_device_map"],
            execution_policy=capacity.ALLOCATOR_POLICY,
        )
        current["canonical_mapper.py"]["sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "runtime/helper"):
            capacity.verify_training_capacity_compatibility(
                evidence,
                current_source_inventory=current,
                training_config={"public_model_manifest_sha256": "b" * 64, "target_runtime_config": capacity.TARGET_RUNTIME_CONFIG},
                expected_target_placement=capacity.PLACEMENT_POLICY["target_device_map"],
                execution_policy=capacity.ALLOCATOR_POLICY,
            )


class CapacityV7AttentionTests(unittest.TestCase):
    def test_full_live_masked_attention_counter_product_and_policy_are_required(self) -> None:
        module = "a" * 64
        counters = {
            "wrapper_calls": 2880, "masked_calls": 2560, "delegated_calls": 320,
            "checkpointed_calls": 2560, "kernel_forward_calls": 2560,
            "kernel_recompute_calls": 2560,
        }
        policy = {
            "schema": "scale72-attention-recompute-policy/v1",
            "alias": "sdpa_recompute_kv", "transformers_version": "4.57.3",
            "checkpoint_use_reentrant": False,
            "checkpoint_boundary": "attention-interface-after-cache-update",
            "dropout": 0.0, "scope": "qwen-target-only",
            "module_source_sha256": module, "kernel_source_sha256": "b" * 64,
            "kernel": "transformers.integrations.sdpa_attention.sdpa_attention_forward",
        }
        capacity._verify_attention_execution(counters, module_sha256=module)
        capacity._verify_attention_policy(policy, module_sha256=module)
        bad = dict(counters)
        bad["masked_calls"] -= 1
        with self.assertRaisesRegex(ValueError, "exact masked full update"):
            capacity._verify_attention_execution(bad, module_sha256=module)
        policy["checkpoint_boundary"] = "wrong"
        with self.assertRaisesRegex(ValueError, "policy/mask path"):
            capacity._verify_attention_policy(policy, module_sha256=module)

    def test_v6_sources_require_runtime_and_attention_helper_closure(self) -> None:
        self.assertIn("long_context_runtime_v6.py", capacity.SHARED_HELPERS)
        self.assertIn("attention_recompute_v1.py", capacity.SHARED_HELPERS)
        self.assertNotIn("long_context_runtime_v2.py", capacity.SHARED_HELPERS)
        self.assertIsNone(capacity.CAPACITY_DONE_SHA256)
        self.assertEqual(
            capacity.CAPACITY_SOURCE_MANIFEST_SHA256,
            "5f6508a21c6e254b5b868d1c2488bca94a83bdd43e9574bcc905bf8c9d5ef2d6",
        )
        self.assertEqual(
            capacity.CAPACITY_RUNNER_SHA256,
            "161b7df70a9dbed0bbc09b6e0ec7e5d07c4860379a980e31cbb9a3b2d6a1a9c5",
        )
        self.assertEqual(
            list(capacity.PLACEMENT_POLICY["target_device_map"].values()).count(1),
            11,
        )


if __name__ == "__main__":
    unittest.main()
