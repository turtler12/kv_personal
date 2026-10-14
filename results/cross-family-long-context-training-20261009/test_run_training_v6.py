#!/usr/bin/env python3
"""CPU-only v6 trainer admission-contract tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
from typing import Any, cast
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research"))

import run_training_v6 as runner  # noqa: E402 - local test needs the repository research package on sys.path


def valid_config(root: Path) -> dict[str, Any]:
    bindings = {}
    config: dict[str, Any] = {
        "schema_version": runner.PREPARATION_CONFIG_SCHEMA,
        "splits": runner.SPLITS,
        "budgets": list(runner.BUDGETS),
        "max_new_tokens": 8,
        "target_runtime_config": runner.TARGET_RUNTIME_CONFIG,
        "historical_freshness_policy": runner.V4_SELECTION_POLICY,
        "placement_policy": "selected base_index % 3, shared across all budgets",
        "no_generation_or_geometry_retries": True,
        "no_model_or_training_outcome_used_for_selection": True,
        "public_model_manifest_sha256": runner.PUBLIC_MANIFEST_SHA256,
        "target_generation_eos_ids": [1],
        "source_manifest_sha256": "a" * 64,
        "selection_sha256": "b" * 64,
        "selected_rows_sha256": "c" * 64,
        "selection_done_sha256": "d" * 64,
        "selection_reservation_sha256": "e" * 64,
        "selector_source_sha256": "f" * 64,
        "candidate_projection_sha256": "1" * 64,
        "candidate_payload_sha256": "2" * 64,
        "source_files_sha256": {name: "3" * 64 for name in runner.V4_SOURCE_FILES},
    }
    for which, identity in runner.MODEL_IDENTITIES.items():
        folder = (root / which).resolve()
        config[which] = str(folder)
        bindings[which] = {"path": str(folder), "repository": identity[0], "revision": identity[1],
                           "files_sha256": {"config.json": "4" * 64}}
    config["tokenizer_bindings"] = bindings
    return config


class TrainingV6AdmissionTests(unittest.TestCase):
    def test_execution_policy_requires_allocator_bf16_and_pre_cuda(self) -> None:
        with (
            patch.dict("os.environ", {runner.ALLOCATOR_ENVIRONMENT: runner.ALLOCATOR_VALUE}),
            patch.object(runner.torch.cuda, "is_initialized", return_value=False),
        ):
            self.assertEqual(
                runner.verify_execution_policy(before_cuda=True),
                runner.EXECUTION_POLICY,
            )
        with patch.dict("os.environ", {runner.ALLOCATOR_ENVIRONMENT: "wrong"}):
            with self.assertRaisesRegex(RuntimeError, "allocator/BF16"):
                runner.verify_execution_policy()
        with (
            patch.dict("os.environ", {runner.ALLOCATOR_ENVIRONMENT: runner.ALLOCATOR_VALUE}),
            patch.object(runner.torch.cuda, "is_initialized", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "allocator/BF16"):
                runner.verify_execution_policy(before_cuda=True)
        previous = runner.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            runner.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with patch.dict(
                "os.environ", {runner.ALLOCATOR_ENVIRONMENT: runner.ALLOCATOR_VALUE}
            ):
                with self.assertRaisesRegex(RuntimeError, "allocator/BF16"):
                    runner.verify_execution_policy()
        finally:
            runner.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous

    def test_unqualified_chunks_fail_before_host_or_private_admission(self) -> None:
        root = Path("/unread-training-test")
        paths = {name: root / name for name in (
            "output", "preparation", "audit", "public_manifest", "preparer_path",
            "source_manifest", "selection_path", "selection_done", "selection_reservation",
            "selector_source", "capacity_root", "capacity_source", "capacity_source_manifest",
            "parent", "campaign_lock",
        )}
        with patch.object(runner, "verify_admission", side_effect=AssertionError("host touched")) as admission:
            for chunk in (0, 256, 2048, 65536, True, 1024.0):
                with self.subTest(chunk=chunk), self.assertRaisesRegex(ValueError, "qualified 1024-token"):
                    runner.run(mode="smoke", budget=8192, expected_auditor_sha256="a" * 64,
                               token_chunk_size=chunk, **paths)  # type: ignore[arg-type]
        admission.assert_not_called()

    def test_metadata_freshness_does_not_hash_or_open_held_out_private_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            preparation, audit = root / "preparation", root / "audit"
            (preparation / "private").mkdir(parents=True)
            audit.mkdir()
            config_path, projection_path, done_path = (
                preparation / "config.json", preparation / "projection.json", preparation / "DONE.json"
            )
            config_path.write_text(json.dumps({"config": True}))
            private = {f"private/{split}-cases.jsonl": character * 64 for split, character in zip(runner.SPLITS, "abcd", strict=True)}
            projection = {"config_sha256": runner.sha(config_path), "source_manifest_sha256": "d" * 64,
                          "private_artifacts_sha256": private}
            projection_path.write_text(json.dumps(projection))
            done = {"config_sha256": runner.sha(config_path), "source_manifest_sha256": "d" * 64,
                    "private_artifacts_sha256": private}
            done_path.write_text(json.dumps(done))
            attestation = {
                "auditor_sha256": "e" * 64, "schema_version": runner.FRESHNESS_SCHEMA, "validation_passed": True,
                "historical_union_sha256": runner.HISTORICAL_FRESHNESS_POLICY["historical_union_sha256"],
                "extension_generation_audit_sha256": runner.HISTORICAL_FRESHNESS_POLICY["extension_generation_audit_sha256"],
                "excluded_identities": 2326, "fresh_identities": 388, "historical_overlap": 0,
                "projection_sha256": runner.sha(projection_path), "preparation_done_sha256": runner.sha(done_path),
                "config_sha256": runner.sha(config_path), "fresh_preparation_source_manifest_sha256": "d" * 64,
            }
            for split in ("development", "final"):
                (preparation / "private" / f"{split}-cases.jsonl").write_text("held-out sentinel")
            observed: list[Path] = []
            original_sha = runner.sha
            def observed_sha(path: Path) -> str:
                observed.append(path)
                return original_sha(path)
            with patch.object(runner, "sha", side_effect=observed_sha):
                runner.verify_metadata_only_freshness(
                    attestation=attestation, projection=projection, done=done,
                    config_path=config_path, projection_path=projection_path, done_path=done_path,
                    expected_auditor_sha256="e" * 64,
                )
            self.assertFalse(any("private" in path.parts for path in observed))

    def test_unresolved_capacity_stops_before_selected_or_heldout_private_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = (root / "output").resolve()
            with (
                patch.object(runner, "verify_admission", return_value={}),
                patch.object(runner, "verify_runtime_versions", return_value={}),
                patch.object(runner, "verify_execution_policy", return_value=runner.EXECUTION_POLICY),
                patch.object(runner, "verify_preparation", return_value={"config": valid_config(root)}),
                patch.object(runner.capacity_verifier, "CAPACITY_DONE_SHA256", None),
                patch.object(runner, "load_budget_cases", side_effect=AssertionError("private cases were read")) as cases,
            ):
                with self.assertRaisesRegex(ValueError, "DONE pin is unresolved"):
                    runner.run(
                        mode="smoke", budget=8192, output=output, preparation=root / "preparation", audit=root / "audit",
                        expected_auditor_sha256="a" * 64, public_manifest=root / "public.json",
                        preparer_path=root / "prepare_campaign_v4.py", source_manifest=root / "source.json",
                        selection_path=root / "selection.json", selection_done=root / "selection-done.json",
                        selection_reservation=root / "selection-reservation.json", selector_source=root / "selector.py",
                        capacity_root=root / "capacity", capacity_source=root / "capacity.py",
                        capacity_source_manifest=root / "capacity-source.json", parent=root / "parent.pt",
                        campaign_lock=root / "campaign.lock",
                    )
            cases.assert_not_called()

    def test_admission_inventory_records_capacity_gate_source_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            flat = Path(temporary)
            source_files = {}
            for name in runner.V4_SOURCE_FILES:
                path = flat / name
                path.write_text(name)
                source_files[name] = runner.sha(path)
            inventory = runner.admission_source_inventory(flat / "prepare_campaign_v4.py", source_files)
            gate = Path(runner.verify_training_capacity.__code__.co_filename).resolve()
            self.assertEqual(
                inventory["verify_training_capacity_v3.py"],
                {"path": str(gate), "sha256": runner.sha(gate)},
            )
            self.assertEqual(
                set(runner.runtime_source_provenance(inventory)),
                runner.RUNTIME_SOURCE_FILES,
            )
            (flat / "prepare_campaign_v4.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "prepared v4 source differs"):
                runner.admission_source_inventory(flat / "prepare_campaign_v4.py", source_files)

    def test_runtime_source_provenance_rehashes_execution_closure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory = {}
            for name in runner.RUNTIME_SOURCE_FILES:
                path = root / name
                path.write_text(name)
                inventory[name] = {"path": str(path), "sha256": runner.sha(path)}
            self.assertEqual(
                set(runner.runtime_source_provenance(inventory)),
                runner.RUNTIME_SOURCE_FILES,
            )
            (root / "long_context_runtime_v6.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "runtime source provenance differs"):
                runner.runtime_source_provenance(inventory)

    def test_exact_attention_recompute_counters_are_required(self) -> None:
        self.assertEqual(
            runner.validate_attention_recompute_counters(runner.ATTENTION_COUNTERS),
            runner.ATTENTION_COUNTERS,
        )
        missing_mask = dict(runner.ATTENTION_COUNTERS)
        missing_mask["masked_calls"] -= 1
        with self.assertRaisesRegex(RuntimeError, "exact masked full update"):
            runner.validate_attention_recompute_counters(missing_mask)
        boolean_count = dict(runner.ATTENTION_COUNTERS)
        boolean_count["delegated_calls"] = True
        with self.assertRaisesRegex(RuntimeError, "exact masked full update"):
            runner.validate_attention_recompute_counters(boolean_count)

    def test_capacity_v6_source_pins_and_unresolved_terminal_fail_closed(self) -> None:
        self.assertEqual(
            runner.capacity_verifier.CAPACITY_RUNNER_SHA256,
            "161b7df70a9dbed0bbc09b6e0ec7e5d07c4860379a980e31cbb9a3b2d6a1a9c5",
        )
        self.assertEqual(
            runner.capacity_verifier.CAPACITY_SOURCE_MANIFEST_SHA256,
            "5f6508a21c6e254b5b868d1c2488bca94a83bdd43e9574bcc905bf8c9d5ef2d6",
        )
        self.assertEqual(
            runner.capacity_verifier.CANONICAL_QUALIFICATION_DONE_SHA256,
            "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644",
        )
        with patch.object(runner.capacity_verifier, "CAPACITY_DONE_SHA256", None):
            with self.assertRaisesRegex(ValueError, "DONE pin is unresolved"):
                runner.capacity_admission_policy()
        with (
            patch.object(runner, "CAPACITY_SOURCE_MANIFEST_SHA256", "c" * 64),
            patch.object(runner.capacity_verifier, "CAPACITY_SOURCE_MANIFEST_SHA256", "c" * 64),
            patch.object(runner.capacity_verifier, "CAPACITY_DONE_SHA256", "a" * 64),
        ):
            policy = runner.capacity_admission_policy()
        self.assertEqual(policy["capacity_done_sha256"], "a" * 64)
        with (
            patch.object(runner, "CAPACITY_SOURCE_MANIFEST_SHA256", "c" * 64),
            patch.object(runner.capacity_verifier, "CAPACITY_SOURCE_MANIFEST_SHA256", "c" * 64),
            patch.object(runner.capacity_verifier, "CAPACITY_DONE_SHA256", "a" * 64),
            patch.object(runner.capacity_verifier, "CAPACITY_RUNNER_SHA256", "b" * 64),
        ):
            with self.assertRaisesRegex(ValueError, "source/qualification policy differs"):
                runner.capacity_admission_policy()

    def test_selected_parent_requires_pinned_authorization_and_transfer_receipt(self) -> None:
        with patch.object(runner, "TRANSFER_RECEIPT_SHA256", None):
            with self.assertRaisesRegex(ValueError, "receipt pin is unresolved"):
                runner.verify_parent_transfer(Path(runner.PARENT_DESTINATION_PATH))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            parent = folder / "step-00512.pt"
            parent.write_bytes(b"selected-parent")
            parent_sha = runner.sha(parent)
            approval = {
                "recorded_at": 1.0,
                "user_message": "start it all",
                "responding_to": "disclosed selected parent transfer",
                "source_host": runner.PARENT_SOURCE_HOST,
                "destination_host": runner.PARENT_DESTINATION_HOST,
                "authorized_source_manifest_sha256": runner.PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256,
                "authorized_parent_source": runner.PARENT_SOURCE_PATH,
                "authorized_parent_destination": str(parent),
                "authorized_parent_bytes": parent.stat().st_size,
                "authorized_parent_sha256": parent_sha,
                "scope": "selected parent only",
                "choice": "selected_mapper_continuations",
                "prior_automatic_review_denials_disclosed": True,
            }
            approval_path = folder / "USER-APPROVAL.json"
            approval_path.write_text(json.dumps(approval, sort_keys=True))
            approval_sha = runner.sha(approval_path)
            receipt = {
                "schema": "selected-parent-transfer-v1",
                "status": "complete",
                "source_host": runner.PARENT_SOURCE_HOST,
                "destination_host": runner.PARENT_DESTINATION_HOST,
                "source_path": runner.PARENT_SOURCE_PATH,
                "destination_path": str(parent),
                "bytes": parent.stat().st_size,
                "sha256": parent_sha,
                "approval_sha256": approval_sha,
                "source_verified_epoch": 1.0,
                "destination_verified_epoch": 2.0,
                "source_preserved": True,
                "transfer_method": "scp-3-selected-file-only",
                "destination_machine_sha256": runner.A100_MACHINE_SHA256,
                "mode": "0400",
            }
            receipt_path = folder / "TRANSFER-VERIFIED.json"
            receipt_path.write_text(json.dumps(receipt, sort_keys=True))
            parent.chmod(0o400)
            with (
                patch.object(runner, "PARENT_DESTINATION_PATH", str(parent)),
                patch.object(runner, "PARENT_BYTES", parent.stat().st_size),
                patch.object(runner, "PARENT_SHA256", parent_sha),
                patch.object(runner, "USER_APPROVAL_SHA256", approval_sha),
                patch.object(runner, "TRANSFER_RECEIPT_SHA256", runner.sha(receipt_path)),
            ):
                verified = runner.verify_parent_transfer(parent)
                self.assertEqual(verified["parent_sha256"], parent_sha)
                parent.chmod(0o600)
                parent.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "transferred bytes differ"):
                    runner.verify_parent_transfer(parent)

    def test_runtime_binding_delegates_to_v5_and_requires_sdpa_mask(self) -> None:
        policy = runner.attention_recompute.attention_recompute_policy()
        registration = {
            **policy,
            "registered": True,
            "mask_is_sdpa_mask": True,
            "attention_callable": "sdpa_recompute_kv_forward",
        }
        target_config = SimpleNamespace(
            max_position_embeddings=65536,
            rope_scaling={
                "type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 32768,
            },
            _attn_implementation=runner.attention_recompute.ATTENTION_ALIAS,
        )
        runtime = SimpleNamespace(
            source=SimpleNamespace(
                config=SimpleNamespace(_attn_implementation="sdpa"),
                hf_device_map={"": 0},
            ),
            target=SimpleNamespace(config=target_config),
            target_device_map=runner.contiguous_rebalanced_qwen_device_map(80),
            attention_recompute_provenance=registration,
        )
        typed_runtime = cast(runner.LongContextRuntime, runtime)
        config: dict[str, Any] = {"target_runtime_config": runner.TARGET_RUNTIME_CONFIG}
        rebalanced = {
            "source_parameter_devices": ["cuda:0"],
            "expected_target_device_map": runner.contiguous_rebalanced_qwen_device_map(80),
            "actual_target_device_map": runner.contiguous_rebalanced_qwen_device_map(80),
            "qwen_mlp": {"chunk_wrapper_installed": False},
        }
        with patch.object(
            runner.attention_recompute,
            "attention_recompute_registration",
            return_value=registration,
        ), patch.object(runner, "verify_rebalanced_runtime", return_value=rebalanced) as verify:
            binding = runner.validate_runtime_binding(typed_runtime, config)
        verify.assert_called_once_with(typed_runtime, config)
        self.assertTrue(binding["attention_recompute"]["registered"])
        self.assertTrue(binding["attention_recompute"]["mask_is_sdpa_mask"])

        wrong_mask = {**registration, "mask_is_sdpa_mask": False}
        with patch.object(
            runner.attention_recompute,
            "attention_recompute_registration",
            return_value=wrong_mask,
        ), patch.object(runner, "verify_rebalanced_runtime", return_value=rebalanced):
            with self.assertRaisesRegex(RuntimeError, "registration/mask differs"):
                runner.validate_runtime_binding(typed_runtime, config)

    def test_actual_v4_seed_and_source_inventory_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = valid_config(Path(temporary))
            runner.verify_preparation_config(config)

    def test_v6_source_uses_native_mlp_and_never_clears_allocator_cache(self) -> None:
        source = Path(runner.__file__).read_text()
        self.assertNotIn("qwen_mlp_chunk", source)
        self.assertNotIn("torch.cuda.empty_cache(", source)
        self.assertIn("long_context_runtime_v6", source)
        self.assertIn("verify_training_capacity_v3", source)

    def test_mutated_v4_seed_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = valid_config(Path(temporary))
            changed = copy.deepcopy(config)
            changed["splits"]["train"]["seed"] = 202610092
            with self.assertRaisesRegex(ValueError, "v4 preparation config"):
                runner.verify_preparation_config(changed)

    def test_missing_selection_proof_binding_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = valid_config(Path(temporary))
            config["selection_done_sha256"] = "not-a-digest"
            with self.assertRaisesRegex(ValueError, "v4 preparation config"):
                runner.verify_preparation_config(config)


if __name__ == "__main__":
    unittest.main()
