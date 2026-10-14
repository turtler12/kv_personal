#!/usr/bin/env python3
"""CPU-only v4 trainer admission-contract tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research"))

import run_training_v4 as runner  # noqa: E402 - local test needs the repository research package on sys.path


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


class TrainingV4AdmissionTests(unittest.TestCase):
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
                patch.object(runner, "verify_preparation", return_value={"config": valid_config(root)}),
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
                inventory["verify_training_capacity_v1.py"],
                {"path": str(gate), "sha256": runner.sha(gate)},
            )
            (flat / "prepare_campaign_v4.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "prepared v4 source differs"):
                runner.admission_source_inventory(flat / "prepare_campaign_v4.py", source_files)

    def test_actual_v4_seed_and_source_inventory_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = valid_config(Path(temporary))
            runner.verify_preparation_config(config)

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
