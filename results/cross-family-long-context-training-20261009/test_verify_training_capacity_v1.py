#!/usr/bin/env python3
"""Strict CPU tests for the unresolved public-capacity-v2 training gate."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import verify_training_capacity_v1 as capacity


class CapacityGateTests(unittest.TestCase):
    def test_running_capacity_with_unresolved_done_pin_fails_before_any_evidence_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "run_public_capacity_v2.py"
            manifest = root / "source.json"
            source.write_text("not read while DONE is unresolved")
            manifest.write_text("not read while DONE is unresolved")
            with self.assertRaisesRegex(ValueError, "DONE pin is unresolved"):
                capacity.verify_training_capacity(
                    capacity_root=root, capacity_source=source, capacity_source_manifest=manifest
                )

    def test_historical_source_paths_are_validated_by_name_and_digest_without_local_path_equality(self) -> None:
        inventory = {
            "run_public_capacity_v2.py": {
                "path": "/home/ubuntu/public-capacity-src-v2/run_public_capacity_v2.py",
                "sha256": "a" * 64,
            }
        }
        self.assertEqual(capacity._source_digests(inventory), {"run_public_capacity_v2.py": "a" * 64})
        bad = json.loads(json.dumps(inventory))
        bad["run_public_capacity_v2.py"]["path"] = "/home/ubuntu/public-capacity-src-v2/not-that-name.py"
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
            source = root / "run_public_capacity_v2.py"
            source.write_text("runner")
            files = {"run_public_capacity_v2.py": capacity.sha(source)}
            inventory = {}
            for index, (name, relative) in enumerate(capacity.SHARED_HELPERS.items()):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"helper-{index}")
                files[relative] = capacity.sha(path)
                inventory[name] = {"path": str(path), "sha256": files[relative]}
            manifest = root / "source-manifest.json"
            manifest.write_text(json.dumps({"version": "public-capacity-src-v2", "files": files}, sort_keys=True))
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
            "capacity_target_placement": {"model.layers.0": 0},
        }
        current = {name: {"sha256": digest} for name, digest in helpers.items()}
        capacity.verify_training_capacity_compatibility(
            evidence,
            current_source_inventory=current,
            training_config={"public_model_manifest_sha256": "b" * 64, "target_runtime_config": capacity.TARGET_RUNTIME_CONFIG},
            expected_target_placement={"model.layers.0": 0},
        )
        current["canonical_mapper.py"]["sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "runtime/helper"):
            capacity.verify_training_capacity_compatibility(
                evidence,
                current_source_inventory=current,
                training_config={"public_model_manifest_sha256": "b" * 64, "target_runtime_config": capacity.TARGET_RUNTIME_CONFIG},
                expected_target_placement={"model.layers.0": 0},
            )


if __name__ == "__main__":
    unittest.main()
