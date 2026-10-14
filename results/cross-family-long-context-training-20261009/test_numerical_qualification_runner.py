#!/usr/bin/env python3
"""CPU-only schema and fail-closed tests for numerical_qualification_runner."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import numerical_qualification_runner as runner


def leaf(kind: str, *, passed: bool = True, relative: float = 0.0) -> dict[str, Any]:
    return {
        "finite": True,
        "elementwise_passed": passed,
        "relative_l2_passed": passed,
        "original_thresholds_passed": passed,
        "relative_l2_error": relative,
        "max_abs_error": 0.0,
        "error_l2_norm": relative,
        "left_l2_norm": 1.0,
        "reference_l2_norm": 1.0,
        "tolerance": dict(runner.original.TOLERANCES[kind]),
    }


def crossing_result(*, passed: bool = True) -> dict[str, Any]:
    pairs = ["B_full_new__versus__A_full_old", "D_streamed__versus__C_chunked_old"]
    metrics = {name: leaf("metrics", passed=passed) for name in ("ce", "hinge", "loss", "gradient_norm")}
    return {
        "schema_version": "long-context-tiny-mapper-crossing/v1",
        "status": "diagnostic_complete",
        "no_public_checkpoint_loaded": True,
        "no_private_input_read": True,
        "source_sha256": runner.crossing_source_index(),
        "contexts": 4,
        "questions_per_variant": 32,
        "supervised_tokens_per_variant": 64,
        "cuda_sharding_verified": True,
        "finished": 20.0,
        "forward_crossing": [{
            "context": context,
            "bf16_cache": {
                pair: {
                    str(layer): {"key": leaf("cache", passed=passed), "value": leaf("cache", passed=passed)}
                    for layer in range(2)
                }
                for pair in pairs
            },
        } for context in range(4)],
        "gradient_crossing": {
            pair: {"clipped_gradients": {"down": leaf("gradient", passed=passed), "up": leaf("gradient", passed=passed)},
                   "logits": leaf("logits", passed=passed), "metrics": metrics}
            for pair in pairs
        },
    }


class NumericalQualificationSchemaTests(unittest.TestCase):
    def test_policy_is_exact_predeclared_matrix(self) -> None:
        policy = runner.load_policy()
        self.assertEqual(len(runner.matrix(policy)), 12)
        self.assertEqual(policy["qualification"]["gradient_relative_l2_max"], 0.02)
        self.assertEqual(policy["qualification"]["adamw_update_relative_l2_max"], 0.03)

    def test_crossing_done_binds_result_and_required_raw_pairs(self) -> None:
        policy = runner.load_policy()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result_path = directory / "RESULT.json"
            reservation_path = directory / "RESERVED.json"
            result_path.write_text(json.dumps(crossing_result(), sort_keys=True))
            reservation_path.write_text(json.dumps({
                "schema_version": "long-context-tiny-mapper-crossing/v1",
                "status": "reserved",
                "machine_sha256": runner.original.MACHINE_SHA256,
                "source_sha256": json.loads(result_path.read_text())["source_sha256"],
                "started": 10.0,
            }, sort_keys=True))
            result = json.loads(result_path.read_text())
            result["reservation_sha256"] = runner.sha(reservation_path)
            result_path.write_text(json.dumps(result, sort_keys=True))
            done_path = directory / "DONE.json"
            done_path.write_text(json.dumps({
                "schema_version": "long-context-tiny-mapper-crossing/v1",
                "status": "diagnostic_complete",
                "diagnostics_completed": True,
                "result_sha256": runner.sha(result_path),
                "reservation_sha256": runner.sha(reservation_path),
                "source_sha256": result["source_sha256"],
            }, sort_keys=True))
            evidence = runner.load_crossing_evidence(done_path, runner.sha(done_path), policy)
        self.assertEqual(evidence["raw_pair_checks"], {
            "B_full_new__versus__A_full_old": True,
            "D_streamed__versus__C_chunked_old": True,
        })

    def test_crossing_rejects_raw_pair_failure_even_with_valid_hashes(self) -> None:
        policy = runner.load_policy()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result_path = directory / "RESULT.json"
            reservation_path = directory / "RESERVED.json"
            result_path.write_text(json.dumps(crossing_result(passed=False), sort_keys=True))
            reservation_path.write_text(json.dumps({
                "schema_version": "long-context-tiny-mapper-crossing/v1",
                "status": "reserved",
                "machine_sha256": runner.original.MACHINE_SHA256,
                "source_sha256": json.loads(result_path.read_text())["source_sha256"],
                "started": 10.0,
            }, sort_keys=True))
            result = json.loads(result_path.read_text())
            result["reservation_sha256"] = runner.sha(reservation_path)
            result_path.write_text(json.dumps(result, sort_keys=True))
            done_path = directory / "DONE.json"
            done_path.write_text(json.dumps({
                "schema_version": "long-context-tiny-mapper-crossing/v1",
                "status": "diagnostic_complete",
                "diagnostics_completed": True,
                "result_sha256": runner.sha(result_path),
                "reservation_sha256": runner.sha(reservation_path),
                "source_sha256": result["source_sha256"],
            }, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "raw converter-isolation"):
                runner.load_crossing_evidence(done_path, runner.sha(done_path), policy)

    def test_crossing_pair_rejects_empty_or_incomplete_actual_schema(self) -> None:
        result = crossing_result()
        result["forward_crossing"] = []
        self.assertFalse(runner._crossing_pair_passes(result, "B_full_new__versus__A_full_old"))
        result = crossing_result()
        result["gradient_crossing"]["B_full_new__versus__A_full_old"]["metrics"].pop("ce")
        self.assertFalse(runner._crossing_pair_passes(result, "B_full_new__versus__A_full_old"))
        result = crossing_result()
        result["gradient_crossing"]["B_full_new__versus__A_full_old"]["logits"] = {}
        self.assertFalse(runner._crossing_pair_passes(result, "B_full_new__versus__A_full_old"))

    def test_capture_check_validator_accepts_original_compact_schema(self) -> None:
        tolerance = runner.original.TOLERANCES["capture"]
        checks = [{
            "context": context,
            "source_sparse_no_dense_verified": True,
            "source": {"max_abs_error": 0.0, "relative_l2_error": 0.0, "shape": [3, 7, 256], "tolerance": tolerance},
            "target": {"max_abs_error": 0.0, "relative_l2_error": 0.0, "shape": [2, 7, 256], "tolerance": tolerance},
        } for context in range(4)]
        self.assertTrue(runner.capture_checks_pass(checks))
        checks[0]["source_sparse_no_dense_verified"] = False
        self.assertFalse(runner.capture_checks_pass(checks))

    def test_bundled_crossing_evidence_matches_the_pinned_schema(self) -> None:
        root = runner.HERE / "remote-evidence-v1" / "tiny-crossing-v1"
        evidence = runner.load_crossing_evidence(root / "DONE.json", runner.sha(root / "DONE.json"), runner.load_policy())
        self.assertTrue(all(evidence["raw_pair_checks"].values()))

    def test_global_norm_gate_keeps_original_bounds_and_requires_metric_strictness(self) -> None:
        policy = runner.load_policy()
        record = {
            "metrics": {name: leaf("metrics")
                        for name in ("ce", "mse", "hinge", "loss", "gradient_norm")},
            "clipped_gradients": {name: leaf("gradient", relative=0.02) for name in ("down", "up")},
            "adamw_deltas": {name: leaf("update", relative=0.03) for name in ("down", "up")},
        }
        self.assertTrue(runner.global_norm_pass(record, policy))
        record["clipped_gradients"]["down"]["relative_l2_error"] = 0.0200001
        self.assertFalse(runner.global_norm_pass(record, policy))

    def test_crossing_kind_specific_bounds_reject_contradictory_passing_claims(self) -> None:
        for kind in ("cache", "gradient", "logits", "metrics"):
            with self.subTest(kind=kind):
                bound = runner.original.TOLERANCES[kind]["relative_l2"]
                self.assertTrue(runner.strict_crossing_leaf_passes(leaf(kind, relative=bound), kind))
                invalid = leaf(kind, relative=bound + 1e-6)
                self.assertFalse(runner.strict_crossing_leaf_passes(invalid, kind))
                invalid = leaf(kind)
                invalid["error_l2_norm"] = bound + 1e-6
                self.assertFalse(runner.strict_crossing_leaf_passes(invalid, kind))
                invalid = leaf(kind)
                invalid["tolerance"]["relative_l2"] *= 2
                self.assertFalse(runner.strict_crossing_leaf_passes(invalid, kind))
        result = crossing_result()
        result["gradient_crossing"]["B_full_new__versus__A_full_old"]["clipped_gradients"]["down"]["relative_l2_error"] = 1000.0
        self.assertFalse(runner._crossing_pair_passes(result, "B_full_new__versus__A_full_old"))

    def test_global_gate_rejects_nonfinite_negative_boolean_or_missing_errors(self) -> None:
        policy = runner.load_policy()
        valid = {"metrics": {key: leaf("metrics") for key in runner.EXPECTED_OBJECTIVE_METRICS},
                 "clipped_gradients": {key: leaf("gradient") for key in runner.EXPECTED_GRADIENTS},
                 "adamw_deltas": {key: leaf("update") for key in runner.EXPECTED_GRADIENTS}}
        for group in ("metrics", "clipped_gradients", "adamw_deltas"):
            for invalid in (float("nan"), float("inf"), -float("inf"), -1.0, True, None):
                with self.subTest(group=group, invalid=invalid):
                    record = copy.deepcopy(valid)
                    first = next(iter(record[group].values()))
                    first["relative_l2_error"] = invalid
                    self.assertFalse(runner.global_norm_pass(record, policy))
        record = copy.deepcopy(valid)
        record["clipped_gradients"]["down"].update(elementwise_passed=False, original_thresholds_passed=False)
        self.assertTrue(runner.global_norm_pass(record, policy))
        self.assertFalse(runner.global_norm_pass({"metrics": {}, "clipped_gradients": {}, "adamw_deltas": {}}, policy))

    def test_actual_completed_diagnostic_global_observations_keep_their_result(self) -> None:
        result = json.loads((runner.HERE / "remote-evidence-v1" / "tiny-diagnostic-v1" / "RESULT.json").read_bytes())
        record = result["comparisons"]["streamed_checkpoint__versus__fresh_full_serial"]
        self.assertTrue(runner.global_norm_pass(record, runner.load_policy()))
        self.assertFalse(runner.strict_original_pass(record))

    def test_source_recheck_includes_executed_training_admission_helper(self) -> None:
        path = Path(runner.training.__file__).resolve()
        self.assertEqual(runner.source_index()["run_training.py"], {"path": str(path), "sha256": runner.sha(path)})


if __name__ == "__main__":
    unittest.main()
