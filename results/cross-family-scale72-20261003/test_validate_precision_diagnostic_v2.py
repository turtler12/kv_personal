"""Focused semantic mutation tests for the precision-v2 row validator."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "validate_precision_diagnostic_v2.py"
SPEC = importlib.util.spec_from_file_location("validate_precision_diagnostic_v2", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
validator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = validator
SPEC.loader.exec_module(validator)


def fixture() -> tuple[list[dict], list[dict]]:
    cases = []
    for bucket in validator.BUCKETS:
        for base in range(8):
            prefix = f"prefix-{base}"
            for question in range(8):
                changed = question < 2
                cases.append(
                    {
                        "id": f"dev-{base}-t{bucket}-q{question}",
                        "base_id": f"dev-{base}",
                        "bucket": bucket,
                        "prefix": prefix,
                        "answer": "blue",
                        "wrong_answer": "orange" if changed else "blue",
                        "target_prefix_tokens": bucket + 7,
                    }
                )
    rows = []
    for label, runtime, variant_config in validator.VARIANTS:
        for case in cases:
            for arm in validator.ARMS:
                answer = case["answer"] if arm == "mapped" else case["wrong_answer"]
                correct = answer == case["answer"]
                counterfactual_correct = answer == case["wrong_answer"]
                rows.append(
                    {
                        "schema_version": validator.EVAL_SCHEMA,
                        "diagnostic_schema_version": validator.SCHEMA,
                        "case": case["id"],
                        "bucket": case["bucket"],
                        "arm": arm,
                        "answer": answer,
                        "gold": case["answer"],
                        "counterfactual_gold": case["wrong_answer"],
                        "counterfactual_answer_changed": case["answer"] != case["wrong_answer"],
                        "unchanged_counterfactual_allowed": True,
                        "correct": correct,
                        "counterfactual_correct": counterfactual_correct,
                        "terminated": True,
                        "generated_ids": [17],
                        "generated_tokens": [17],
                        "gold_first_token_nll": 0.1,
                        "finite_logits": True,
                        "kl_native": None,
                        "source_tokens": case["bucket"],
                        "target_prefix_tokens": case["target_prefix_tokens"],
                        "suffix_tokens": 5,
                        "prefix_cache_tokens": case["target_prefix_tokens"],
                        "first_result_cache_tokens": case["target_prefix_tokens"] + 5,
                        "final_cache_tokens": case["target_prefix_tokens"] + 6,
                        "target_input_tokens": 5,
                        "target_context_prefilled": False,
                        "target_forward_lengths": [5, 1],
                        "stage_ms": {"source_prefill": 1.0},
                        "total_first_logit_ms": 2.0,
                        "decode_ms": 1.0,
                        "timing_mode": "instrumented_breakdown",
                        "checkpoint": validator.CHECKPOINT_NAME,
                        "checkpoint_sha256": validator.CHECKPOINT_SHA256,
                        "campaign_config_sha256": "config-hash",
                        "diagnostic_variant": label,
                        "runtime_variant": runtime,
                        "variant_config": variant_config,
                        "measurement": "synchronized_development_diagnostic_not_fair_benchmark",
                    }
                )
    return cases, rows


class PrecisionRowsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cases, self.rows = fixture()

    def test_valid_complete_matrix(self) -> None:
        summary, gates = validator.validate_rows(
            self.rows, self.cases, config_sha256="config-hash"
        )
        self.assertEqual(summary["reference_fp32"]["1024"]["mapped"]["correct"], 64)
        self.assertTrue(all(gates["dense_sparse_exact"].values()))

    def test_omission_rejected(self) -> None:
        with self.assertRaisesRegex(validator.AuditError, "expected 1280 rows"):
            validator.validate_rows(
                self.rows[:-1], self.cases, config_sha256="config-hash"
            )

    def test_duplicate_rejected(self) -> None:
        mutated = copy.deepcopy(self.rows)
        mutated[-1] = copy.deepcopy(mutated[0])
        with self.assertRaisesRegex(validator.AuditError, "duplicate diagnostic row"):
            validator.validate_rows(mutated, self.cases, config_sha256="config-hash")

    def test_label_tamper_rejected(self) -> None:
        mutated = copy.deepcopy(self.rows)
        mutated[0]["gold"] = "green"
        with self.assertRaisesRegex(validator.AuditError, "gold differs"):
            validator.validate_rows(mutated, self.cases, config_sha256="config-hash")

    def test_correctness_flag_tamper_rejected(self) -> None:
        mutated = copy.deepcopy(self.rows)
        mutated[0]["correct"] = not mutated[0]["correct"]
        with self.assertRaisesRegex(validator.AuditError, "correctness differs"):
            validator.validate_rows(mutated, self.cases, config_sha256="config-hash")

    def test_eos_geometry_tamper_rejected(self) -> None:
        mutated = copy.deepcopy(self.rows)
        mutated[0]["terminated"] = False
        mutated[0]["correct"] = False
        mutated[0]["counterfactual_correct"] = False
        with self.assertRaisesRegex(validator.AuditError, "lacks EOS or max-length output"):
            validator.validate_rows(mutated, self.cases, config_sha256="config-hash")

    def test_precision_parity_tamper_reported(self) -> None:
        mutated = copy.deepcopy(self.rows)
        row = next(
            item
            for item in mutated
            if item["diagnostic_variant"] == "optimized_tf32_sparse_unfolded"
            and item["bucket"] == 1024
        )
        row["generated_ids"] = [18]
        row["generated_tokens"] = [18]
        _, gates = validator.validate_rows(
            mutated, self.cases, config_sha256="config-hash"
        )
        self.assertFalse(
            gates["dense_sparse_exact"]["tf32_1024_dense_sparse_exact_tokens_and_eos"]
        )
        self.assertTrue(
            gates["dense_sparse_exact"]["bf16_1024_dense_sparse_exact_tokens_and_eos"]
        )

    def test_execution_provenance_tamper_rejected(self) -> None:
        launch = {
            "pid": 10,
            "command": [
                "python3",
                "-u",
                str(
                    validator.REMOTE_ROOT
                    / "diagnostics-v2"
                    / "supervise_v7_precision_diagnostic_v1.py"
                ),
                "--script-sha256",
                validator.DIAGNOSTIC_SCRIPT_SHA256,
            ],
        }
        supervisor = {
            "pid": 10,
            "worker_pid": 11,
            "status": "complete",
            "exit_code": 0,
            "command": [
                str(validator.REMOTE_ROOT / "runtime-v2" / "bin" / "python"),
                "-u",
                str(
                    validator.REMOTE_ROOT
                    / "diagnostics-v2"
                    / "diagnose_v7_precision_v1.py"
                ),
                "--root",
                str(validator.REMOTE_ROOT),
                "--output",
                str(validator.REMOTE_ROOT / "precision-diagnostic-v2"),
            ],
        }
        exit_record = {"exit_code": 0, "worker_pid": 11}
        validator.validate_execution_receipts(launch, supervisor, exit_record)
        mutated = copy.deepcopy(launch)
        mutated["command"][-1] = "0" * 64
        with self.assertRaisesRegex(validator.AuditError, "launch command differs"):
            validator.validate_execution_receipts(mutated, supervisor, exit_record)


if __name__ == "__main__":
    unittest.main()
