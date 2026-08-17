#!/usr/bin/env python3
"""Tests for the final-acceptance artifact contract and decision gates."""

from __future__ import annotations

import copy
import importlib.util
import json
import unittest
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ANALYZER = HERE / "analyze_final_acceptance.py"
REAL_FINAL = (
    ROOT
    / "results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z"
    / "rank8-lr3e-4"
)


def load_analyzer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("final_acceptance", ANALYZER)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load final acceptance analyzer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ANALYSIS = load_analyzer()


def record(path: str, id_prefix: str = "") -> dict:
    summary = json.loads((REAL_FINAL / "final_summary.json").read_text())
    samples = json.loads((REAL_FINAL / "final_samples.json").read_text())
    if id_prefix:
        samples = copy.deepcopy(samples)
        for row in samples:
            row["sample_id"] = id_prefix + row["sample_id"]
    return {"path": path, "summary": summary, "samples": samples}


def complete_payload() -> dict:
    comparable = record("/run/final-comparable-offset0/final_summary.json")
    replication = record(
        "/run/final-replication-offset28/final_summary.json", id_prefix="replication:"
    )
    legacy = copy.deepcopy(comparable)
    legacy["path"] = "/legacy/final_summary.json"
    return {
        "updated_at_utc": "2026-08-17T00:00:00+00:00",
        "training_host": {
            "campaign": {
                "complete": True,
                "failed": False,
                "selection": {"selected": {"name": "fixture"}},
                "grid": [{"status": "complete"}] * 10,
                "finals": [comparable, replication],
            },
            "queued_final": {
                "complete": True,
                "failed": False,
                "finals": [legacy],
            },
        },
    }


def set_residual_deltas(final_record: dict, deltas: list[float]) -> None:
    rows = final_record["samples"]
    if len(rows) != len(deltas):
        raise ValueError("delta count mismatch")
    for row, delta in zip(rows, deltas, strict=True):
        row["residual_kl32"] = float(row["ridge_kl32"]) + delta
    final_record["summary"]["residual_kl32"] = sum(
        float(row["residual_kl32"]) for row in rows
    ) / len(rows)


class FinalAcceptanceTests(unittest.TestCase):
    def test_complete_contract_uses_paired_final_evidence(self) -> None:
        result = ANALYSIS.analyze(complete_payload())
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["generalizes_vs_static_ridge"])
        self.assertFalse(result["beats_legacy_residual"])
        self.assertEqual(
            result["verdict"], "confirmed_generalization_not_better_than_legacy"
        )
        self.assertFalse(result["validation_used_for_final_verdict"])

    def test_confirmed_and_better_than_legacy_branch(self) -> None:
        payload = complete_payload()
        legacy = payload["training_host"]["queued_final"]["finals"][0]
        set_residual_deltas(legacy, [0.01] * 28)
        result = ANALYSIS.analyze(payload)
        self.assertEqual(
            result["verdict"],
            "confirmed_generalization_and_improvement_over_legacy",
        )
        self.assertTrue(result["beats_legacy_residual"])

    def test_directionally_positive_not_confirmed_branch(self) -> None:
        payload = complete_payload()
        inconclusive = [-0.001, 0.0009] * 14
        for final_record in payload["training_host"]["campaign"]["finals"]:
            set_residual_deltas(final_record, inconclusive)
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["verdict"], "directionally_positive_not_confirmed")
        self.assertFalse(result["generalizes_vs_static_ridge"])

    def test_does_not_generalize_branch(self) -> None:
        payload = complete_payload()
        replication = payload["training_host"]["campaign"]["finals"][1]
        set_residual_deltas(replication, [0.001] * 28)
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["verdict"], "tuned_residual_does_not_generalize")
        self.assertEqual(
            result["recommended_llama_strategy"],
            "ridge_only",
        )

    def test_overlapping_replication_is_invalid(self) -> None:
        payload = complete_payload()
        payload["training_host"]["campaign"]["finals"][1] = record(
            "/run/final-replication-offset28/final_summary.json"
        )
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("overlap", result["error"])

    def test_aggregate_mismatch_is_invalid(self) -> None:
        payload = complete_payload()
        payload["training_host"]["campaign"]["finals"][0]["summary"][
            "residual_kl32"
        ] += 0.01
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("aggregate mismatch", result["error"])

    def test_cross_run_baseline_mismatch_is_invalid(self) -> None:
        payload = complete_payload()
        legacy = payload["training_host"]["queued_final"]["finals"][0]
        legacy["samples"][0]["direct_kl32"] += 0.01
        legacy["summary"]["direct_kl32"] = sum(
            float(row["direct_kl32"]) for row in legacy["samples"]
        ) / len(legacy["samples"])
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("direct_kl32 differs", result["error"])

    def test_duplicate_improved_record_is_invalid(self) -> None:
        payload = complete_payload()
        duplicate = copy.deepcopy(payload["training_host"]["campaign"]["finals"][0])
        payload["training_host"]["campaign"]["finals"].append(duplicate)
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("multiple final records", result["error"])

    def test_duplicate_legacy_record_is_invalid(self) -> None:
        payload = complete_payload()
        payload["training_host"]["queued_final"]["finals"].append(
            copy.deepcopy(payload["training_host"]["queued_final"]["finals"][0])
        )
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("multiple legacy final records", result["error"])

    def test_missing_samples_remains_blocked(self) -> None:
        payload = complete_payload()
        del payload["training_host"]["queued_final"]["finals"][0]["samples"]
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("legacy/final_samples.json", result["missing_requirements"])

    def test_failed_campaign_never_emits_acceptance(self) -> None:
        payload = complete_payload()
        payload["training_host"]["campaign"]["failed"] = True
        result = ANALYSIS.analyze(payload)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["verdict"], "experiment_failed")


if __name__ == "__main__":
    unittest.main()
