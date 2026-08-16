#!/usr/bin/env python3
"""Failure-mode checks for the retained 30B rank-sweep aggregator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import analyze_complete_rank_sweep as subject


class MetricValidationTests(unittest.TestCase):
    @staticmethod
    def rows(base_mode: str) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        total = subject.EXPECTED_TRAIN_STEPS[base_mode]
        for step in range(1, total + 1):
            rows.append(
                {
                    "base_mode": base_mode,
                    "split": "train",
                    "step": step,
                    "kl32": 0.02,
                    "top1": 0.9,
                }
            )
            if step % 5 == 0:
                rows.append(
                    {
                        "base_mode": base_mode,
                        "split": "val",
                        "step": step,
                        "kl32": 0.01,
                        "top1": 0.95,
                    }
                )
        return rows

    def validate(self, rows: list[dict[str, object]], base_mode: str = "direct"):
        return subject.validate_metric_rows(
            rows,
            base_mode=base_mode,
            rank=4,
            path=Path("synthetic-metrics.jsonl"),
        )

    def test_accepts_complete_direct_and_ridge_histories(self) -> None:
        self.assertEqual(len(self.validate(self.rows("direct"))), 8)
        self.assertEqual(len(self.validate(self.rows("ridge"), "ridge")), 16)

    def test_rejects_missing_train_step(self) -> None:
        rows = [
            row
            for row in self.rows("direct")
            if not (row["split"] == "train" and row["step"] == 17)
        ]
        with self.assertRaisesRegex(subject.ArtifactValidationError, "train steps"):
            self.validate(rows)

    def test_rejects_duplicate_validation_step(self) -> None:
        rows = self.rows("direct")
        duplicate = next(row.copy() for row in rows if row["split"] == "val")
        rows.append(duplicate)
        with self.assertRaisesRegex(subject.ArtifactValidationError, "validation steps"):
            self.validate(rows)

    def test_rejects_nonfinite_kl(self) -> None:
        rows = self.rows("direct")
        rows[0]["kl32"] = float("nan")
        with self.assertRaisesRegex(subject.ArtifactValidationError, "finite"):
            self.validate(rows)

    def test_rejects_out_of_range_top1(self) -> None:
        rows = self.rows("direct")
        rows[0]["top1"] = 1.01
        with self.assertRaisesRegex(subject.ArtifactValidationError, r"\[0, 1\]"):
            self.validate(rows)

    def test_rejects_base_mode_drift(self) -> None:
        rows = self.rows("direct")
        rows[0]["base_mode"] = "ridge"
        with self.assertRaisesRegex(subject.ArtifactValidationError, "base_mode"):
            self.validate(rows)


class ArtifactValidationTests(unittest.TestCase):
    def test_rejects_incomplete_progress(self) -> None:
        progress = {
            "status": "running",
            "step": 39,
            "summary": {"base_mode": "direct", "rank": 4},
        }
        with self.assertRaisesRegex(subject.ArtifactValidationError, "complete step 40"):
            subject.validate_progress(
                progress,
                base_mode="direct",
                rank=4,
                path=Path("progress.json"),
            )

    def test_rejects_manifest_sample_drift(self) -> None:
        reference = {"train": [str(i) for i in range(32)], "validation": ["a"] * 4}
        manifest = {
            "base_mode": "direct",
            "train": reference["train"],
            "validation": ["different"] * 4,
        }
        with self.assertRaisesRegex(subject.ArtifactValidationError, "drifted"):
            subject.validate_manifest(
                manifest,
                reference,
                base_mode="direct",
                rank=4,
                path=Path("sample_manifest.json"),
            )

    def test_rejects_malformed_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            path.write_text(json.dumps({"split": "train"}) + "\n{broken\n")
            with self.assertRaisesRegex(subject.ArtifactValidationError, "invalid JSON"):
                subject.read_jsonl(path)

    def test_rejects_nonobject_jsonl_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            path.write_text("[]\n")
            with self.assertRaisesRegex(subject.ArtifactValidationError, "JSON object"):
                subject.read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
