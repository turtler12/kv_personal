#!/usr/bin/env python3
"""Failure-mode checks for the retained 30B rank-sweep aggregator."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


class FullWorkflowIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.experiment = Path(self.temporary.name) / "experiment"
        self.middle = self.experiment / "rank-sweep-middle-r4-r16"
        self.initial = self.experiment / "rank-sweep-r2-r8-r32"
        self.train_hashes = [f"train-{index}" for index in range(32)]
        self.validation_hashes = [f"val-{index}" for index in range(4)]
        for base_mode in subject.BASE_MODES:
            for rank in subject.RANKS:
                self.write_arm(base_mode, rank)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def arm_dir(self, base_mode: str, rank: int) -> Path:
        if rank == 8:
            return self.experiment / f"{base_mode}-residual-r8"
        if rank in {2, 32}:
            return self.initial / f"{base_mode}-residual-r{rank}"
        return self.middle / f"{base_mode}-residual-r{rank}"

    def write_arm(self, base_mode: str, rank: int) -> None:
        directory = self.arm_dir(base_mode, rank)
        directory.mkdir(parents=True, exist_ok=True)
        rows = MetricValidationTests.rows(base_mode)
        (directory / "metrics.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )
        expected_step = subject.EXPECTED_TRAIN_STEPS[base_mode]
        (directory / "progress.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "step": expected_step,
                    "summary": {
                        "base_mode": base_mode,
                        "rank": rank,
                    },
                }
            )
        )
        (directory / "sample_manifest.json").write_text(
            json.dumps(
                {
                    "base_mode": base_mode,
                    "train": self.train_hashes,
                    "validation": self.validation_hashes,
                }
            )
        )

    def run_full_workflow(self) -> dict[str, object]:
        output_path = self.middle / "summary.json"
        with mock.patch.multiple(
            subject,
            HERE=self.middle,
            EXPERIMENT=self.experiment,
            INITIAL_SWEEP=self.initial,
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                subject.main(output_path=output_path, schema_version="synthetic/v1")
        return json.loads(output_path.read_text())

    def test_complete_ten_arm_cross_bundle_workflow(self) -> None:
        payload = self.run_full_workflow()
        self.assertEqual(payload["schema_version"], "synthetic/v1")
        self.assertEqual(len(payload["results_sorted_by_validation_kl32"]), 10)
        self.assertEqual(len(payload["sample_manifest_checks"]), 10)
        self.assertTrue(
            all(
                row["train_matches_rank8_reference"]
                and row["validation_matches_rank8_reference"]
                for row in payload["sample_manifest_checks"]
            )
        )

    def test_corrupted_initial_sweep_dependency_fails_closed(self) -> None:
        path = self.arm_dir("direct", 2) / "metrics.jsonl"
        rows = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        rows = [
            row
            for row in rows
            if not (row["split"] == "val" and row["step"] == 20)
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(subject.ArtifactValidationError, "validation steps"):
            self.run_full_workflow()


if __name__ == "__main__":
    unittest.main()
