from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from campaigns.qwen38_flagship_hillclimb_20261122.build_benchmark_spec import (
    RESULT_REQUIRED,
    ValidationError,
    build_spec,
    write_spec,
    yaml_dump,
)


class BenchmarkSpecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_run(
        self,
        directory: str,
        *,
        status: str = "completed",
        row_updates: dict[str, object] | None = None,
        metadata_updates: dict[str, object] | None = None,
    ) -> Path:
        run = self.root / directory
        run.mkdir()
        metadata: dict[str, object] = {
            "run_id": f"run-{directory}",
            "benchmark": "bcb@off",
            "arm": "map:sup1k_s2_tok",
            "model": "qwen3.8-27b",
            "status": status,
            "result_files": ["scores.jsonl"],
            "benchmark_metadata": {"dataset_revision": "frozen-revision"},
        }
        if metadata_updates:
            metadata.update(metadata_updates)
        (run / "metadata.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
        row: dict[str, object] = {
            "item_id": "item-1",
            "eval_id": "bcb@off",
            "arm": "map:sup1k_s2_tok",
            "model": "qwen3.8-27b",
            "prompt_digest": "a" * 64,
            "completion": "answer",
            "stop_reason": "stop",
            "seed": 7,
            "score": 1.0,
            "scorer": "BigCodeBench isolated pass@1",
            "result_key": "result-1",
        }
        if row_updates:
            row.update(row_updates)
        (run / "scores.jsonl").write_text(json.dumps(row, sort_keys=True) + "\n")
        return run

    def test_builds_completed_runs_and_inventories_pending_without_fake_metrics(self) -> None:
        completed = self.write_run("z-completed")
        pending = self.write_run("a-pending", status="running")
        (pending / "scores.jsonl").unlink()
        (completed / "notes.txt").write_text("durable note\n")

        spec = build_spec(self.root, "campaign")

        self.assertEqual([run["run_id"] for run in spec["completed_runs"]], ["run-z-completed"])
        self.assertEqual(spec["completed_runs"][0]["n"], 1)
        self.assertEqual(spec["completed_runs"][0]["mean_score"], 1.0)
        inventory = {entry["directory"]: entry for entry in spec["inventory"]}
        self.assertEqual(inventory["a-pending"]["status"], "running")
        self.assertNotIn("n", inventory["a-pending"])
        self.assertNotIn("mean_score", inventory["a-pending"])
        self.assertEqual(
            [artifact["path"] for artifact in inventory["z-completed"]["artifacts"]],
            ["z-completed/metadata.json", "z-completed/notes.txt", "z-completed/scores.jsonl"],
        )

    def test_required_result_fields_are_enforced_for_completed_runs(self) -> None:
        run = self.write_run("bad")
        row = json.loads((run / "scores.jsonl").read_text())
        del row["prompt_digest"]
        (run / "scores.jsonl").write_text(json.dumps(row) + "\n")

        with self.assertRaisesRegex(ValidationError, "missing required fields: prompt_digest"):
            build_spec(self.root, "campaign")

    def test_pending_required_values_are_rejected_not_fabricated(self) -> None:
        self.write_run("bad", row_updates={"score": None, "completion": "pending"})

        with self.assertRaisesRegex(ValidationError, "unresolved required fields: completion, score"):
            build_spec(self.root, "campaign")

    def test_metadata_and_results_must_agree(self) -> None:
        self.write_run("bad", row_updates={"arm": "native:receiver"})

        with self.assertRaisesRegex(ValidationError, "arm/model does not match metadata"):
            build_spec(self.root, "campaign")

    def test_result_contract_matches_frozen_required_fields(self) -> None:
        self.assertEqual(
            set(RESULT_REQUIRED),
            {
                "item_id",
                "eval_id",
                "arm",
                "model",
                "prompt_digest",
                "completion",
                "stop_reason",
                "seed",
                "score",
                "scorer",
                "result_key",
            },
        )

    def test_output_and_checksum_are_byte_deterministic(self) -> None:
        self.write_run("run")
        spec = build_spec(self.root, "campaign")
        first = self.root / "first.yaml"
        second = self.root / "second.yaml"

        first_digest = write_spec(spec, first)
        second_digest = write_spec(spec, second)

        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(first_digest, hashlib.sha256(first.read_bytes()).hexdigest())
        self.assertEqual(first_digest, second_digest)
        self.assertEqual((first.with_name("first.yaml.sha256")).read_text(), f"{first_digest}  first.yaml\n")
        self.assertTrue(yaml_dump(spec).startswith('schema_version: 1\ncampaign: "campaign"\n'))

    def test_rejects_duplicate_result_keys_across_files(self) -> None:
        run = self.write_run("bad", metadata_updates={"result_files": ["a.jsonl", "b.jsonl"]})
        row = (run / "scores.jsonl").read_text()
        (run / "scores.jsonl").unlink()
        (run / "a.jsonl").write_text(row)
        (run / "b.jsonl").write_text(row)

        with self.assertRaisesRegex(ValidationError, "duplicate result_key"):
            build_spec(self.root, "campaign")


if __name__ == "__main__":
    unittest.main()
