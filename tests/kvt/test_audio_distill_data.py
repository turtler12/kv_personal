from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kvt.audio_distill_data import (
    MODEL_ID,
    MODEL_REVISION,
    BuildConfig,
    TeacherConfig,
    build_dataset,
    capture_teacher,
    normalize_mcq_answer,
    parse_prediction,
    prediction_is_correct,
    prompt_hash,
    row_to_record,
    select_splits,
    shard_for,
)


def _record(record_id: str, domain: str, category: str, prompt: str, reference: str = "A") -> dict:
    return {
        "id": record_id,
        "domain": domain,
        "split": "",
        "prompt": prompt,
        "reference": reference,
        "task_type": "qa" if domain == "sd-qa" else "mcq",
        "source_path": f"/{domain}.parquet",
        "source_row": int(record_id.strip("r") or 0),
        "category": category,
    }


class TestRecordUtilities(unittest.TestCase):
    def test_voicebench_aliases_and_mcq_format(self):
        record = row_to_record(
            "mmsu",
            Path("subject.parquet"),
            3,
            {"query": "Which one?", "options": ["red", "blue"], "label": 1, "subject": "Law"},
        )
        self.assertEqual(record["reference"], "B")
        self.assertEqual(record["category"], "law")
        self.assertEqual(record["task_type"], "mcq")
        self.assertIn("A. red", record["prompt"])
        self.assertTrue(record["prompt"].endswith("`Answer: X`."))

    def test_embedded_voicebench_choices_are_accepted_without_duplication(self):
        prompt = "Question?\nA. x\nB. y\nC. z\nD. w\nWhat is the answer..."
        record = row_to_record(
            "openbookqa", Path("openbookqa.parquet"), 0, {"prompt": prompt, "reference": "A"}
        )
        self.assertEqual(record["prompt"], prompt)
        self.assertEqual(record["prompt"].count("A. x"), 1)
        self.assertEqual(record["reference"], "A")

    def test_answer_normalization_and_prediction(self):
        self.assertEqual(normalize_mcq_answer("blue", ["red", "blue"]), "B")
        self.assertEqual(parse_prediction("Short reason. Answer: c", "mcq"), "C")
        self.assertTrue(prediction_is_correct("C", "c", "mcq"))
        self.assertTrue(prediction_is_correct("  Paris ", "paris", "qa"))

    def test_sharding_is_stable_and_validated(self):
        assignments = [shard_for(f"id-{index}", 3) for index in range(20)]
        self.assertEqual(assignments, [shard_for(f"id-{index}", 3) for index in range(20)])
        self.assertTrue(all(0 <= value < 3 for value in assignments))
        with self.assertRaises(ValueError):
            shard_for("x", 0)


class TestSplitSelection(unittest.TestCase):
    def _records(self):
        rows = []
        for index in range(7):
            rows.append(_record(f"r{index}", "openbookqa", "openbookqa", f"obqa prompt {index}"))
        rows += [
            _record("r7", "mmsu", "math", "seen math"),
            _record("r8", "mmsu", "law", "held law"),
            _record("r9", "mmsu", "health", "held health"),
            _record("r10", "sd-qa", "sd-qa", "spoken direct question", "direct answer"),
        ]
        return rows

    def _config(self, root: str = "."):
        return BuildConfig(
            roots=(root,), output="out.jsonl", manifest="manifest.json", seed="fixed",
            train_limit=4, val_limit=2, id_test_limit=1, ood_subject_limit=2, ood_task_limit=1,
        )

    def test_exact_deterministic_splits_and_whole_category_holdout(self):
        first = select_splits(self._records(), self._config())
        second = select_splits(list(reversed(self._records())), self._config())
        self.assertEqual(first, second)
        counts = {split: sum(row["split"] == split for row in first)
                  for split in ("train", "val", "id_test", "ood_subject", "ood_task")}
        self.assertEqual(counts, {"train": 4, "val": 2, "id_test": 1, "ood_subject": 2, "ood_task": 1})
        self.assertEqual({row["category"] for row in first if row["split"] == "ood_subject"}, {"law", "health"})
        self.assertFalse({row["category"] for row in first if row["split"] == "train"} & {"law", "health"})
        train_hashes = {prompt_hash(row["prompt"]) for row in first if row["split"] == "train"}
        eval_hashes = {prompt_hash(row["prompt"]) for row in first if row["split"] != "train"}
        self.assertFalse(train_hashes & eval_hashes)

    def test_zero_train_limit_uses_all_rows_after_eval_reservations(self):
        config = BuildConfig(
            roots=(".",), output="out.jsonl", manifest="manifest.json", seed="fixed",
            train_limit=0, val_limit=2, id_test_limit=1, ood_subject_limit=2, ood_task_limit=1,
        )
        selected = select_splits(self._records(), config)
        self.assertEqual(sum(row["split"] == "train" for row in selected), 5)
        self.assertEqual(sum(row["split"] == "val" for row in selected), 2)
        self.assertEqual(sum(row["split"] == "id_test" for row in selected), 1)

    def test_fails_closed_on_train_eval_prompt_overlap(self):
        rows = self._records()
        rows[-1] = {**rows[-1], "prompt": rows[0]["prompt"]}
        with self.assertRaisesRegex(ValueError, "prompt-hash overlap"):
            select_splits(rows, self._config())

    def test_missing_heldout_category_and_short_pool_fail(self):
        without_health = [row for row in self._records() if row["category"] != "health"]
        with self.assertRaisesRegex(ValueError, "held-out MMSU categories"):
            select_splits(without_health, self._config())
        short = BuildConfig(**{**self._config().__dict__, "train_limit": 100})
        with self.assertRaisesRegex(ValueError, "exceed"):
            select_splits(self._records(), short)


class TestBuildIntegration(unittest.TestCase):
    def test_build_parquets_and_manifest(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("openbookqa", "mmsu", "sd-qa"):
                (root / name).mkdir()
            pq.write_table(pa.Table.from_pylist([
                {"question": f"obqa {i}", "choices": ["yes", "no"], "answer": "A"} for i in range(5)
            ]), root / "openbookqa" / "train.parquet")
            pq.write_table(pa.Table.from_pylist([
                {"question": "math", "choices": ["1", "2"], "answer": "A", "category": "math"},
                {"question": "law", "choices": ["1", "2"], "answer": "B", "category": "law"},
                {"question": "health", "choices": ["1", "2"], "answer": "A", "category": "health"},
            ]), root / "mmsu" / "test.parquet")
            pq.write_table(pa.Table.from_pylist([
                {"question": "direct", "answer": "response"},
            ]), root / "sd-qa" / "test.parquet")
            output, manifest = root / "data.jsonl", root / "manifest.json"
            config = BuildConfig(
                roots=(str(root),), output=str(output), manifest=str(manifest), seed="s",
                train_limit=3, val_limit=1, id_test_limit=1, ood_subject_limit=2, ood_task_limit=1,
            )
            rows, metadata = build_dataset(config)
            self.assertEqual(len(rows), 8)
            self.assertEqual(json.loads(manifest.read_text())["model_pins"]["teacher"], {
                "model_id": MODEL_ID, "revision": MODEL_REVISION,
            })
            self.assertEqual(metadata["counts"]["ood_subject"], 2)
            self.assertEqual(len(metadata["source_sha256s"]), 3)
            self.assertEqual(len(output.read_text().splitlines()), 8)
            before = output.read_bytes()
            build_dataset(config)
            self.assertEqual(output.read_bytes(), before)


class TestTeacherCapture(unittest.TestCase):
    def test_resume_safe_capture_and_schema(self):
        records = [
            _record("r1", "openbookqa", "openbookqa", "question one", "B"),
            _record("r2", "sd-qa", "sd-qa", "question two", "Paris"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.jsonl"
            output_path = Path(directory) / "teacher.jsonl"
            input_path.write_text("".join(json.dumps(row) + "\n" for row in records))
            config = TeacherConfig(input=str(input_path), output=str(output_path), flush_every=1)
            responses = iter([
                {"teacher_text": "Reason. Answer: B", "teacher_token_ids": [1, 2],
                 "teacher_token_topk": [{"token_id": 1, "topk_token_ids": [1], "topk_logprobs": [-0.1]},
                                        {"token_id": 2, "topk_token_ids": [2], "topk_logprobs": [-0.2]}]},
                {"teacher_text": "Paris", "teacher_token_ids": [3],
                 "teacher_token_topk": [{"token_id": 3, "topk_token_ids": [3], "topk_logprobs": [-0.3]}]},
            ])
            with mock.patch("kvt.audio_distill_data.capture_generated_tokens", side_effect=lambda *a, **k: next(responses)) as call:
                first = capture_teacher(config, model=object(), tokenizer=object())
                second = capture_teacher(config, model=object(), tokenizer=object())
            self.assertEqual(call.call_count, 2)
            self.assertEqual(first, second)
            self.assertEqual(len(list(output_path.open())), 2)
            self.assertTrue(all(row["teacher_correct"] for row in first))
            self.assertEqual(first[0]["teacher_revision"], MODEL_REVISION)
            self.assertIn("teacher_token_topk", first[0])

    def test_only_requested_shard_is_captured(self):
        records = [_record(f"r{i}", "sd-qa", "sd-qa", f"q{i}", "ok") for i in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.jsonl"
            output_path = Path(directory) / "teacher.jsonl"
            input_path.write_text("".join(json.dumps(row) + "\n" for row in records))
            config = TeacherConfig(input=str(input_path), output=str(output_path), shard_id=1, num_shards=3)
            fake = {"teacher_text": "ok", "teacher_token_ids": [1],
                    "teacher_token_topk": [{"token_id": 1, "topk_token_ids": [1], "topk_logprobs": [0.0]}]}
            with mock.patch("kvt.audio_distill_data.capture_generated_tokens", return_value=fake):
                result = capture_teacher(config, model=object(), tokenizer=object())
            self.assertEqual({row["id"] for row in result},
                             {row["id"] for row in records if shard_for(row["id"], 3) == 1})


if __name__ == "__main__":
    unittest.main()
