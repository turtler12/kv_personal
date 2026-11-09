from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiment import ARMS
from experiment.data import generate, make_example
from experiment.evaluate import score
from experiment.io import sha256_file, write_checksums


class HarnessTests(unittest.TestCase):
    def test_example_is_deterministic_and_exact(self):
        first = make_example(17, 20261109)
        self.assertEqual(first, make_example(17, 20261109))
        self.assertRegex(str(first["answer"]), r"^\d{2}-\d{2}-\d{2}-\d{2}$")

    def test_generation_is_byte_reproducible_and_disjoint(self):
        with tempfile.TemporaryDirectory() as temp:
            left, right = Path(temp) / "left", Path(temp) / "right"
            self.assertEqual(generate(left, 8, 4, 9), generate(right, 8, 4, 9))
            self.assertEqual(sha256_file(left / "train.jsonl"), sha256_file(right / "train.jsonl"))
            train_ids = {json.loads(line)["id"] for line in (left / "train.jsonl").read_text().splitlines()}
            heldout_ids = {json.loads(line)["id"] for line in (left / "heldout.jsonl").read_text().splitlines()}
            self.assertFalse(train_ids & heldout_ids)

    def test_exact_match_is_strict(self):
        gold = [{"id": "a", "answer": "01-02-03-04"}, {"id": "b", "answer": "05-06-07-08"}]
        predictions = [{"id": "a", "prediction": "01-02-03-04\n"}, {"id": "b", "prediction": "5-06-07-08"}]
        result = score(gold, predictions)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["failure_ids"], ["b"])

    def test_arm_contract_and_checksums(self):
        self.assertEqual(len(ARMS), 5)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x").write_text("x")
            write_checksums(root, root / "SHA256SUMS")
            text = (root / "SHA256SUMS").read_text()
            self.assertIn("  x\n", text)
            self.assertNotIn("SHA256SUMS", text)


if __name__ == "__main__":
    unittest.main()

