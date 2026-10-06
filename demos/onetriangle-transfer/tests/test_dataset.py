"""Dependency-free checks for the synthetic document-QA generator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "onetriangle_transfer_dataset", ROOT / "dataset.py"
)
assert SPEC and SPEC.loader
dataset = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = dataset
SPEC.loader.exec_module(dataset)


class DatasetTests(unittest.TestCase):
    def test_default_schema_counts_and_question_contract(self):
        corpus = dataset.build_dataset()
        self.assertEqual(
            corpus["metadata"]["split_document_counts"],
            {"train": 128, "dev": 32, "test": 64},
        )
        self.assertTrue(corpus["metadata"]["test_split_sealed_before_training"])
        self.assertFalse(corpus["metadata"]["test_outcomes_included"])
        categories = set()
        for split, expected_count in (("train", 128), ("dev", 32), ("test", 64)):
            documents = corpus["splits"][split]
            self.assertEqual(len(documents), expected_count)
            for document in documents:
                self.assertEqual(len(document["questions"]), 4)
                self.assertIn("Service deployment record:", document["context"])
                self.assertNotIn("<|im_start|>", document["context"])
                self.assertNotEqual(
                    document["control"]["wrong_context"], document["context"]
                )
                self.assertNotEqual(
                    document["control"]["wrong_context_question0_answer"],
                    document["questions"][0]["answer"],
                )
                categories.update(
                    question["category"] for question in document["questions"]
                )
        self.assertEqual(
            categories,
            {
                "service_config_lookup",
                "meeting_decision_ownership",
                "reference_id_lookup",
                "two_hop_routing_reference",
                "grounded_arithmetic_aggregation",
            },
        )

    def test_is_reproducible_and_fact_signatures_do_not_leak(self):
        first = dataset.build_dataset(
            seed=71, train_documents=4, dev_documents=3, test_documents=2
        )
        second = dataset.build_dataset(
            seed=71, train_documents=4, dev_documents=3, test_documents=2
        )
        changed = dataset.build_dataset(
            seed=72, train_documents=4, dev_documents=3, test_documents=2
        )
        self.assertEqual(first, second)
        self.assertNotEqual(
            first["metadata"]["test_split_sha256"],
            changed["metadata"]["test_split_sha256"],
        )
        signatures = [
            item["fact_signature"]
            for split in first["splits"].values()
            for item in split
        ]
        self.assertEqual(len(signatures), len(set(signatures)))

    def test_padding_is_deterministic_and_preserves_facts(self):
        corpus = dataset.build_dataset(
            train_documents=1, dev_documents=1, test_documents=1, context_tokens=512
        )
        for documents in corpus["splits"].values():
            document = documents[0]
            self.assertGreaterEqual(
                dataset.approximate_token_count(document["context"]), 512
            )
            self.assertIn(document["questions"][0]["answer"], document["context"])
            self.assertIn(document["questions"][2]["answer"], document["context"])
        repeated = dataset.pad_context("A record.", context_repeat=2)
        self.assertEqual(repeated.count("This appendix records"), 2)

    def test_training_loader_excludes_test_split(self):
        corpus = dataset.build_dataset(
            train_documents=2, dev_documents=2, test_documents=2
        )
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "dataset.json"
            path.write_text(json.dumps(corpus))
            visible = dataset.load_training_splits(path)
        self.assertEqual(set(visible), {"train", "dev"})
        self.assertEqual(len(visible["train"]), 2)
        self.assertEqual(len(visible["dev"]), 2)


if __name__ == "__main__":
    unittest.main()
