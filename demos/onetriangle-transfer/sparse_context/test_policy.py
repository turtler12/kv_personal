from __future__ import annotations

import unittest
from pathlib import Path
import sys

TRANSFER_ROOT = Path(__file__).resolve().parents[1]
if str(TRANSFER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRANSFER_ROOT))

from sparse_context.policy import (  # noqa: E402
    BLOCK_SIZE,
    MAX_SELECTED_TOKENS,
    parse_request,
    selected_budget,
)
from sparse_context.benchmark_http import _correctness, _mode_order  # noqa: E402


class PolicyTests(unittest.TestCase):
    def test_unlabeled_benchmark_case_is_not_marked_correct(self):
        self.assertIsNone(_correctness(None, "anything"))
        self.assertTrue(_correctness("needle", "The Needle is here"))

    def test_measured_first_arm_is_balanced_across_six_cases(self):
        first_arms = [
            _mode_order(case_index, repetition)[0]
            for case_index in range(6)
            for repetition in (1, 2, 3)
        ]
        self.assertEqual(first_arms.count("native"), 9)
        self.assertEqual(first_arms.count("optimized"), 9)

    def test_budget_is_block_aligned_and_uses_single_document_fraction(self):
        self.assertEqual(selected_budget(10_000, None), 2496)
        self.assertEqual(selected_budget(10_000, "Single-Document QA"), 3904)
        self.assertEqual(selected_budget(200_000, None), MAX_SELECTED_TOKENS)
        self.assertEqual(selected_budget(10_000, None) % BLOCK_SIZE, 0)

    def test_request_rejects_multiple_messages(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            parse_request(
                {
                    "context": "doc",
                    "messages": [
                        {"role": "user", "content": "a"},
                        {"role": "user", "content": "b"},
                    ],
                }
            )

    def test_choices_require_explicit_category_and_exact_labels(self):
        with self.assertRaisesRegex(ValueError, "explicit category"):
            parse_request(
                {
                    "context": "doc",
                    "messages": [{"role": "user", "content": "q"}],
                    "choices": {label: label for label in "ABCD"},
                }
            )
        parsed = parse_request(
            {
                "context": "doc",
                "messages": [{"role": "user", "content": "q"}],
                "category": "Single-Document QA",
                "choices": {label: label for label in "ABCD"},
            }
        )
        self.assertEqual(set(parsed.choices or {}), set("ABCD"))

    def test_free_text_cannot_enable_source_logit_fusion(self):
        with self.assertRaisesRegex(ValueError, "fixed"):
            parse_request(
                {
                    "context": "doc",
                    "messages": [{"role": "user", "content": "q"}],
                    "source_logit_weight": 0.4,
                }
            )


if __name__ == "__main__":
    unittest.main()
