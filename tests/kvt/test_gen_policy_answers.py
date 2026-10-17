"""CPU test of tools/gen_policy_answers.py's fit-index -> corpus-row map (= kvt.reasoning_corpus.distill_docs order:
[*train = rows[n_heldout:], *held-out = rows[:n_heldout]]) and of row_thinking's flags under that map."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))


class TestRowIds(unittest.TestCase):
    def test_map(self):
        from gen_policy_answers import fit_index_to_row

        ids = [fit_index_to_row(i, 1280, 100) for i in range(1380)]
        self.assertEqual(ids[:3], [100, 101, 102])
        self.assertEqual(ids[1279], 1379)
        self.assertEqual(ids[1280:], list(range(100)))
        self.assertEqual(sorted(ids), list(range(1380)))
        with self.assertRaises(IndexError):
            fit_index_to_row(1380, 1280, 100)

    def test_flags_follow_map(self):
        from kvt.generic_data import selfstudy_path

        if not selfstudy_path().exists():
            self.skipTest("generic-selfstudy corpus not present")
        from gen_policy_answers import fit_index_to_row
        from kvt.reasoning_corpus import row_thinking, selfstudy_rows

        tr, he = row_thinking("reasoning:generic-selfstudy", n_train=1280, n_heldout=100)
        rows = selfstudy_rows("generic-selfstudy", 1380, None)
        flags = [*tr, *he]
        self.assertEqual(flags, [bool(rows[fit_index_to_row(i, 1280, 100)]["thinking"]) for i in range(1380)])


if __name__ == "__main__":
    unittest.main()
