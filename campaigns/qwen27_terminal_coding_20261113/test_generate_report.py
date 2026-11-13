from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from generate_report import build, markdown


class GenerateReportTest(unittest.TestCase):
    def test_counts_only_result_rows_and_reads_terminal_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            results.mkdir()
            raw = [
                {"type": "result", "task": "humaneval", "error": None},
                {"type": "summary", "task": "humaneval", "completed": 1},
                {"type": "result", "task": "mbpp", "error": "endpoint"},
            ]
            for name in ("native-small-n100.jsonl", "mapped-generic-repair1-n100.jsonl"):
                (results / name).write_text("".join(json.dumps(row) + "\n" for row in raw))
            scores = [
                {"task": "humaneval", "score": 1.0},
                {"task": "mbpp", "score": 0.0},
            ]
            for name in ("native-small-scores.jsonl", "mapped-scores.jsonl"):
                (results / name).write_text("".join(json.dumps(row) + "\n" for row in scores))
            terminal = {
                "n_total_trials": 89,
                "stats": {
                    "n_completed_trials": 10,
                    "n_errored_trials": 1,
                    "evals": {"arm": {"metrics": [{"mean": 0.1}]}},
                },
            }
            for name in ("terminal-native-partial.json", "terminal-mapped-partial.json"):
                (results / name).write_text(json.dumps(terminal))

            data = build(root)
            native = data["arms"]["native_small"]
            self.assertEqual(native["raw"]["humaneval"]["rows"], 1)
            self.assertEqual(native["raw"]["mbpp"]["endpoint_errors"], 1)
            self.assertEqual(native["scores"]["humaneval"]["accuracy"], 1.0)
            self.assertTrue(native["terminal_bench"]["early_stopped"])
            self.assertIn("10.0%", markdown(data))


if __name__ == "__main__":
    unittest.main()
