"""CPU-only tests for the torch-free surface of kvt (cache, tables, benchmark loading)."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kvt import cache as cache_mod  # noqa: E402
from kvt import store, tables  # noqa: E402
from kvt.benchmarks import BENCHMARKS, get_specs, list_benchmarks, load_benchmark_rows  # noqa: E402


class TestCacheKey(unittest.TestCase):
    def test_key_is_order_independent_and_versioned(self) -> None:
        a = cache_mod.make_key({"arm": "A->B", "exact_id": "x", "dtype": "bfloat16"})
        b = cache_mod.make_key({"dtype": "bfloat16", "exact_id": "x", "arm": "A->B"})
        self.assertEqual(a, b)
        c = cache_mod.make_key({"arm": "A->B", "exact_id": "y", "dtype": "bfloat16"})
        self.assertNotEqual(a, c)

    def test_result_cache_roundtrip(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            rc = cache_mod.ResultCache(path)
            key = cache_mod.make_key({"arm": "B->B", "exact_id": "z"})
            self.assertIsNone(rc.get(key))
            rc.put(key, {"arm": "B->B", "exact_id": "z"}, {"correct": True, "choice_nll": [1.0, 2.0]})
            rc.flush()
            reloaded = cache_mod.ResultCache(path)
            self.assertEqual(reloaded.get(key), {"correct": True, "choice_nll": [1.0, 2.0]})


class TestTables(unittest.TestCase):
    def test_benchmark_table(self) -> None:
        report = {
            "prefill": "0.6B", "examples": 8,
            "rows": [{"decode": "1.7B", "benchmark": "piqa", "A->A": 0.5, "A->B": 0.6,
                      "B->B": 0.7, "retention": 0.8, "n": 8}],
        }
        text = tables.render_benchmark_table(report)
        self.assertIn("A->A", text)
        self.assertIn("B->B", text)
        self.assertIn("piqa", text)

    def test_lm_table(self) -> None:
        report = {"prefill": "0.6B", "decode": "1.7B", "prompts": 4,
                  "metrics": [{"metric": "perplexity", "A->B": 17.4, "B->B": 15.2, "ci": [16.0, 19.0]}]}
        text = tables.render_lm_table(report)
        self.assertIn("perplexity", text)


class TestStorePaths(unittest.TestCase):
    def test_mapper_path(self) -> None:
        p = store.mapper_path("0.6B", "1.7B", k=4, lam=0.01, stride=4, standardize=False,
                              calib_key="abc123")
        self.assertTrue(str(p).endswith("0.6B-to-1.7B/mapper-k4-l0.01-s4-std0-abc123.safetensors"))


class TestBenchmarkLoading(unittest.TestCase):
    def test_list_and_specs(self) -> None:
        self.assertEqual(
            set(list_benchmarks()),
            {"piqa", "hellaswag", "arc_challenge", "arc_easy", "quality"},
        )
        self.assertEqual([s.name for s in get_specs(["piqa"])], ["piqa"])
        with self.assertRaises(KeyError):
            get_specs(["nope"])

    def test_piqa_rows_deterministic(self) -> None:
        rows = [
            {"goal": f"goal number {i} with enough text", "sol1": f"do {i}a",
             "sol2": f"do {i}b", "label": i % 2}
            for i in range(20)
        ]
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda *a, **k: rows  # type: ignore[attr-defined]
        sys.modules["datasets"] = fake
        try:
            first = load_benchmark_rows(BENCHMARKS["piqa"], examples=5)
            second = load_benchmark_rows(BENCHMARKS["piqa"], examples=5)
        finally:
            del sys.modules["datasets"]
        self.assertEqual(len(first), 5)
        self.assertEqual([r.exact_id for r in first], [r.exact_id for r in second])
        self.assertEqual(len(first[0].choices), 2)
        self.assertTrue(first[0].choices[0].startswith(" "))
        self.assertIn(first[0].label, (0, 1))

    def test_quality_rows_context_and_label(self) -> None:
        rows = [
            {"question": f"what happens in chapter {i}?",
             "options": [f"opt {i}a", f"opt {i}b", f"opt {i}c", f"opt {i}d"],
             "gold_label": (i % 4) + 1,  # QuALITY gold_label is 1-indexed
             "article": f"Long article number {i}. " * 50,
             "question_unique_id": f"q{i}",
             "difficult": i % 2}
            for i in range(20)
        ]
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda *a, **k: rows  # type: ignore[attr-defined]
        sys.modules["datasets"] = fake
        try:
            got = load_benchmark_rows(BENCHMARKS["quality"], examples=5)
        finally:
            del sys.modules["datasets"]
        self.assertEqual(len(got), 5)
        self.assertEqual(len(got[0].choices), 4)
        self.assertTrue(got[0].choices[0].startswith(" "))
        self.assertIn(got[0].label, (0, 1, 2, 3))
        # context/tail split: article -> context (prefill on A), question -> tail (runs on B),
        # and prompt == context + tail so native prefills the same tokens.
        self.assertIsNotNone(got[0].context)
        self.assertIsNotNone(got[0].tail)
        self.assertIn("Long article number", got[0].context)
        self.assertTrue(got[0].tail.startswith("Question:"))
        self.assertTrue(got[0].tail.rstrip().endswith("Answer:"))
        self.assertEqual(got[0].prompt, got[0].context + got[0].tail)


if __name__ == "__main__":
    unittest.main()
