"""CPU-only tests for the torch-free surface of kvt (cache, tables, benchmark loading)."""

from __future__ import annotations

import dataclasses
import json
import os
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

    def test_find_reroots_rows_from_another_machine(self) -> None:
        """Manifest rows written on another machine carry its absolute paths; find() re-roots them under
        MAPPER_ROOT (same pair dir + filename) and still verifies the sha256."""
        import tempfile
        from unittest import mock

        from kvt.artifacts import sha256_file

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(store, "MAPPER_ROOT", Path(tmp)):
            kw = dict(lam=0.01, stride=16, standardize=False, calib_key="abc123", method="heterofold")
            p = store.mapper_path("1.7B", "8B", k=0, **kw)
            p.parent.mkdir(parents=True)
            p.write_bytes(b"weights")
            store.selection_path("1.7B", "8B", **kw).write_text(json.dumps({"selected_k": 0}))
            row = dict(prefill="1.7B", decode="8B", k=0, nrmse=0.4, ridge_lambda=0.01, capture_stride=16,
                       standardize=False, calib_key="abc123", source_model_id="s", source_revision="r",
                       target_model_id="t", target_revision="r", path=f"/elsewhere/mappers/1.7B-to-8B/{p.name}",
                       sha256=sha256_file(p), digest="d", method="heterofold")
            store.manifest_path("1.7B", "8B").write_text(json.dumps([row]))
            rec = store.find("1.7B", "8B", **kw)
            self.assertIsNotNone(rec)
            self.assertEqual(rec.path, str(p))
            store.manifest_path("1.7B", "8B").write_text(json.dumps([dict(row, sha256="stale")]))
            self.assertIsNone(store.find("1.7B", "8B", **kw))


class TestBenchmarkLoading(unittest.TestCase):
    def test_findver_eval_set_and_own_docs_split(self) -> None:
        """FinDVer scores exactly the claims on filings <= MAX_CONTEXT_TOKENS; every other filing (incl. ones without
        claims) is an own-docs candidate, and none of the scored filings is."""
        import json
        import tempfile
        from unittest import mock

        from kvt import evalmatched
        from kvt.benchmarks import findver as F

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"HF_HOME": d}):
            raw = F.raw_dir()
            (raw / "data").mkdir(parents=True)
            (raw / "financial_reports").mkdir()
            for name, n in (("S-1_10-Q.json", 3), ("L-1_10-K.json", 2), ("N-1_10-K.json", 1)):
                paras = [{"id": i, "context": f"{name} paragraph {i}"} for i in range(n)]
                (raw / "financial_reports" / name).write_text(json.dumps({"context": paras}))
            claims = [{"example_id": f"ie-test-{i}", "subset": "ie", "split": "test", "statement": f"claim {i}",
                       "entailment_label": i % 2 == 0, "report": r} for i, r in
                      enumerate(["S-1_10-Q.json", "S-1_10-Q.json", "L-1_10-K.json"])]
            (raw / "data" / "test.json").write_text(json.dumps(claims))
            (raw / "data" / "testmini.json").write_text("[]")
            (raw / "COMPLETE").write_text("test")
            toks = {"S-1_10-Q.json": 100, "L-1_10-K.json": F.MAX_CONTEXT_TOKENS + 1, "N-1_10-K.json": 50}
            with mock.patch.object(F, "report_tokens", return_value=toks):
                self.assertEqual(F.eval_reports(), {"S-1_10-Q.json"})  # long filing + claim-less filing excluded
                rows = F._records()
                self.assertEqual([(r["example_id"], r["label"]) for r in rows], [("ie-test-0", 1), ("ie-test-1", 0)])
                self.assertEqual(F._context(rows[0]), "Report:\nS-1_10-Q.json paragraph 0\n\nS-1_10-Q.json "
                                                      "paragraph 1\n\nS-1_10-Q.json paragraph 2\n\n")
                test = evalmatched.eval_doc_keys("findver")
                cands = dict(evalmatched._findver_candidates())
                own = [k for k, t in cands.items() if evalmatched._norm_key(evalmatched._body(t)) not in test]
                self.assertEqual(sorted(own), ["findver-L-1_10-K", "findver-N-1_10-K"])

    def test_list_and_specs(self) -> None:
        self.assertEqual(
            set(list_benchmarks()),
            {"piqa", "hellaswag", "arc_challenge", "arc_easy", "quality", "contractnli",
             "bamboo_paperqa_16k", "bamboo_meetingqa_16k", "bamboo_paperqa_4k",
             "bamboo_meetingqa_4k", "needle_1k", "needle_2k", "needle_4k", "needle_8k", "needle_16k",
             "needle_32k", "quality_qonly", "contractnli_qonly", "bamboo_paperqa_16k_qonly", "longhealth",
             "longhealth_plain", "longhealth_rec", "findver", "findver_qonly",
             "marathon_wiki", "marathon_wiki_qonly", "evidence_inference", "evidence_inference_qonly",
             "quality_d50q10", "contractnli_d50q10", "quality_d50q10_qonly", "contractnli_d50q10_qonly",
             "longbench2_28k", "longbench2_28k_qonly", "longhealth_test", "longhealth_test_qonly",
             "logiqa2", "logiqa2_test", "logiqa2_qonly"}
            | {f"needle2{t}_{n}k" for t in "sc" for n in (1, 2, 4, 8, 16, 32)},
        )
        self.assertEqual([s.name for s in get_specs(["piqa"])], ["piqa"])
        with self.assertRaises(KeyError):
            get_specs(["nope"])

    def test_longhealth_split_and_rows(self) -> None:
        from kvt.benchmarks import longhealth as lh
        from kvt.benchmarks.spec import BENCHMARKS, load_benchmark_rows, with_letter_options

        record = "You are a medical expert.\n\nPatient: X\n\n=== Clinical Documents ===\n\nQuestion: not this one\nrecord"
        rows = []
        for q, ans in (("Which drug?", "D"), ("Which stage?", "A")):
            ctx, qt = lh.split_prompt(f"{record}\n\nQuestion: {q}")
            self.assertEqual(ctx, record + "\n\n")  # split at the LAST 'Question:' only
            rows.append({"question": "", "context_text": ctx, "question_text": qt, "patient_id": "patient_01",
                         "question_no": len(rows), "answer": ans, "uid": f"p1-q{len(rows)}",
                         **{c: f"opt {c}" for c in "ABCDE"}})
        spec = with_letter_options(BENCHMARKS["longhealth"])
        orig = spec.load_records
        try:
            object.__setattr__(spec, "load_records", lambda: rows)
            out = load_benchmark_rows(spec, examples=500)
        finally:
            object.__setattr__(spec, "load_records", orig)
        self.assertEqual(len(out), 2)
        self.assertEqual({r.context for r in out}, {record + "\n\n"})
        self.assertEqual(sorted(r.label for r in out), [0, 3])
        self.assertTrue(all(len(r.choices) == 5 for r in out))
        with self.assertRaises(ValueError):
            lh.split_prompt("no question line here")
        rec = "Header text.\n\nPatient: X\n\n  **WBC**        11.9 x10/L     4.0 - 9.0\n  -----   ------\nend"
        plain = lh.normalise_record(rec)
        import re as _re
        self.assertEqual(_re.findall(r"[A-Za-z0-9.]+", plain), _re.findall(r"[A-Za-z0-9.]+", rec))
        self.assertNotIn("  ", plain)
        self.assertNotIn("**", plain)
        head, body = lh.split_instruction(rec)
        self.assertEqual(head + body, rec)
        self.assertTrue(body.startswith("Patient:"))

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
             "article": f"Long article number {i // 4}. " * 50,
             "article_id": i // 4,  # 4 questions per article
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

    def _load(self, name: str, records: list[dict], examples: int) -> list:
        spec = dataclasses.replace(BENCHMARKS[name], load_records=lambda: records)
        return load_benchmark_rows(spec, examples=examples)

    def test_whole_document_selection_is_contiguous_and_composable(self) -> None:
        records = [
            {"premise": f"Contract {d} text. " * 30, "hypothesis": f"hyp {h} about doc {d}",
             "label": h % 3}
            for d in range(6) for h in range(17)
        ]
        small = self._load("contractnli", records, 40)
        big = self._load("contractnli", records, 80)
        # 40 questions = two whole contracts (17 + 17) + 6 of the third, contiguous by document
        contexts = [r.context for r in small]
        self.assertEqual(len(set(contexts)), 3)
        runs = [c for i, c in enumerate(contexts) if i == 0 or c != contexts[i - 1]]
        self.assertEqual(len(runs), 3)  # each document appears as one contiguous block
        self.assertEqual([contexts.count(c) for c in runs], [17, 17, 6])
        # N=80 extends N=40 (same prefix) so the eval cache composes
        self.assertEqual([r.exact_id for r in big[:40]], [r.exact_id for r in small])

    def test_letter_options_same_rows_letters_scored(self) -> None:
        from kvt.benchmarks.spec import with_letter_options

        records = [{"premise": f"Contract {d}. " * 30, "hypothesis": f"hyp {h}", "label": h % 3}
                   for d in range(3) for h in range(17)]
        text = self._load("contractnli", records, 20)
        spec = dataclasses.replace(with_letter_options(BENCHMARKS["contractnli"]),
                                   load_records=lambda: records)
        lettered = load_benchmark_rows(spec, examples=20)
        self.assertEqual(spec.name, "contractnli_abcd")
        self.assertEqual([r.exact_id for r in lettered], [r.exact_id for r in text])
        self.assertEqual([r.label for r in lettered], [r.label for r in text])
        row = lettered[0]
        self.assertEqual(row.choices, [" A", " B", " C"])
        self.assertEqual(row.context, text[0].context)  # options live in the tail -> ctx stays shared
        self.assertTrue(row.tail.endswith("\nA. No\nB. Yes\nC. Not mentioned\nAnswer:"))
        self.assertEqual(row.prompt, row.context + row.tail)

    def test_chat_options_same_rows_letters_after_assistant_header(self) -> None:
        from kvt.benchmarks.spec import CHAT_CLOSE, CHAT_OPEN, with_chat_options

        records = [{"premise": f"Contract {d}. " * 30, "hypothesis": f"hyp {h}", "label": h % 3}
                   for d in range(3) for h in range(17)]
        text = self._load("contractnli", records, 20)
        spec = dataclasses.replace(with_chat_options(BENCHMARKS["contractnli"]), load_records=lambda: records)
        chat = load_benchmark_rows(spec, examples=20)
        self.assertEqual(spec.name, "contractnli_chat")
        self.assertEqual([r.exact_id for r in chat], [r.exact_id for r in text])
        self.assertEqual([r.label for r in chat], [r.label for r in text])
        row = chat[0]
        self.assertEqual(row.choices, ["A", "B", "C"])  # option letters the reply is parsed into
        self.assertEqual(row.context, CHAT_OPEN + text[0].context)
        self.assertTrue(row.tail.endswith("\nA. No\nB. Yes\nC. Not mentioned"
                                          "\n\nAnswer with the letter of the correct option." + CHAT_CLOSE))
        self.assertTrue(row.generative and not text[0].generative)
        self.assertNotIn("\nAnswer:", row.tail)
        self.assertEqual(row.prompt, row.context + row.tail)

    def test_timing_items_are_exactly_the_scored_prompts(self) -> None:
        import importlib

        timing = importlib.import_module("kvt.timing")
        records = [{"premise": f"Contract {d}. " * 30, "hypothesis": f"hyp {h}", "label": h % 3}
                   for d in range(4) for h in range(17)]

        class Tok:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) for c in text]

            def convert_tokens_to_ids(self, t):  # pretend '\x01' is <|im_end|> (absent here)
                return 1

        for fmt in ("letters", "chat"):
            spec = dataclasses.replace(timing.scored_spec("contractnli", fmt), load_records=lambda: records)
            scored = load_benchmark_rows(spec, examples=40)
            items = timing._items(spec, Tok(), examples=40, samples=3)
            self.assertEqual(spec.name, {"letters": "contractnli_abcd", "chat": "contractnli_chat"}[fmt])
            first_per_doc = list({r.context: r for r in reversed(scored)}.values())[::-1][:3]
            for it, row in zip(items, first_per_doc):
                self.assertEqual(it["id"], row.exact_id)          # drawn from the scored rows
                self.assertEqual(it["ids"], [ord(c) for c in row.context + row.tail])
                self.assertEqual(it["ctx"], len(row.context))     # same ctx hand-off as the eval
                self.assertEqual(it["full"], len(it["ids"]) - 1)  # no end-of-turn token -> last token

    def test_parse_choice(self) -> None:
        import importlib

        parse = importlib.import_module("kvt.evaluate_benchmark").parse_choice
        cases = {
            "The correct answer is **B. Mars**": "B",
            "**C**": "C",
            "B. Because the moon orbits": "B",
            "(A) is right": "A",
            "Let me think. The planets differ, so the answer is D.": "D",
            "A bunch of things happened and nothing else.": None,   # article "A" is not an answer
            "I think it's Mars.": "B",                               # option text, unique match
        }
        for text, want in cases.items():
            self.assertEqual(parse(text, "ABCD", ["Earth", "Mars", "Venus", "Jupiter"]), want, text)
        # early stop (final=False) must not fire on a bare leading letter that may be an article
        self.assertIsNone(parse("A", "ABCD", final=False))
        self.assertEqual(parse("A.", "ABCD", final=False), "A")

    def test_contractnli_rows(self) -> None:
        records = [{"premise": "The Receiving Party shall not disclose. " * 20,
                    "hypothesis": f"hypothesis {i}", "label": i % 3} for i in range(17)]
        row = self._load("contractnli", records, 5)[0]
        self.assertEqual(row.choices, [" No", " Yes", " Not mentioned"])
        self.assertTrue(row.context.startswith("Contract:\n"))
        self.assertTrue(row.tail.startswith("Hypothesis: "))
        self.assertEqual(row.prompt, row.context + row.tail)

    def test_bamboo_parse_and_rows(self) -> None:
        from kvt.benchmarks.bamboo import parse_records

        good = ('{"question": "Q%d?", "evidence": "e", "options": ["A. one", "B. two", "C. three", '
                '"D. four"], "answer": "C", "content": "Paper body %d\\twith tab"}')
        text = "\n".join([
            good % (0, 0), good % (1, 0),
            '{"question": "bad", "options": ["A. x"], "answer": "A", "content": "c"}',   # 1 option
            '{"question": "bad", "options": ["A. a", "B. b", "C. c", "D. d"], "answer": "B,", '
            '"content": "c"}',                                                          # bad answer
            '{"question": "q", "content": "unescaped "quote" breaks json"}',            # not JSON
            '{"question": "Q2?", "options": ["A. a", "B. b", "C. c", "D. d"], "answer": "A", '
            '"content": "raw\ttab is tolerated"}',                                       # strict=False
        ])
        recs = parse_records(text)
        self.assertEqual(len(recs), 3)
        self.assertEqual(recs[0]["options"], ["one", "two", "three", "four"])
        self.assertEqual(recs[0]["label"], 2)
        rows = self._load("bamboo_paperqa_16k", recs, 500)  # capped at the 3 available
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].context.startswith("Paper:\n"))
        self.assertTrue(all(c.startswith(" ") and not c.strip().startswith(("A.", "B."))
                            for r in rows for c in r.choices))


class TestNeedleBenchmark(unittest.TestCase):
    """CPU checks of the needle-in-a-haystack builder (char-level fake tokenizer, synthetic text)."""

    class _CharTok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    def _stream(self):
        k = 0
        while True:
            yield " ".join(f"Sentence {k}.{j} talks about rivers and hills." for j in range(5))
            k += 1

    def test_rows_are_deterministic_and_well_formed(self) -> None:
        from kvt.benchmarks import needle

        lengths = (300, 600, 1200)
        rows = needle.build_rows(self._stream(), self._CharTok(), variations=4, lengths=lengths)
        again = needle.build_rows(self._stream(), self._CharTok(), variations=4, lengths=lengths)
        self.assertEqual(rows, again)
        self.assertEqual(len(rows), 4 * len(lengths))
        nouns = {}
        for r in rows:
            sentence = needle.NEEDLE.format(noun=r["noun"], digit=r["digit"])
            self.assertEqual(r["context"].count(sentence), 1)
            self.assertEqual(r["context"].count("special number"), 1)
            self.assertLessEqual(abs(r["tokens"] - r["length"]), 2)  # char tokenizer: ~exact length
            self.assertTrue(0.4 <= r["depth"] <= 0.6, r["depth"])
            self.assertIn(r["digit"], range(10))
            self.assertTrue(r["context"].endswith(needle.SEPARATOR))
            self.assertEqual(r["question"], needle.QUESTION.format(noun=r["noun"]))
            nouns.setdefault(r["variation"], set()).add((r["noun"], r["digit"]))
        self.assertTrue(all(len(v) == 1 for v in nouns.values()))  # only the length varies
        self.assertEqual(len({next(iter(v))[0] for v in nouns.values()}), 4)  # distinct nouns

    def test_registered_one_benchmark_per_length(self) -> None:
        from kvt.benchmarks import needle

        for length in needle.LENGTHS:
            spec = BENCHMARKS[f"needle_{length // 1024}k"]
            meta = {"context": "hay\n\n", "question": needle.QUESTION.format(noun="X"), "digit": 3}
            self.assertEqual(spec.build_choices(meta), [str(d) for d in range(10)])
            self.assertEqual(spec.build_tail(meta), "Question: What is the special number associated with X?\nAnswer: ")


class TestMultiGpuSharding(unittest.TestCase):
    """CPU exactness checks for `evaluate-benchmark --gpus N` (shards + cache merge)."""

    def test_shard_cache_merge_equals_single_writer(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            single = cache_mod.ResultCache(root / "single" / "piqa.json", shard="")
            main = root / "sharded" / "piqa.json"
            seed = cache_mod.ResultCache(main, shard="")  # pre-existing cached result
            seed.put("pre", {"c": 0}, {"correct": True})
            seed.flush()
            single.put("pre", {"c": 0}, {"correct": True})
            workers = [cache_mod.ResultCache(main, shard=f"run1-{i}") for i in range(3)]
            for n in range(9):
                key, comp, val = f"k{n}", {"c": n}, {"correct": n % 2 == 0}
                workers[n % 3].put(key, comp, val)
                single.put(key, comp, val)
            for w in workers:
                w.flush()
            self.assertEqual(json.loads(main.read_text()), {"pre": {"components": {"c": 0}, "value": {"correct": True}}})
            self.assertEqual(cache_mod.merge_shards("run1", root=root), 9)
            single.flush()
            self.assertEqual(json.loads(main.read_text()), json.loads((root / "single" / "piqa.json").read_text()))
            self.assertEqual(list(main.parent.glob("*.shard-*")), [])

    def test_main_flush_keeps_concurrent_writers_entries(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            a, b = cache_mod.ResultCache(path, shard=""), cache_mod.ResultCache(path, shard="")
            a.put("a", {}, 1)
            b.put("b", {}, 2)
            a.flush()
            b.flush()  # b loaded before a wrote: must not drop a's entry
            self.assertEqual(set(json.loads(path.read_text())), {"a", "b"})

    def test_shard_rows_partition_keeps_documents_whole_and_balances(self) -> None:
        from kvt.benchmarks.spec import BenchmarkRow
        from kvt.evaluate_benchmark import shard_rows

        rows = [BenchmarkRow(exact_id=f"d{d}q{q}", prompt="p", choices=[" A"], label=0,
                             context=f"doc{d}", tail="t") for d, n in enumerate([7, 1, 3, 3, 2, 5]) for q in range(n)]
        rows += [BenchmarkRow(exact_id=f"s{i}", prompt="p", choices=[" A"], label=0) for i in range(4)]
        for count in (1, 2, 3, 8):
            shards = [shard_rows(rows, i, count) for i in range(count)]
            ids = [r.exact_id for s in shards for r in s]
            self.assertEqual(sorted(ids), sorted(r.exact_id for r in rows))  # disjoint + complete
            for s in shards:  # original order kept within a shard
                self.assertEqual([r.exact_id for r in s], [r.exact_id for r in rows if r in s])
                docs = {r.context for r in s if r.context}
                for other in shards:
                    if other is not s:
                        self.assertFalse(docs & {r.context for r in other if r.context})
            self.assertEqual(shards, [shard_rows(rows, i, count) for i in range(count)])  # deterministic
        sizes = [len(shard_rows(rows, i, 3)) for i in range(3)]
        self.assertLessEqual(max(sizes) - min(sizes), 1)  # 25 questions -> 9/8/8

    def test_inline_latency_charges_shared_prefix_to_every_question(self) -> None:
        from kvt.evaluate_benchmark import _PrefixCache, _size, _timed

        calls = []

        def clock(fn):  # fake CUDA clock: each phase "takes" 10 ms per call
            calls.append(1)
            return fn(), 10.0

        prefixes = _PrefixCache(clock)
        q1: dict[str, float] = {}
        prefixes.get("doc", "A", lambda: "ctxA", q1)
        _timed(clock, q1, "tail", lambda: None)
        q2: dict[str, float] = {}
        self.assertEqual(prefixes.get("doc", "A", lambda: self.fail("prefix recomputed"), q2), "ctxA")
        _timed(clock, q2, "tail", lambda: None)
        _timed(clock, q2, "tail", lambda: None)
        self.assertEqual(q1, {"A": 10.0, "tail": 10.0})
        self.assertEqual(q2, {"A": 10.0, "tail": 20.0})  # reused prefix still charged in full
        self.assertEqual(len(calls), 4)
        prefixes.get("doc2", "A", lambda: "ctx2", None)  # new document evicts the old timings
        self.assertEqual(prefixes.ms, {"A": 10.0})
        self.assertEqual(_timed(None, {}, "x", lambda: 5), 5)  # latency off: plain call
        self.assertEqual((_size("0.6B"), _size("14B")), (0.6, 14.0))

    def test_latency_fields_stay_out_of_accuracy_table(self) -> None:
        report = {"prefill": "0.6B", "examples": 2, "rows": [{
            "decode": "1.7B", "benchmark": "q", "n": 2, "A->A": 0.5, "B->B": 1.0, "A->B(ctx)": 0.5, "A->B": 0.5,
            "latency_gpu": "H100", "A->A_ttft_ms": 1.0, "B->B_ttft_ms": 2.0, "A->B(ctx)_ttft_ms": 1.5,
            "A->B_ttft_ms": 1.6, "A->B(ctx)_speedup_vs_big": 1.33, "A->B_speedup_vs_big": 1.25}]}
        acc = tables.render_benchmark_table(report)
        self.assertNotIn("ttft", acc)
        self.assertNotIn("speedup", acc)
        lat = tables.render_inline_latency_table(report)
        self.assertIn("1.33x", lat)
        self.assertIn("A->B(ctx) ms", lat)

    def test_strip_flags(self) -> None:
        from kvt.cli import _strip_flags

        argv = ["--device", "cuda:3", "--json", "evaluate-benchmark", "--gpus=4", "--prefill", "0.6B",
                "--with-timing", "--shard", "0/2", "--decode", "1.7B"]
        flags = {"--device": True, "--gpus": True, "--shard": True, "--with-timing": False, "--json": False}
        self.assertEqual(_strip_flags(argv, flags), ["evaluate-benchmark", "--prefill", "0.6B", "--decode", "1.7B"])


if __name__ == "__main__":
    unittest.main()


class TestSharedWriteLock(unittest.TestCase):
    """Concurrent ResultCache flushes from separate processes must not lose rows when KVT_SHARED_LOCK is set."""

    def test_concurrent_flushes_keep_all_rows(self) -> None:
        import multiprocessing as mp
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bench.json")
            lock = os.path.join(d, "lock")
            ctx = mp.get_context("fork")
            procs = [ctx.Process(target=_flush_worker, args=(path, lock, w)) for w in range(4)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            import json

            rows = json.load(open(path))
            self.assertEqual(len(rows), 4 * 50)


def _flush_worker(path: str, lock: str, w: int) -> None:
    import os
    from pathlib import Path

    os.environ["KVT_SHARED_LOCK"] = lock
    from kvt.cache import ResultCache

    for i in range(50):
        c = ResultCache(Path(path))
        c.put(f"w{w}-{i}", {"w": w}, {"correct": 1})
        c.flush()


class TestCacheFlushThrottle(unittest.TestCase):
    def test_maybe_flush_throttles_and_flush_writes(self) -> None:
        import tempfile

        from kvt.cache import ResultCache

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bench.json"
            c = ResultCache(path)
            c.put("a", {"x": 1}, {"correct": 1})
            c.maybe_flush(3600)  # interval not reached -> nothing written yet
            self.assertFalse(path.exists())
            c.maybe_flush(0)
            self.assertEqual(set(json.loads(path.read_text())), {"a"})
            c.put("b", {"x": 2}, {"correct": 0})
            c.flush()  # the explicit final flush always writes
            self.assertEqual(set(json.loads(path.read_text())), {"a", "b"})


class TestPerFileLock(unittest.TestCase):
    """KVT_LOCK_PER_FILE=1: concurrent writers of the SAME file still serialise (no lost rows)."""

    def test_per_file_lock_keeps_all_rows(self) -> None:
        import multiprocessing as mp
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bench.json")
            lock = os.path.join(d, "lock")
            os.environ["KVT_LOCK_PER_FILE"] = "1"
            try:
                ctx = mp.get_context("fork")
                procs = [ctx.Process(target=_flush_worker, args=(path, lock, w)) for w in range(4)]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join()
            finally:
                os.environ.pop("KVT_LOCK_PER_FILE", None)
            self.assertEqual(len(json.load(open(path))), 4 * 50)
            self.assertTrue(any(n.startswith("lock.") for n in os.listdir(d)))  # a per-file lock was used


class TestCachedSha256(unittest.TestCase):
    def test_memo_hits_and_rehash_on_change(self) -> None:
        import os
        import tempfile
        import time
        from unittest import mock

        from kvt import artifacts

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KVT_SHA_CACHE": f"{d}/memo.json"}):
            f = Path(d) / "m.safetensors"
            f.write_bytes(b"abc")
            first = artifacts.cached_sha256(f)
            self.assertEqual(first, artifacts.sha256_file(f))
            with mock.patch.object(artifacts, "sha256_file", side_effect=AssertionError("re-hashed")):
                self.assertEqual(artifacts.cached_sha256(f), first)  # memo hit: no read
            time.sleep(0.01)
            f.write_bytes(b"abcd")  # size + mtime change -> recomputed
            self.assertEqual(artifacts.cached_sha256(f), artifacts.sha256_file(f))
            self.assertNotEqual(artifacts.cached_sha256(f), first)
