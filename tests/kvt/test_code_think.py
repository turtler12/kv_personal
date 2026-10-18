"""1017 reasoning-ON code benches ``deveval_think`` / ``bcb_think`` (kvt/reason_benches.py): identical items to the
thinking-off ``deveval`` / ``bcb``, prompts identical modulo the empty think block, post-think extraction in the
scorers (fenced code after </think>; no </think> -> no prediction), off benches unchanged, analyzers read them.

    research/kv-transfer/.venv/bin/python -m unittest tests.kvt.test_code_think -v
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from kvt import gen_bcb as B  # noqa: E402
from kvt import gen_deveval as G  # noqa: E402
from kvt import reason as R  # noqa: E402
from kvt import reason_benches as RB  # noqa: E402

PAIRS = (("deveval", "deveval_think", G), ("bcb", "bcb_think", B))


class _Tok:  # character-level stand-in tokenizer
    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in s]


def _items(bench: str) -> list[R.ReasonItem]:
    meta = (lambda i: {"document": f"repo{i % 2}", "group": f"repo{i % 2}", "doc_id": f"d{i}"}) if bench == "deveval" \
        else (lambda i: {"document": f"lib{i % 2}", "group": f"lib{i % 2}", "libs": ["os"]})
    return [{"id": f"{bench}.f{i}", "context": f"```python\ndef f{i}(x):\n    '''doc {i}'''\n```",
             "question": "Please complete the function." if bench == "deveval" else B.QUESTION, "meta": meta(i)}
            for i in range(3)]


@contextlib.contextmanager
def fake_eval_files():
    """Both eval files replaced by small frozen fakes (the real ones live on the pod)."""
    with tempfile.TemporaryDirectory() as d:
        paths = {}
        for bench in ("deveval", "bcb"):
            paths[bench] = Path(d) / f"{bench}-eval.json"
            paths[bench].write_text(json.dumps({"items": _items(bench)}))
        with mock.patch.object(G, "eval_path", lambda: paths["deveval"]), \
                mock.patch.object(B, "eval_path", lambda: paths["bcb"]):
            G.eval_items.cache_clear()
            B._eval_items.cache_clear()
            try:
                yield
            finally:
                G.eval_items.cache_clear()
                B._eval_items.cache_clear()


def _write(path: Path, settings: dict, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"arm": "A", "pred": None, "correct": False, "looped": False, **r} for r in rows]
    path.write_text("\n".join(json.dumps(x) for x in [{"settings": settings}] + rows) + "\n")
    return path


THINK_BLOCK = "```python\ndef f0(x):\n    a = 1\n    b = 2\n    c = a + b\n    return c\n```"  # the LONGER block
CLOSED = f"<think>\nLet me draft it:\n{THINK_BLOCK}\nshorter is better.\n</think>\n\n```python\ndef f0(x):\n" \
         f"    return 2\n```<|im_end|>"
UNCLOSED = f"<think>\nLet me draft it:\n{THINK_BLOCK}\nand I ran out of ideas<|im_end|>"
OFF_TEXT = "```python\ndef f0(x):\n    return 7\n```<|im_end|>"


class Registration(unittest.TestCase):
    def test_think_benches_registered_off_unchanged(self):
        for off, think, mod in PAIRS:
            bo, bt = R.REASON_BENCHES[off], R.REASON_BENCHES[think]
            self.assertTrue(bt.thinking)
            self.assertEqual(bt.max_new, 4096)
            self.assertIs(bt.load, bo.load)  # the very same item loader
            self.assertFalse(bo.thinking)
            self.assertEqual(bo.extract("  x \n"), "x")  # off: the whole reply, as before
            self.assertIsNone(bo.extract("  "))
        self.assertEqual(R.REASON_BENCHES["deveval"].max_new, 1024)
        self.assertEqual(R.REASON_BENCHES["bcb"].max_new, B.MAX_NEW)

    def test_in_run_pred_needs_closed_thinking(self):
        ex = R.REASON_BENCHES["deveval_think"].extract
        self.assertEqual(ex(R.final_part(CLOSED)), "```python\ndef f0(x):\n    return 2\n```")
        self.assertIsNone(ex(R.final_part(UNCLOSED)))  # final_part = whole text (still holds <think>)
        self.assertIsNone(ex(R.final_part("<think>\nhm\n</think>\n\n<|im_end|>")))  # closed, empty reply
        row = {"finished": True, "looped": False, "pred": ex(R.final_part(UNCLOSED)), "correct": False}
        self.assertEqual(R.outcome(row), "unparseable")

    def test_think_answer(self):
        self.assertEqual(R.think_answer(CLOSED), "\n\n```python\ndef f0(x):\n    return 2\n```")
        self.assertIsNone(R.think_answer(UNCLOSED))
        self.assertEqual(R.think_answer("<think>a</think>b</think>c<|endoftext|>"), "c")  # the LAST </think>


class SameItems(unittest.TestCase):
    def _check(self):
        import reason_ci as RC

        for off, think, _mod in PAIRS:
            io, it = R.REASON_BENCHES[off].load(), R.REASON_BENCHES[think].load()
            self.assertEqual([x.id for x in io], [x.id for x in it])
            self.assertEqual([(x.context, x.question, x.meta, x.answer) for x in io],
                             [(x.context, x.question, x.meta, x.answer) for x in it])
            self.assertEqual([RC.item_cluster(off, x) for x in io], [RC.item_cluster(think, x) for x in it])
            self.assertEqual(RC.cluster_noun(off), RC.cluster_noun(think))
            tok = _Tok()
            for a, b in zip(io, it):
                ids_off, split_off = R.build_ids(tok, a, thinking=False)
                ids_on, split_on = R.build_ids(tok, b, thinking=True)
                self.assertEqual(split_on, split_off)  # the prefilled context span is identical
                self.assertEqual(ids_on + tok.encode(R.NO_THINK), ids_off)  # only the empty think block differs
        return len(io)

    def test_same_items_fake_eval_files(self):
        with fake_eval_files():
            self.assertEqual(self._check(), 3)

    @unittest.skipUnless(G.eval_path().exists() and B.eval_path().exists(), "frozen eval files only on the pod")
    def test_same_items_real_eval_files(self):
        G.eval_items.cache_clear()
        B._eval_items.cache_clear()
        self._check()
        self.assertEqual(len(R.REASON_BENCHES["deveval_think"].load()), 500)
        self.assertEqual(len(R.REASON_BENCHES["bcb_think"].load()), len(R.REASON_BENCHES["bcb"].load()))


class _Lock:
    def __init__(self, h):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DevEvalScoring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.comps: list[dict] = []

        def run_repos(h, venv, work, jobs, workers, label):
            out = {}
            for _repo, js in jobs.items():
                for tag, comps in js:
                    self.comps += comps
                    out[tag] = {c["namespace"]: ("Pass" if "return 2" in c["completion"] or "return 7" in
                                                 c["completion"] else "Error") for c in comps}
            return out

        meta = [{"namespace": f"m.f{i}", "project_path": "T/r"} for i in range(3)]
        for name, val in (("_data_rows", lambda: meta), ("_check_harness", lambda h, v: None),
                          ("HarnessLock", _Lock), ("restore_source", lambda h, v: 0), ("run_repos", run_repos),
                          ("_copy_logs", lambda *a: None), ("harness_dir", lambda: self.d / "h"),
                          ("harness_venv", lambda: self.d / "v")):
            p = mock.patch.object(G, name, val)
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_post_think_extraction_and_off_unchanged(self):
        st = {"native": "full", "model": "8B", "max_new": 4096, "seed": 0}
        think = _write(self.d / "deveval_think" / "native" / "8B" / "full-t.jsonl", {**st, "bench": "deveval_think"}, [
            {"id": "m.f0", "text": CLOSED.replace("f0", "f0"), "finished": True},
            {"id": "m.f1", "text": UNCLOSED.replace("f0", "f1"), "finished": True},
            {"id": "m.f2", "text": "<think>\n" + "x" * 50, "finished": False}])
        # the off bench: the same texts are scored as before (whole reply; no think detection)
        off = _write(self.d / "deveval" / "native" / "8B" / "full-o.jsonl",
                     {**st, "max_new": 1024, "bench": "deveval", "thinking": False}, [
                         {"id": "m.f0", "text": OFF_TEXT, "finished": True},
                         {"id": "m.f1", "text": UNCLOSED.replace("f0", "f1"), "finished": True}])
        self.assertTrue(G.is_think(think))
        self.assertFalse(G.is_think(off))
        G.score_files([think, off], workers=1, retry_workers=1)
        bodies = {c["namespace"]: c["completion"] for c in self.comps}
        self.assertEqual(len(self.comps), 3)  # think f0 + off f0 + off f1 (think f1 / f2 never reach the harness)
        self.assertIn("    return 7\n", bodies.values())
        st_t = G.arm_scores(think)
        self.assertEqual(st_t["m.f0"]["kind"], "ok")
        self.assertTrue(st_t["m.f0"]["pass"])  # the post-think block (return 2), not the longer thinking block
        self.assertEqual((st_t["m.f1"]["kind"], st_t["m.f1"]["pass"], st_t["m.f1"]["result"]),
                         ("unparseable", False, None))
        self.assertEqual(st_t["m.f2"]["kind"], "out_of_budget")
        rows = [json.loads(x) for x in G.scores_path(think).read_text().splitlines()]
        self.assertEqual([r.get("think_closed") for r in rows if r["id"] == "m.f1"], [False])
        self.assertTrue(all(r["scorer"] == G.SCORER_VERSION for r in rows))
        # off: the unclosed text's longest block is extracted from the WHOLE reply, as before (4-statement body)
        st_o = G.arm_scores(off)
        self.assertEqual(st_o["m.f1"]["kind"], "ok")
        off_f1 = [c["completion"] for c in self.comps if c["completion"].startswith("    a = 1")]
        self.assertEqual(len(off_f1), 1)
        # score files are per result file: think and off rows of the same item never share a file
        self.assertNotEqual(G.scores_path(think), G.scores_path(off))
        G.score_files([think, off], workers=1, retry_workers=1)  # idempotent
        self.assertEqual(len(self.comps), 3)

    def test_think_closed_body_is_post_think(self):
        think = _write(self.d / "deveval_think" / "A-to-B" / "x.jsonl", {"bench": "deveval_think", "arm": "B"},
                       [{"id": "m.f0", "text": CLOSED, "finished": True}])
        G.score_files([think], workers=1, retry_workers=1)
        self.assertEqual([c["completion"] for c in self.comps], ["    return 2\n"])

    def test_analyzers_read_think_bench(self):
        import gen_analyze as GA
        import plot_1013_p1 as P
        import receiver_sweep_table as RST

        self.assertIs(GA.scorer("deveval_think"), G.arm_scores)
        self.assertIs(GA.scorer("bcb_think"), B.arm_scores)
        self.assertEqual(GA.first_max_new("deveval_think"), 4096)
        self.assertEqual(GA.first_max_new("bcb_think"), 4096)
        self.assertEqual(GA.UNUSABLE["deveval_think"], GA.UNUSABLE["deveval"])
        with fake_eval_files():
            ids = [x.id for x in R.REASON_BENCHES["deveval_think"].load()]
            self.comps.clear()
            meta = [{"namespace": i, "project_path": "T/r"} for i in ids]
            with mock.patch.object(G, "_data_rows", lambda: meta), \
                    mock.patch.dict(os.environ, {"KVT_REASON_ROOT": str(self.d / "reason")}):
                for model, txt in (("1.7B", UNCLOSED), ("8B", CLOSED)):
                    st = {"bench": "deveval_think", "version": R.REASON_VERSION, "sampling": R.SAMPLING, "seed": 0,
                          "max_new": 4096, "native": "full", "model": model, "batch": 2}
                    p = R.native_results_path("deveval_think", model, st)
                    _write(p, st, [{"id": i, "text": txt.replace("f0", i.split(".")[-1]), "finished": True}
                                   for i in ids])
                    G.score_files([p], workers=1, retry_workers=1)
                r = P.arm_items("deveval_think", "gen", "8B-none", "A")
                self.assertEqual(r["vals"], {i: 1.0 for i in ids})
                res = RST.analyze("gen", "deveval_think", ["1.7B", "8B"], {})
                self.assertEqual(res["n"], 3)
                self.assertEqual(res["acc"]["8B"]["est"], 1.0)
                self.assertEqual(res["acc"]["1.7B"]["est"], 0.0)
                self.assertEqual(res["clusters"], 2)  # repositories


class BCBScoring(unittest.TestCase):
    def test_post_think_text_to_worker_and_off_unchanged(self):
        jobs_seen: list[dict] = []

        def run_worker(jobs, workers=48):
            jobs_seen.extend(jobs)
            return [{"status": "pass" if "return 2" in j["text"] or "return 7" in j["text"] else "fail"}
                    for j in jobs]

        with tempfile.TemporaryDirectory() as d, mock.patch.object(B, "run_worker", run_worker), \
                mock.patch.object(B, "scorer_key", lambda: "bcb-score-v1+env-test"):
            d = Path(d)
            think = _write(d / "bcb_think" / "native" / "8B" / "full-t.jsonl", {"bench": "bcb_think", "native": "full"},
                           [{"id": "B/0", "text": CLOSED, "finished": True},
                            {"id": "B/1", "text": UNCLOSED, "finished": True},
                            {"id": "B/2", "text": "<think>\n" + "x" * 30, "finished": False}])
            off = _write(d / "bcb" / "native" / "8B" / "full-o.jsonl", {"bench": "bcb", "native": "full",
                                                                        "thinking": False},
                         [{"id": "B/0", "text": OFF_TEXT, "finished": True},
                          {"id": "B/1", "text": UNCLOSED, "finished": True}])
            summ = B.score_files([think, off], workers=1)
            texts = [j["text"] for j in jobs_seen]
            self.assertEqual(texts, ["\n\n```python\ndef f0(x):\n    return 2\n```",  # think: after </think> only
                                     "```python\ndef f0(x):\n    return 7\n```",       # off: final_part, as before
                                     R.final_part(UNCLOSED)])                          # off: whole reply, as before
            s = B.arm_scores(think)
            self.assertTrue(s["B/0"]["pass"])
            self.assertEqual((s["B/1"]["kind"], s["B/1"]["status"], s["B/1"]["pass"]), ("no_code", "no_code", False))
            self.assertEqual(s["B/2"]["kind"], "out_of_budget")
            self.assertEqual(summ[str(think)]["pass"], 1)
            rows = [json.loads(x) for x in B.scores_path(think).read_text().splitlines()]
            self.assertEqual([r.get("think_closed") for r in rows if r["id"] == "B/1"], [False])
            self.assertNotEqual(B.scores_path(think), B.scores_path(off))
            B.score_files([think, off], workers=1)  # idempotent
            self.assertEqual(len(jobs_seen), 3)


class Plugins(unittest.TestCase):
    def test_alias_modules(self):
        self.assertIs(importlib.import_module("kvt.gen_deveval_think").arm_scores, G.arm_scores)
        self.assertIs(importlib.import_module("kvt.gen_bcb_think").arm_scores, B.arm_scores)
        self.assertIs(importlib.import_module("kvt.gen_deveval_think").main, G.main)
        self.assertIs(importlib.import_module("kvt.gen_bcb_think").main, B.main)


if __name__ == "__main__":
    unittest.main()
