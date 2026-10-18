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


class TestErnieRequests(unittest.TestCase):
    """1018: gen / manifest for --model ernie-21B --prefill ernie-0.3B with the canonical recipe json (pair-independent:
    the receiver changes only via the pair). Synthetic 1,380-row corpus (the real one is not local)."""

    def test_layout_and_manifest(self):
        import json
        import os
        import tempfile
        from unittest import mock

        from transformers import AutoTokenizer

        from kvt import reasoning_corpus as RC
        from kvt.registry import resolve

        spec, tok = resolve("ernie-0.3B"), None
        for cache in [*[c for c in os.environ.get("KVT_TEST_TOK_CACHES", "").split(":") if c], None]:
            try:
                tok = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision, cache_dir=cache)
                break
            except Exception:  # noqa: BLE001
                continue
        if tok is None:
            self.skipTest("ERNIE tokenizer not available (KVT_TEST_TOK_CACHES)")
        rows = [{"id": f"r{i}", "prefix": RC.HEAD + f"Context chunk {i}: the river rose.\n\nSummarize it.",
                 "prefix_tokens": 20, "thinking": i % 4 == 0} for i in range(1380)]
        rec = json.loads((Path(__file__).resolve().parents[2] / "sweeps" / "1017_receiver_sup1k.json").read_text())
        for k in ("calib_key", "run_hash"):  # the base pool's pin (kvt.domain) is a pod-side file: keys differ here
            rec.pop(k)
        from gen_policy_answers import fit_index_to_row, manifest
        from truncate_policy_store import fit_inputs

        from kvt.reason import SAMPLING_NOTHINK

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"KVT_POLICY_STORE": tmp}), \
                mock.patch.object(RC, "selfstudy_rows", lambda name, n, cap: rows[:n]):
            rc = Path(tmp) / "rc.json"
            rc.write_text(json.dumps(rec))
            fi = fit_inputs(str(rc), "ernie-0.3B", "ernie-21B", tok)
            self.assertEqual((fi["n_train"], fi["n_heldout"], fi["d"].continuation_len), (1280, 100, 1024))
            tail = tok.encode("\nAssistant: ", add_special_tokens=False)
            stop = {tok.convert_tokens_to_ids("<|end_of_sentence|>"), tok.eos_token_id}
            for i in (0, 1279, 1280, 1379):  # prompt = ERNIE head + the row's content (one piece), as the template
                r = rows[fit_index_to_row(i, 1280, 100)]
                want = tok.apply_chat_template([{"role": "user", "content": r["prefix"][len(RC.HEAD):]}],
                                               tokenize=False, add_generation_prompt=True)
                self.assertEqual(fi["prompts"][i] + tail, tok.encode(want, add_special_tokens=False))
                self.assertEqual(fi["thinking"][i], r["thinking"])
            self.assertEqual(fi["tails"], [tail] * 1380)
            self.assertEqual([r["flag"] for r in fi["reqs"]], [True, False])
            for r in fi["reqs"]:
                self.assertEqual((r["cap"], r["sampling"], r["stop_ids"]), (1024 - len(tail), SAMPLING_NOTHINK, stop))
                self.assertEqual(r["item_keys"], [str(i) for i in r["idx"]])
                self.assertTrue(r["path"].name.startswith(f"ernie-21B-c{1024 - len(tail)}-stop-n{len(r['idx'])}-"))
                # a fake store file in policy_continuations' format, then the manifest
                conts = [[5, sorted(stop)[0]] for _ in r["idx"]]
                Path(r["path"]).write_text(json.dumps({"decode": "ernie-21B", "cont_len": r["cap"], "seed": 0,
                                                       "sampling": r["sampling"], "continuations": conts,
                                                       "stop": sorted(stop)}))
            man = manifest(fi, "ernie-21B", wall_s=None, gpu="cpu", limit=None, chat_family="ernie4_5")
        self.assertEqual(man["chat_family"], "ernie4_5")
        self.assertEqual(man["sampling"], {"thinking_on": SAMPLING_NOTHINK, "thinking_off": SAMPLING_NOTHINK})
        self.assertEqual(sorted(i for f in man["store_files"] for i in f["row_ids"]), list(range(1380)))
        self.assertEqual(man["model_id"], "baidu/ERNIE-4.5-21B-A3B-PT")


if __name__ == "__main__":
    unittest.main()
