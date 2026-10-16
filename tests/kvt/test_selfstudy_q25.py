# pyright: reportMissingImports=false
"""Round-4 Qwen2.5 self-study port (kvt/generic_data.py build_selfstudy_q25*, kvt/reasoning_corpus.py registration).

CPU-only: the builders are exercised against a synthetic v1 corpus written to a temp KVT_SELFSTUDY_DIR (the real v1
jsonl is pinned by sha256 and lives on the fit hosts), with the q25-72B tokenizer faked by a counting stub where a
real tokenizer is not needed. What is proven:
  * the q25 corpus registers as format "localtext" -> policy_only False, so the stage-2 config the round-4 fits use
    (chat_layout=prompt, continuation_mode=natural, continuation_source=next, min_response 0) VALIDATES;
  * build_selfstudy_q25 preserves v1's row ids and ORDER (held-out = first 100 rows stays comparable across lines),
    forces thinking=False on every row (Qwen2.5 non-thinking port, PLAN decision 2), wraps responses as
    TAIL + text + <|im_end|> with NO think block, and caps response_tokens at Q25_CONT_CAP;
  * missing / duplicate / empty responses abort; a response sharing an eval 13-gram aborts (decontamination);
  * the prompts builder emits prefix + TAIL and aborts when the q25 token count of a prefix disagrees with the
    stored Qwen3 count (the tokenizer gate).
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

try:
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except Exception:  # pragma: no cover
    HAVE_NUMPY = False


class _Tok:
    """Whitespace token counter standing in for the q25-72B tokenizer (encode/decode round-trip on words)."""

    def encode(self, text, add_special_tokens=False):
        return text.split(" ") if text else []

    def decode(self, ids):
        return " ".join(ids)


def _v1_rows(n=10, n_families=5):
    fams = ("code", "dialogue", "web", "puzzle", "chat")
    thinking = {"code": False, "dialogue": False, "web": False, "puzzle": True, "chat": True}
    rows = []
    for i in range(n):
        fam = fams[i % n_families]
        prefix = f"<|im_start|>user\ncontext words for row {i}\n\ninstruction {i}"
        rows.append({"id": f"{fam}:unit{i}#0", "family": fam, "category": fam, "source": "test", "parts": [f"u{i}"],
                     "template": "t", "thinking": thinking[fam], "prefix": prefix, "response": "",
                     "prefix_tokens": len(prefix.split(" ")), "context_tokens": 4, "response_tokens": 0})
    return rows


class Q25PortTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        os.environ["KVT_SELFSTUDY_DIR"] = self.tmp.name
        self.addCleanup(os.environ.pop, "KVT_SELFSTUDY_DIR", None)
        self.rows = _v1_rows()
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows).encode()
        (Path(self.tmp.name) / "generic-selfstudy-v1.jsonl").write_bytes(payload)
        self.sha = hashlib.sha256(payload).hexdigest()

    def _patches(self, grams=None):
        import numpy as np

        from kvt import generic_data as gd
        from kvt import reasoning_corpus as rc

        return [
            mock.patch.dict(rc.CORPORA["generic-selfstudy"], {"rev": self.sha}),
            mock.patch("kvt.registry.load_tokenizer", lambda name: _Tok()),
            mock.patch.object(rc, "eval_gram_hashes",
                              lambda: np.asarray(grams if grams is not None else [], dtype=np.uint64)),
        ]

    def test_registered_localtext_and_stage_validates(self):
        from kvt.reasoning_corpus import CORPORA, policy_only
        from kvt.runconfig import DistillStage

        self.assertEqual(CORPORA["generic-selfstudy-q25"]["format"], "localtext")
        self.assertFalse(policy_only("reasoning:generic-selfstudy-q25"))
        stage = DistillStage(n_train=1280, n_heldout=100, context_len=12288, draw_len=0, steps=640, rank=16,
                             continuation=2048, eff_batch=8, lr=3e-4, weight_decay=0.0, warmup_frac=0.05,
                             grad_clip=1.0, init_std=0.02, eval_every=5, train_means=False, teacher_topk=None,
                             loss_kl=1.0, loss_attn_out=0.0, loss_attn_map=0.0, loss_hidden=0.0, loss_every=1,
                             max_train_docs=None, lr_schedule="constant", stopping="early_stop", es_patience=4,
                             doc_overlap="allow", data="reasoning:generic-selfstudy-q25", chat_layout="prompt",
                             continuation_mode="natural", continuation_source="next")
        self.assertEqual(stage.chat_data, "generic-selfstudy-q25")

    @unittest.skipUnless(HAVE_NUMPY, "numpy required")
    def test_prompts_builder_appends_tail_and_gates_tokens(self):
        from kvt import generic_data as gd
        from kvt.reasoning_corpus import TAIL

        with mock.patch.object(gd, "selfstudy_rows", lambda name, n, cap, _r=self.rows: _r[:n],
                               create=True):
            pass  # selfstudy_rows is imported inside the builder from reasoning_corpus; patch there instead
        patches = self._patches()
        with patches[0], patches[1]:
            with mock.patch("kvt.reasoning_corpus.selfstudy_rows", lambda name, n, cap: self.rows[: min(n, 10)]):
                # n=1380 > 10 rows would raise inside the real selfstudy_rows; the stub returns all 10
                meta = gd.build_selfstudy_q25_prompts(log=lambda *_: None)
        out = [json.loads(x) for x in gd.selfstudy_path(gd.Q25_NAME + "-prompts").read_text().splitlines()]
        self.assertEqual([r["id"] for r in out], [r["id"] for r in self.rows])
        self.assertTrue(all(r["prompt"].endswith(TAIL) for r in out))
        self.assertTrue(all("<think>" not in r["prompt"] for r in out))
        self.assertEqual(meta["cap"], gd.Q25_CONT_CAP)
        # tokenizer gate: a wrong stored count aborts
        bad = [dict(r) for r in self.rows]
        bad[0]["prefix_tokens"] += 1
        with patches[0], patches[1]:
            with mock.patch("kvt.reasoning_corpus.selfstudy_rows", lambda name, n, cap: bad[: min(n, 10)]):
                with self.assertRaisesRegex(AssertionError, "tokenizer gate"):
                    gd.build_selfstudy_q25_prompts(log=lambda *_: None)

    @unittest.skipUnless(HAVE_NUMPY, "numpy required")
    def _merge(self, responses, grams=None, **kw):
        from kvt import generic_data as gd

        rf = Path(self.tmp.name) / "resp.jsonl"
        rf.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in responses))
        patches = self._patches(grams)
        with patches[0], patches[1], patches[2]:
            with mock.patch("kvt.reasoning_corpus.selfstudy_rows", lambda name, n, cap: self.rows[: min(n, 10)]):
                return gd.build_selfstudy_q25(str(rf), log=lambda *_: None, **kw)

    @unittest.skipUnless(HAVE_NUMPY, "numpy required")
    def test_merge_preserves_order_nonthinking_and_caps(self):
        from kvt import generic_data as gd
        from kvt.reasoning_corpus import TAIL

        long_text = " ".join(f"w{i}" for i in range(3000))  # > Q25_CONT_CAP "tokens"
        responses = [{"id": r["id"], "response": f"answer for {r['id']}"} for r in self.rows]
        responses[3]["response"] = long_text
        meta = self._merge(responses)
        out = [json.loads(x) for x in gd.selfstudy_path(gd.Q25_NAME).read_text().splitlines()]
        self.assertEqual([r["id"] for r in out], [r["id"] for r in self.rows])  # v1 order kept
        self.assertTrue(all(r["thinking"] is False for r in out))  # port decision 2
        self.assertTrue(all(r["response"].startswith(TAIL) and r["response"].endswith("<|im_end|>") for r in out))
        self.assertTrue(all("<think>" not in r["response"] for r in out))
        self.assertTrue(all(r["response_tokens"] <= gd.Q25_CONT_CAP for r in out))
        self.assertEqual(meta["n"], len(self.rows))

    @unittest.skipUnless(HAVE_NUMPY, "numpy required")
    def test_merge_aborts_on_missing_duplicate_empty_or_contaminated(self):
        from kvt.reasoning_corpus import gram_hashes

        ok = [{"id": r["id"], "response": f"answer for {r['id']}"} for r in self.rows]
        with self.assertRaisesRegex(ValueError, "without a response"):
            self._merge(ok[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self._merge(ok + [ok[0]])
        empty = [dict(x) for x in ok]
        empty[2]["response"] = "   "
        with self.assertRaisesRegex(ValueError, "empty"):
            self._merge(empty)
        # contamination: make one response share a 13-gram with the "eval" set
        words = " ".join(f"evalword{i}" for i in range(13))
        dirty = [dict(x) for x in ok]
        dirty[1]["response"] = f"prefix {words} suffix"
        grams = gram_hashes(words)
        with self.assertRaisesRegex(ValueError, "13-gram"):
            self._merge(dirty, grams=grams)
        self._merge(dirty, grams=grams, allow_contaminated=True)  # explicit override works


if __name__ == "__main__":
    unittest.main()
