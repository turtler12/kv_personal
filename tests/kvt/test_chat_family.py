"""CPU tests of kvt/chat.py on the stage-2 / policy / QuALITY paths (1018 non-Qwen pair).

* Qwen3: every layout is the former literal, byte / id for byte / id (spec CHAT_OPEN / CHAT_CLOSE, reasoning_corpus
  HEAD / TAIL / NO_THINK, distill tails / stop ids / cw header, reasoning_corpus prompt ids of a selfstudy row,
  evaluate_benchmark chat split + hand-off index).
* ERNIE-4.5: one-user-turn chat ids == tokenizer.apply_chat_template (stage-2 prompts + tail, QuALITY chat rows),
  policy request layout (tails, cap, stop ids, sampling, streams), QuALITY ctx split (native ids == prefix ids +
  question ids; single-token letters).

Tokenizers load from the pinned revisions (kvt.registry); the ERNIE files may live in another hub cache: set
KVT_TEST_TOK_CACHES=/path/a:/path/b (e.g. /home/xqsun/hf-ernie-tok). Missing tokenizers skip their tests.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

_TOKS: dict[str, object] = {}


def _tok(name: str):
    if name not in _TOKS:
        from transformers import AutoTokenizer

        from kvt.registry import resolve

        spec = resolve(name)
        got = None
        for cache in [*[c for c in os.environ.get("KVT_TEST_TOK_CACHES", "").split(":") if c], None]:
            try:
                got = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision, cache_dir=cache)
                break
            except Exception:  # noqa: BLE001
                continue
        _TOKS[name] = got
    if _TOKS[name] is None:
        raise unittest.SkipTest(f"tokenizer {name} not available (KVT_TEST_TOK_CACHES)")
    return _TOKS[name]


def _enc(tok, text):
    return tok.encode(text, add_special_tokens=False)


def _template(tok, content):
    ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
    return list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)


CTX = ("The committee met on 3 March 2019 in Geneva. Dr. Alvarez presented the results:\n\n"
       "  - throughput rose 12% (p < 0.05);\n  - latency fell from 41 ms to 29 ms.\n\n"
       "\"We expected less,\" she said, citing Table 4.")
INSTR = "Summarize the passage in three sentences, then list two open questions it raises."


def _rows(n: int):
    """Synthetic generic-selfstudy rows (prefix = Qwen HEAD + context chunk + blank line + instruction, as
    kvt.generic_data._prompt builds them), alternating thinking flags."""
    from kvt.reasoning_corpus import HEAD

    out = []
    for i in range(n):
        prefix = HEAD + f"Row {i}. " + CTX + "\n\n" + INSTR
        out.append({"id": f"row-{i}", "prefix": prefix, "prefix_tokens": 50 + i % 7, "thinking": i % 3 == 0})
    return out


class QwenLiteralsTest(unittest.TestCase):
    def test_strings(self):
        from kvt import reason
        from kvt import reasoning_corpus as RC
        from kvt.benchmarks.spec import CHAT_CLOSE, CHAT_OPEN
        from kvt.chat import QWEN3, rewrap_qwen_prompt

        self.assertEqual((QWEN3.head, QWEN3.tail, QWEN3.no_think), (RC.HEAD, RC.TAIL, RC.NO_THINK))
        self.assertEqual((QWEN3.head, QWEN3.tail, QWEN3.no_think), (reason.HEAD, reason.TAIL, reason.NO_THINK))
        self.assertEqual(CHAT_OPEN, QWEN3.head)
        self.assertEqual(CHAT_CLOSE, QWEN3.assistant_open(False))
        self.assertEqual(QWEN3.assistant_open(True), RC.TAIL)
        p = _rows(1)[0]["prefix"]
        self.assertIs(rewrap_qwen_prompt(p, QWEN3), p)

    def test_fake_tokenizers_stay_qwen(self):
        from kvt.chat import QWEN3, for_tokenizer

        class Fake:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) for c in text]

        self.assertIs(for_tokenizer(Fake()), QWEN3)

    def test_tokenized(self):
        from kvt import reasoning_corpus as RC
        from kvt.chat import QWEN3, for_tokenizer, head_ids
        from kvt.distill import chat_stop_ids, mixed_thinking_requests
        from kvt.reason import SAMPLING, SAMPLING_NOTHINK

        tok = _tok("1.7B")
        self.assertIs(for_tokenizer(tok), QWEN3)
        old_stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"),
                    tok.eos_token_id}
        self.assertEqual(chat_stop_ids(tok), {int(i) for i in old_stop if isinstance(i, int) and i >= 0})
        self.assertEqual(head_ids(QWEN3, tok), _enc(tok, "<|im_start|>user\n"))
        prompts = [[1, 2, 3], [4, 5], [6]]
        tails, reqs = mixed_thinking_requests(tok, prompts, [True, False, True], 64)
        t_on, t_off = _enc(tok, RC.TAIL), _enc(tok, RC.TAIL + RC.NO_THINK)
        self.assertEqual(tails, [t_on, t_off, t_on])
        self.assertEqual([(r["flag"], r["idx"], r["cap"], r["sampling"], r["item_keys"]) for r in reqs],
                         [(True, [0, 2], 64 - len(t_on), SAMPLING, ["0", "2"]),
                          (False, [1], 64 - len(t_off), SAMPLING_NOTHINK, ["1"])])
        self.assertEqual(reqs[1]["prefixes"], [[4, 5] + t_off])
        # stage-2 prompts: the stored prefix encoded as it is + TAIL (the pre-kvt.chat code path)
        rows = _rows(5)
        with mock.patch.object(RC, "selfstudy_rows", lambda name, n, cap: rows[:n]):
            tr, he, tc, hc = RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=3, n_heldout=2,
                                             cont_len=1024, max_len=9216, mode="natural")
        want = [_enc(tok, r["prefix"]) + t_on for r in rows]
        self.assertEqual([*he, *tr], want)
        self.assertEqual(tc + hc, [len(t_on)] * 5)

    def test_eval_split_unchanged(self):
        from kvt.benchmarks.spec import CHAT_CLOSE, CHAT_OPEN, BenchmarkRow
        from kvt.evaluate_benchmark import _encode, _split_tokens, _user_turn_end

        tok = _tok("1.7B")
        ctx = CHAT_OPEN + "Doc text.\n\n"
        tail = "Question: why?\nA. x\nB. y\n\nAnswer with the letter of the correct option." + CHAT_CLOSE
        row = BenchmarkRow(exact_id="q", prompt=ctx + tail, choices=["A", "B"], label=0, context=ctx, tail=tail,
                           generative=True)
        c, t = _split_tokens(tok, row)
        self.assertEqual((c, t), (_enc(tok, ctx), _enc(tok, tail)))
        self.assertEqual(_user_turn_end(tok, t), t.index(tok.convert_tokens_to_ids("<|im_end|>")))
        self.assertEqual(_encode(tok, ctx + tail), _enc(tok, ctx + tail))


class ErnieTest(unittest.TestCase):
    def setUp(self):
        self.tok = _tok("ernie-0.3B")

    def test_family_and_ids(self):
        from kvt.chat import ERNIE4_5, for_tokenizer, head_ids

        tok = self.tok
        self.assertIs(for_tokenizer(tok), ERNIE4_5)
        self.assertEqual(ERNIE4_5.stop_ids(tok), {tok.convert_tokens_to_ids("<|end_of_sentence|>"), tok.eos_token_id})
        self.assertEqual(head_ids(ERNIE4_5, tok), _enc(tok, "<|begin_of_sentence|>User:"))
        for content in ("Hello", "The cat", CTX + "\n\n" + INSTR):  # the stable header opens every encoding
            ids = _enc(tok, ERNIE4_5.head + content)
            self.assertEqual(ids[:len(head_ids(ERNIE4_5, tok))], head_ids(ERNIE4_5, tok))

    def test_chat_ids_equal_template(self):
        """Step 7 of the smoke: [head + content] + [tail] (and the piecewise [head + ctx + blank line] + [question +
        tail]) == apply_chat_template for one user turn."""
        from kvt.chat import ERNIE4_5

        tok = self.tok
        for content in ("Hello", CTX + "\n\n" + INSTR, "1. a\n2. b", "Why?"):
            want = _template(tok, content)
            self.assertEqual(_enc(tok, ERNIE4_5.head + content) + _enc(tok, ERNIE4_5.tail), want)
            self.assertEqual(_enc(tok, ERNIE4_5.head + content + ERNIE4_5.assistant_open(False)), want)
        q = "What rose by 12%?"
        self.assertEqual(_enc(tok, ERNIE4_5.head + CTX + "\n\n") + _enc(tok, q + ERNIE4_5.tail),
                         _template(tok, CTX + "\n\n" + q))

    def test_stage2_prompts(self):
        from kvt import reasoning_corpus as RC
        from kvt.chat import ERNIE4_5

        tok, rows = self.tok, _rows(5)
        with mock.patch.object(RC, "selfstudy_rows", lambda name, n, cap: rows[:n]):
            tr, he, tc, hc = RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=3, n_heldout=2,
                                             cont_len=1024, max_len=9216, mode="natural")
            # a cap below the prompt lengths: rows are KEPT (reported), never dropped / truncated
            tr2, he2, _, _ = RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=3, n_heldout=2,
                                             cont_len=1024, max_len=1024 + 10, mode="natural")
        tail = _enc(tok, ERNIE4_5.tail)
        self.assertEqual(tc + hc, [len(tail)] * 5)
        for doc, r in zip([*he, *tr], rows):
            content = r["prefix"][len(RC.HEAD):]
            self.assertEqual(doc, _template(tok, content))
            self.assertFalse(any("im_" in t for t in tok.convert_ids_to_tokens(doc)))
        self.assertEqual((tr2, he2), (tr, he))
        bad = [dict(rows[0], prefix=rows[0]["prefix"] + "<|im_end|>")]
        with mock.patch.object(RC, "selfstudy_rows", lambda name, n, cap: bad), self.assertRaises(ValueError):
            RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=0, n_heldout=1, cont_len=1024,
                            max_len=9216, mode="natural")
        with self.assertRaises(NotImplementedError):  # Qwen-rendered corpora are refused for ERNIE
            RC.distill_docs("reasoning:am-qwen3", tok, n_train=1, n_heldout=1, cont_len=8, max_len=64)

    def test_policy_requests(self):
        from kvt.chat import ERNIE4_5
        from kvt.distill import chat_stop_ids, mixed_thinking_requests, policy_store_path
        from kvt.reason import SAMPLING_NOTHINK

        tok = self.tok
        prompts = [_enc(tok, ERNIE4_5.head + f"p{i}") for i in range(4)]
        tails, reqs = mixed_thinking_requests(tok, prompts, [True, False, False, True], 1024)
        tail = _enc(tok, "\nAssistant: ")
        self.assertEqual(tails, [tail] * 4)
        self.assertEqual(chat_stop_ids(tok), {tok.convert_tokens_to_ids("<|end_of_sentence|>"), tok.eos_token_id})
        self.assertEqual([(r["flag"], r["idx"], r["cap"], r["sampling"], r["item_keys"], r["stop_ids"]) for r in reqs],
                         [(True, [0, 3], 1024 - len(tail), SAMPLING_NOTHINK, ["0", "3"], chat_stop_ids(tok)),
                          (False, [1, 2], 1024 - len(tail), SAMPLING_NOTHINK, ["1", "2"], chat_stop_ids(tok))])
        for r in reqs:
            for i, p in zip(r["idx"], r["prefixes"]):
                self.assertEqual(p, _template(tok, f"p{i}"))
        r = reqs[0]
        k = dict(seed=0, sampling=r["sampling"], stop_ids=r["stop_ids"], item_keys=r["item_keys"])
        self.assertNotEqual(policy_store_path("ernie-21B", r["prefixes"], r["cap"], **k).name,
                            policy_store_path("8B", r["prefixes"], r["cap"], **k).name)
        self.assertTrue(policy_store_path("ernie-21B", r["prefixes"], r["cap"], **k).name.startswith(
            f"ernie-21B-c{1024 - len(tail)}-stop-n2-"))


class QualityErnieTest(unittest.TestCase):
    META = {"article": CTX + " " + "More text. " * 40, "question": "What rose by 12%?",
            "options": ["throughput", "latency", "the p-value", "Table 4"], "gold_label": 1}

    def _row(self, fmt: str):
        from kvt.benchmarks import BENCHMARKS
        from kvt.benchmarks.spec import build_row, with_chat_options, with_letter_options

        base = BENCHMARKS["quality_d50q10"]
        spec = with_letter_options(base) if fmt == "letters" else with_chat_options(base)
        return build_row(spec, self.META, "q1")

    def test_letters_ctx_split(self):
        from kvt.evaluate_benchmark import _split_tokens, _user_turn_end

        tok = _tok("ernie-0.3B")
        row = self._row("letters")
        self.assertNotIn("<|", row.prompt)  # letters: no chat markup at all (BENCHMARKS.md)
        ctx, tail = _split_tokens(tok, row)
        self.assertEqual((ctx, tail), (_enc(tok, row.context), _enc(tok, row.tail)))
        self.assertIsNone(_user_turn_end(tok, tail))  # full split: A extends with tail[:-1] as for Qwen
        letters = [_enc(tok, c) for c in row.choices]
        self.assertTrue(all(len(x) == 1 for x in letters))  # " A" -> one "▁A" token: option_mass is defined
        for c, x in zip(row.choices, letters):  # the letter token is the one the full text would end with
            self.assertEqual(_enc(tok, row.tail + c)[-1], x[0])
            self.assertEqual(_enc(tok, row.tail + c)[:-1], tail)

    def test_chat_ctx_split(self):
        from kvt.chat import ERNIE4_5
        from kvt.evaluate_benchmark import _encode, _split_tokens, _user_turn_end

        tok = _tok("ernie-0.3B")
        row = self._row("chat")
        ctx, tail = _split_tokens(tok, row)
        from kvt.benchmarks.spec import CHAT_CLOSE, CHAT_OPEN

        content = row.context[len(CHAT_OPEN):] + row.tail[: -len(CHAT_CLOSE)]
        self.assertEqual(ctx + tail, _template(tok, content))  # native ids == prefix ids + question ids
        self.assertEqual(ctx, _enc(tok, ERNIE4_5.head + row.context[len(CHAT_OPEN):]))
        cut = _user_turn_end(tok, tail)
        self.assertEqual(tail[cut:], _enc(tok, "\nAssistant: "))
        self.assertEqual(_encode(tok, row.prompt), ctx + tail)  # non-split prompts: the same ids


if __name__ == "__main__":
    unittest.main()
