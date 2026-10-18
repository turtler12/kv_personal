"""CPU tests of the Mistral-3 BOS protocol (1018 ministral-3B -> mistral-128B).

* ``evaluate-benchmark --bos`` (kvt.benchmarks.spec.with_bos): the raw-text thinking-off rows (long QA letters, short QA
  option text) with ONLY the tokenizer's BOS prepended -- unsplit: [BOS] + the old prompt ids; split: [BOS] + the old
  context ids, tail unchanged, so native ctx + tail == the full prompt ids; every arm (natives via _native_result, the
  bridged A->B ids via _encode) tokenises through the same helpers. Names: <bench>_abcd_bos / <bench>_bos.
* The mistral3 guard (kvt.chat.ChatFormat.requires_bos / check_bos): every encoded prompt of the family starts with BOS
  exactly once -- raw letters / text rows WITHOUT --bos are refused; chat-format rows and kvt.reason prompts (think +
  generation benches) pass because the family head opens with ``<s>`` (encoded as the special BOS id with
  add_special_tokens=False, not doubled).
* Qwen3: ids unchanged (no BOS token; --bos refused).

Tokenizers: a tiny WordLevel tokenizer with Mistral-3 special tokens (always runs) and, when present locally, the real
Mistral-3 tokenizer (``<cache>/models--mistralai--Mistral-Medium-3.5-128B/snapshots/<rev>/tokenizer.json``) and the
Qwen3-1.7B tokenizer (pinned snapshot), from KVT_TEST_TOK_CACHES (":"-separated), /home/xqsun/hf-mistral-cfg, HF_HUB_CACHE
or ~/.cache/huggingface/hub.
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock


def _caches() -> list[Path]:
    out = [Path(c) for c in os.environ.get("KVT_TEST_TOK_CACHES", "").split(":") if c]
    out += [Path("/home/xqsun/hf-mistral-cfg")]
    if os.environ.get("HF_HUB_CACHE"):
        out.append(Path(os.environ["HF_HUB_CACHE"]))
    out.append(Path.home() / ".cache" / "huggingface" / "hub")
    return out


def _snapshot(model_id: str, revision: str, filename: str) -> Path | None:
    for cache in _caches():
        p = cache / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision / filename
        if p.exists():
            return p
    return None


_TOKS: dict[str, object] = {}


def _mistral_tok():
    if "mistral" not in _TOKS:
        from kvt.mistral3 import TOKENIZER_REPO, load_tokenizer

        p = _snapshot(*TOKENIZER_REPO, "tokenizer.json")
        _TOKS["mistral"] = load_tokenizer(tokenizer_file=p) if p else None
    if _TOKS["mistral"] is None:
        raise unittest.SkipTest("Mistral-3 tokenizer not available locally")
    return _TOKS["mistral"]


def _qwen_tok():
    if "qwen" not in _TOKS:
        from transformers import AutoTokenizer

        from kvt.registry import resolve

        spec = resolve("1.7B")
        p = _snapshot(spec.model_id, spec.revision, "tokenizer.json")
        _TOKS["qwen"] = AutoTokenizer.from_pretrained(str(p.parent)) if p else None
    if _TOKS["qwen"] is None:
        raise unittest.SkipTest("Qwen3-1.7B tokenizer not available locally")
    return _TOKS["qwen"]


def _tiny_mistral_tok():
    """WordLevel tokenizer whose specials make kvt.chat.for_tokenizer pick mistral3; <s> = 1 (Mistral's ids)."""
    if "tiny" not in _TOKS:
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        words = ("The cat sat on a mat . Question : What did it do ? Answer A B C D sat_down ran Think then answer "
                 "with letter fix the bug def f ( x ) return Summarize meeting Hello world").split()
        specials = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                    "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
        vocab = {t: i for i, t in enumerate(specials + sorted(set(words)))}
        core = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        core.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
        tok = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
        tok.add_special_tokens({"additional_special_tokens": specials[3:]})
        assert tok.bos_token_id == 1
        _TOKS["tiny"] = tok
    return _TOKS["tiny"]


def _spec(split: bool):
    from kvt.benchmarks.spec import mc_benchmark

    kw = dict(question_key="q", choices=lambda m: [" sat", " ran"], label="label", metadata_keys=("q", "label"))
    if split:
        kw.update(context=lambda m: "The cat sat on a mat .\n\n", tail=lambda m: "Question : What did it do ?\nAnswer:")
    else:
        kw.update(prompt_template="Question : {text}\nAnswer:")
    return mc_benchmark("tinyqa" if split else "tinyshort", "none/none", "0", **kw)


_META = {"q": "What did it do ?", "label": 0}


def _row(split: bool, *, letters: bool, bos: bool = False, chat: bool = False):
    from kvt.benchmarks.spec import build_row, with_bos, with_chat_options, with_letter_options

    spec = _spec(split)
    if chat:
        spec = with_chat_options(spec)
    elif letters:
        spec = with_letter_options(spec)
    if bos:
        spec = with_bos(spec)
    return spec, build_row(spec, _META, f"{spec.name}-0", _META["q"])


class SpecNamesTest(unittest.TestCase):
    def test_names_and_rows(self) -> None:
        from kvt.benchmarks.spec import with_bos

        spec, row = _row(True, letters=True, bos=True)
        self.assertEqual(spec.name, "tinyqa_abcd_bos")
        self.assertTrue(row.bos and spec.bos)
        _plain_spec, plain = _row(True, letters=True)
        self.assertEqual((row.prompt, row.context, row.tail, row.choices), (plain.prompt, plain.context, plain.tail,
                                                                            plain.choices))
        self.assertFalse(plain.bos)
        spec_s, _ = _row(False, letters=False, bos=True)
        self.assertEqual(spec_s.name, "tinyshort_bos")
        chat_spec, _ = _row(True, letters=True, chat=True)
        with self.assertRaises(ValueError):
            with_bos(chat_spec)
        with self.assertRaises(ValueError):
            with_bos(spec)  # already a BOS variant

    def test_scored_spec_and_cache_key(self) -> None:
        """timing.scored_spec applies the variant after letters; the bench name is in the result cache key."""
        from kvt import cache as cache_mod
        from kvt.benchmarks import spec as S
        from kvt.timing import scored_spec

        with mock.patch.dict(S.BENCHMARKS, {"tinyqa": _spec(True)}), \
                mock.patch("kvt.timing.get_specs", lambda names: [S.BENCHMARKS[n] for n in names]):
            self.assertEqual(scored_spec("tinyqa", "letters", True).name, "tinyqa_abcd_bos")
            self.assertEqual(scored_spec("tinyqa", "letters").name, "tinyqa_abcd")
            self.assertEqual(scored_spec("tinyqa", "text", True).name, "tinyqa_bos")
        comp = {"benchmark": "tinyqa_abcd", "exact_id": "x", "dtype": "bfloat16", "arm": "native"}
        self.assertNotEqual(cache_mod.make_key(comp), cache_mod.make_key({**comp, "benchmark": "tinyqa_abcd_bos"}))


class _BosIds:
    """Shared checks, run per tokenizer (self.tok)."""

    tok = None

    def _enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def test_unsplit_bos(self) -> None:
        from kvt.evaluate_benchmark import _encode

        for letters in (False, True):
            _, row = _row(False, letters=letters, bos=True)
            ids = _encode(self.tok, row.prompt, bos=row.bos)
            self.assertEqual(ids, [self.tok.bos_token_id] + self._enc(row.prompt))
            self.assertNotEqual(ids[1], self.tok.bos_token_id)

    def test_split_bos(self) -> None:
        from kvt.evaluate_benchmark import _split_tokens

        _, row = _row(True, letters=True, bos=True)
        ctx, tail = _split_tokens(self.tok, row)
        self.assertEqual(ctx, [self.tok.bos_token_id] + self._enc(row.context))
        self.assertEqual(tail, self._enc(row.tail))
        self.assertEqual(ctx + tail, [self.tok.bos_token_id] + self._enc(row.context) + self._enc(row.tail))

    def test_native_paths_score_the_same_ids(self) -> None:
        """_native_result (natives, tools/native_eval.py) prefills exactly [BOS] + ids (unsplit) / ctx then tail."""
        import importlib

        E = importlib.import_module("kvt.evaluate_benchmark")  # (kvt.evaluate_benchmark the attribute is the function)

        seen: list[list[int]] = []

        def run_native(_model, prompt):
            seen.append(prompt[0].tolist())
            return mock.Mock(logits=None, cache=None)

        with mock.patch.object(E.arm_mod, "run_native", run_native), \
                mock.patch.object(E, "_score", lambda *a, **k: {"correct": True}), \
                mock.patch.object(E, "_decode_tail", lambda m, ids, c: (seen.append(list(ids)), (None, None))[1]):
            _, row = _row(False, letters=False, bos=True)
            E._native_result(None, self.tok, row, E._PrefixCache(None), "A")
            self.assertEqual(seen[-1], E._encode(self.tok, row.prompt, bos=True))
            _, row = _row(True, letters=True, bos=True)
            seen.clear()
            E._native_result(None, self.tok, row, E._PrefixCache(None), "A")
            ctx, tail = E._split_tokens(self.tok, row)
            self.assertEqual(seen, [ctx, tail])


class TinyMistralTest(_BosIds, unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _tiny_mistral_tok()

    def test_family(self) -> None:
        from kvt.chat import MISTRAL3, for_tokenizer

        self.assertIs(for_tokenizer(self.tok), MISTRAL3)
        self.assertTrue(MISTRAL3.requires_bos)

    def test_raw_rows_refused_without_bos(self) -> None:
        from kvt.evaluate_benchmark import _encode, _split_tokens

        _, row = _row(False, letters=False)
        with self.assertRaisesRegex(ValueError, "must start with BOS"):
            _encode(self.tok, row.prompt)
        _, row = _row(True, letters=True)
        with self.assertRaisesRegex(ValueError, "must start with BOS"):
            _split_tokens(self.tok, row)

    def test_doubled_bos_refused(self) -> None:
        from kvt.chat import MISTRAL3, check_bos

        with self.assertRaisesRegex(ValueError, "doubled"):
            check_bos(MISTRAL3, self.tok, [1, 1, 20])
        with self.assertRaisesRegex(ValueError, "already start"):
            from kvt.evaluate_benchmark import _prepend_bos

            _prepend_bos(self.tok, [1, 20])


class RealMistralTest(_BosIds, unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _mistral_tok()

    def test_head_bos_is_special_and_single(self) -> None:
        from kvt.chat import MISTRAL3

        ids = self._enc(MISTRAL3.head + "Hello world")
        self.assertEqual(ids[0], 1)
        self.assertNotEqual(ids[1], 1)
        self.assertEqual(self._enc("<s>Hello"), [1] + self._enc("Hello"))

    def test_chat_rows_pass(self) -> None:
        """Chat-format rows (letters-chat split, short-QA chat unsplit) start with <s> once; tail has no BOS."""
        from kvt.evaluate_benchmark import _encode, _split_tokens

        _, row = _row(True, letters=True, chat=True)
        ctx, tail = _split_tokens(self.tok, row)
        self.assertEqual(ctx[0], 1)
        self.assertNotEqual(ctx[1], 1)
        self.assertNotIn(1, tail)
        _, row = _row(False, letters=False, chat=True)
        ids = _encode(self.tok, row.prompt)
        self.assertEqual(ids[0], 1)
        self.assertNotEqual(ids[1], 1)
        with self.assertRaises(ValueError):  # --bos is for raw text only
            _encode(self.tok, row.prompt, bos=True)

    def test_raw_rows_refused_without_bos(self) -> None:
        from kvt.evaluate_benchmark import _encode, _split_tokens

        _, row = _row(True, letters=True)
        with self.assertRaisesRegex(ValueError, "must start with BOS"):
            _split_tokens(self.tok, row)
        _, row = _row(False, letters=False)
        with self.assertRaisesRegex(ValueError, "must start with BOS"):
            _encode(self.tok, row.prompt)

    def test_reason_prompts_start_with_bos(self) -> None:
        """kvt.reason.build_ids (the prompt builder of every think / generation bench, all arms incl. Bq)."""
        from kvt.chat import MISTRAL3
        from kvt.reason import ReasonItem, build_ids
        from kvt.reason_benches import letters_think_item

        _, row = _row(True, letters=True)
        think = letters_think_item(row, {"bench": "tinyqa"})  # a <bench>_think item
        gen = ReasonItem(id="g0", context="def f(x):\n    return x\n", question="Fix the bug in f.", answer=None)
        for item in (think, gen):
            for chat in (None, MISTRAL3):
                for with_context in (True, False):
                    for thinking in (True, False):
                        ids, split = build_ids(self.tok, item, with_context=with_context, thinking=thinking,
                                               chat=chat)
                        self.assertEqual(ids[0], 1)
                        self.assertNotEqual(ids[1], 1)
                        self.assertNotIn(1, ids[split:])

    def test_reason_guard_refuses_bosless_family_markup(self) -> None:
        import dataclasses

        from kvt.chat import MISTRAL3
        from kvt.reason import ReasonItem, build_ids

        no_bos = dataclasses.replace(MISTRAL3, head=MISTRAL3.head[len("<s>"):])
        with self.assertRaisesRegex(ValueError, "must start with BOS"):
            build_ids(self.tok, ReasonItem(id="x", context="Hello", question="world", answer=None), chat=no_bos)


class QwenUnchangedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _qwen_tok()

    def test_ids_unchanged_and_bos_refused(self) -> None:
        from kvt.chat import QWEN3
        from kvt.evaluate_benchmark import _encode, _split_tokens

        self.assertIsNone(self.tok.bos_token_id)
        self.assertFalse(QWEN3.requires_bos)
        enc = lambda t: self.tok.encode(t, add_special_tokens=False)  # noqa: E731
        _, row = _row(False, letters=False)
        self.assertEqual(_encode(self.tok, row.prompt), enc(row.prompt))
        _, row = _row(True, letters=True)
        self.assertEqual(_split_tokens(self.tok, row), (enc(row.context), enc(row.tail)))
        _, row = _row(True, letters=True, chat=True)  # Qwen chat rows: the literal markup, as tokenised before
        self.assertEqual(_split_tokens(self.tok, row), (enc(row.context), enc(row.tail)))
        _, row = _row(True, letters=True, bos=True)
        with self.assertRaisesRegex(ValueError, "no bos_token_id"):
            _split_tokens(self.tok, row)
        _, row = _row(False, letters=False, bos=True)
        with self.assertRaisesRegex(ValueError, "no bos_token_id"):
            _encode(self.tok, row.prompt, bos=True)

    def test_reason_ids_unchanged(self) -> None:
        from kvt.reason import ReasonItem, build_ids

        item = ReasonItem(id="x", context="The cat sat.", question="What did it do?", answer=None)
        ids, split = build_ids(self.tok, item, thinking=False)
        enc = lambda t: self.tok.encode(t, add_special_tokens=False)  # noqa: E731
        a = enc("<|im_start|>user\nThe cat sat.\n\n")
        self.assertEqual((ids, split), (a + enc("What did it do?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                                        len(a)))


class AnalysisNamesTest(unittest.TestCase):
    def test_bos_bench_names(self) -> None:
        from kvt.analysis import base_bench

        self.assertEqual(base_bench("quality_d50q10_bos"), "quality_d50q10")
        self.assertEqual(base_bench("hellaswag"), "hellaswag")

    def test_qa_rows_cache_names(self) -> None:
        """qa_rows reads <bench>_abcd_bos (split) / <bench>_bos (short) for a _bos bench; base names unchanged."""
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from kvt import analysis as A

        got: list[str] = []
        fake_cache = mock.Mock(native_cache=lambda model, key: (got.append(key), mock.Mock(path=Path("/nonexistent")))[1])
        with mock.patch.dict(sys.modules, {"kvt.cache": fake_cache}), \
                mock.patch("kvt.registry.resolve", lambda n: mock.Mock(model_id="m")), \
                mock.patch.dict(sys.modules, {"bench_plot": mock.Mock()}):
            import kvt

            with mock.patch.object(kvt, "cache", fake_cache, create=True):
                for bench, split in (("quality_d50q10_bos", True), ("hellaswag_bos", False),
                                     ("quality_d50q10", True), ("hellaswag", False),
                                     ("quality_d50q10_qonly_bos", True)):
                    A.qa_rows("A", "ministral-3B", "mistral-128B", bench, split)
        self.assertEqual(got, ["quality_d50q10_abcd_bos", "hellaswag_bos", "quality_d50q10_abcd", "hellaswag",
                               "quality_d50q10_qonly_abcd_bos"])


if __name__ == "__main__":
    unittest.main()
