"""GLM-5 pair (1018) chat formats vs the pinned templates (transformers >= 5.15: the GLM-5 tokenizer files):
GLM-5.3 effort variants (max / high / low; thinking off = the template's empty think block), GLM-4.7-Flash's own
template (its native arms), stop ids == generation_config eos ids, KVT_GLM5_EFFORT selection, the [gMASK]<sop> start on
kvt.reason prompts. Needs the pinned tokenizer files: KVT_TEST_GLM5_TOKDIR=<dir with GLM-5.3/ and GLM-4.7-Flash/> or
the local HF cache."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

try:
    import transformers

    HAVE_TF5 = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 15)
except ImportError:  # pragma: no cover
    HAVE_TF5 = False


def _tokdir() -> Path | None:
    d = os.environ.get("KVT_TEST_GLM5_TOKDIR")
    return Path(d) if d and (Path(d) / "GLM-5.3" / "tokenizer.json").exists() else None


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class ChatGlm5Test(unittest.TestCase):
    def _toks(self):
        from transformers import AutoTokenizer

        d = _tokdir()
        if d is not None:
            return AutoTokenizer.from_pretrained(d / "GLM-5.3"), AutoTokenizer.from_pretrained(d / "GLM-4.7-Flash")
        try:
            from kvt.registry import resolve

            a, b = resolve("glm5.3"), resolve("glm4.7-flash")
            return (AutoTokenizer.from_pretrained(a.model_id, revision=a.revision, local_files_only=True),
                    AutoTokenizer.from_pretrained(b.model_id, revision=b.revision, local_files_only=True))
        except OSError:
            self.skipTest("GLM-5 tokenizer files not available (set KVT_TEST_GLM5_TOKDIR)")

    def test_templates_byte_equal(self) -> None:
        from kvt.chat import GLM4_FLASH, GLM5, GLM5_BY_EFFORT, check_bos, for_tokenizer, glm5_format, start_ids

        t5, tf = self._toks()
        m = [{"role": "user", "content": "Some content.\n\nQuestion?"}]
        body = m[0]["content"]
        for effort, fmt in GLM5_BY_EFFORT.items():
            kw = {} if effort == "max" else {"reasoning_effort": effort}
            on = t5.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)
            self.assertEqual(on, fmt.head + body + fmt.assistant_open(True), effort)
            hist = t5.apply_chat_template(m + [{"role": "assistant", "content": "ANS"}], tokenize=False, **kw)
            self.assertTrue(hist.startswith(fmt.head + body + fmt.assistant_open(False) + "ANS"), (effort, hist))
        for flag in (True, False):
            ref = tf.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=flag)
            self.assertEqual(ref, GLM4_FLASH.head + body + GLM4_FLASH.assistant_open(flag))
        self.assertIs(for_tokenizer(t5), GLM5)
        self.assertIs(for_tokenizer(tf), GLM5)
        self.assertEqual(GLM5.family, "glm5_high")  # the pair's default effort
        with mock.patch.dict(os.environ, {"KVT_GLM5_EFFORT": "max"}):
            self.assertIs(for_tokenizer(t5), GLM5_BY_EFFORT["max"])
            self.assertEqual(glm5_format().family, "glm5_max")
        self.assertEqual(sorted(GLM5.stop_ids(t5)), [154820, 154827, 154829])  # generation_config eos ids
        ids = t5.encode(GLM5.head + body + GLM5.assistant_open(True), add_special_tokens=False)
        self.assertEqual(start_ids(GLM5, t5), ids[:2])
        check_bos(GLM5, t5, ids)
        with self.assertRaises(ValueError):
            check_bos(GLM5, t5, ids[2:])

    def test_reason_build_ids(self) -> None:
        from kvt.chat import GLM5
        from kvt.reason import ReasonItem, build_ids

        t5, _tf = self._toks()
        item = ReasonItem(id="x", context="Ctx text.", question="Q?", answer="a", meta={})
        ids, split = build_ids(t5, item, thinking=False, chat=GLM5)
        self.assertEqual(ids[:2], [154822, 154824])
        self.assertEqual(t5.decode(ids), GLM5.head + "Ctx text.\n\nQ?" + GLM5.assistant_open(False))


if __name__ == "__main__":
    unittest.main()
