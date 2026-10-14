"""Registry entries and tokenizer gate for the Qwen2.5 72B-target source sweep (1015 plan)."""

from __future__ import annotations

import unittest

from kvt.registry import REGISTRY


EXPECTED_Q25 = {
    # name: (model_id, layers, kv_heads)
    "q25-1.5B": ("Qwen/Qwen2.5-1.5B-Instruct", 28, 2),
    "q25-3B": ("Qwen/Qwen2.5-3B-Instruct", 36, 2),
    "q25-7B": ("Qwen/Qwen2.5-7B-Instruct", 28, 4),
    "q25-14B": ("Qwen/Qwen2.5-14B-Instruct", 48, 8),
    "q25-32B": ("Qwen/Qwen2.5-32B-Instruct", 64, 8),
    "q25-72B": ("Qwen/Qwen2.5-72B-Instruct", 80, 8),
}


class Qwen25RegistryTest(unittest.TestCase):
    def test_entries_present_and_pinned(self) -> None:
        for name, (model_id, layers, kv_heads) in EXPECTED_Q25.items():
            spec = REGISTRY[name]
            self.assertEqual(spec.model_id, model_id)
            self.assertRegex(spec.revision, r"^[0-9a-f]{40}$", name)
            self.assertEqual(spec.expected_layers, layers, name)
            self.assertEqual(spec.expected_kv_heads, kv_heads, name)
            self.assertEqual(spec.expected_head_dim, 128, name)

    def test_target_bigger_than_every_source(self) -> None:
        target = REGISTRY["q25-72B"]
        for name in EXPECTED_Q25:
            if name == "q25-72B":
                continue
            self.assertLess(REGISTRY[name].expected_layers, target.expected_layers, name)


class TokGateUnitTest(unittest.TestCase):
    """CPU-only gate logic test with stub tokenizers (no downloads)."""

    def test_gate_passes_identical_and_fails_different(self) -> None:
        import tools.tok_gate as tg

        class Tok:
            def __init__(self, shift: int) -> None:
                self.shift = shift

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(c) + self.shift for c in text]

        toks = {"same": Tok(0), "tgt": Tok(0), "diff": Tok(1)}
        original = tg._tokenizer
        tg._tokenizer = lambda name: toks[name]
        try:
            self.assertEqual(tg.run_gate("tgt", ["same"], 0, []), 0)
            self.assertEqual(tg.run_gate("tgt", ["diff"], 0, []), 1)
        finally:
            tg._tokenizer = original


if __name__ == "__main__":
    unittest.main()
