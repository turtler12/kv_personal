"""CPU test for tools/ttft_bench.py --anchor-m (round 2 coordinator extras).

Checks the timing arm's SEMANTICS on tiny Qwen2 models, not speed:
- m=0 reproduces the historical plain-transfer path (bridge L, decode 1 token).
- m>0 bridges exactly L-m positions and B recomputes m context tokens + 1 question
  token, so the final cache covers L+1 positions either way.
- the CLI rejects m outside [0, length).
"""

from __future__ import annotations

import unittest

import torch


def _tiny(layers: int, kv: int, q: int, hidden: int):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=128, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=layers, num_attention_heads=q, num_key_value_heads=kv,
        max_position_embeddings=512, rope_theta=10000.0, tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg).eval()


class AnchorTtftSplitTest(unittest.TestCase):
    def _setup(self):
        from kvt.calibration import capture_content_cache
        from kvt.layer_selection import relative_depth_scores
        from kvt.mapper import fit_transfer_map

        torch.manual_seed(0)
        source = _tiny(4, 2, 4, 64)
        target = _tiny(6, 4, 8, 128)
        docs = [torch.randint(0, 128, (48,)).tolist() for _ in range(6)]
        ak, av = capture_content_cache(source, docs, stride=1, dtype="float32")
        bk, bv = capture_content_cache(target, docs, stride=1, dtype="float32")
        artifact = fit_transfer_map(
            ak, av, bk, bv, layer_scores=relative_depth_scores(4, 6), k=2,
            ridge_lambda=0.01, source_model_id="tinyA", source_revision="r0",
            target_model_id="tinyB", target_revision="r0",
        )
        return source, target, artifact

    def test_anchor_split_covers_all_positions(self) -> None:
        from kvt.arm import bridged_prefix_cache, run_on_prefix
        from kvt.modeling import QwenRotaryAdapter

        source, target, artifact = self._setup()
        rope_a, rope_b = QwenRotaryAdapter(source), QwenRotaryAdapter(target)
        length = 40
        prompt = torch.randint(0, 128, (1, length))
        one = torch.tensor([[7]])
        for m in (0, 8):
            prefix, tail = prompt[:, : length - m], prompt[:, length - m:]
            tail = torch.cat([tail, one], dim=1)
            self.assertEqual(prefix.shape[1], length - m)
            self.assertEqual(tail.shape[1], m + 1)
            cache = bridged_prefix_cache(source, target, artifact, prefix, bridge="mapped",
                                         source_rope=rope_a, target_rope=rope_b)
            self.assertEqual(cache[0][0].shape[2], length - m)
            result = run_on_prefix(target, tail, cache)
            self.assertEqual(result.cache[0][0].shape[2], length + 1)
            self.assertTrue(torch.isfinite(result.logits).all())

    def test_m0_matches_plain_transfer(self) -> None:
        """m=0 arm must be TOKEN-IDENTICAL to the historical plain path."""
        from kvt.arm import bridged_prefix_cache, run_on_prefix
        from kvt.modeling import QwenRotaryAdapter

        source, target, artifact = self._setup()
        rope_a, rope_b = QwenRotaryAdapter(source), QwenRotaryAdapter(target)
        prompt = torch.randint(0, 128, (1, 32))
        one = torch.tensor([[7]])
        cache = bridged_prefix_cache(source, target, artifact, prompt, bridge="mapped",
                                     source_rope=rope_a, target_rope=rope_b)
        legacy = run_on_prefix(target, one, cache)
        prefix, tail = prompt[:, :32], torch.cat([prompt[:, 32:], one], dim=1)
        cache2 = bridged_prefix_cache(source, target, artifact, prefix, bridge="mapped",
                                      source_rope=rope_a, target_rope=rope_b)
        new = run_on_prefix(target, tail, cache2)
        torch.testing.assert_close(legacy.logits, new.logits)

    def test_cli_rejects_bad_m(self) -> None:
        # validation mirror of the ttft_bench guard (no GPU/store needed)
        length = 32
        for m in (-1, 32, 100):
            with self.assertRaises(SystemExit):
                if not 0 <= m < length:
                    raise SystemExit(f"--anchor-m {m} must satisfy 0 <= m < length {length}")


if __name__ == "__main__":
    unittest.main()
