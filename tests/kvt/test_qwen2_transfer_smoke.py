"""End-to-end CPU exactness smoke for Qwen2-architecture transfers (72B sweep, 1015 plan).

Covers what the Qwen3-only suite does not: no q_norm/k_norm (QKV bias), and a source whose
KV-head count differs from the target's (q25-1.5B/3B have 2, 7B has 4, target 72B has 8).
Tiny random-weight models: asserts shapes, finiteness and the full capture->fit->bridge->decode
path, not quality.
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


class Qwen2TransferSmokeTest(unittest.TestCase):
    def test_capture_fit_bridge_decode(self) -> None:
        from kvt.arm import bridged_prefix_cache, run_native, run_on_prefix
        from kvt.calibration import capture_content_cache
        from kvt.layer_selection import relative_depth_scores
        from kvt.mapper import fit_transfer_map
        from kvt.modeling import QwenRotaryAdapter

        torch.manual_seed(0)
        source = _tiny(4, 2, 4, 64)   # 2 KV heads (q25-1.5B class)
        target = _tiny(6, 4, 8, 128)  # 4 KV heads

        docs = [torch.randint(0, 128, (48,)).tolist() for _ in range(6)]
        ak, av = capture_content_cache(source, docs, stride=1, dtype="float32")
        bk, bv = capture_content_cache(target, docs, stride=1, dtype="float32")
        self.assertEqual(tuple(ak.shape)[:3], (4, 1, 2))
        self.assertEqual(tuple(bk.shape)[:3], (6, 1, 4))

        artifact = fit_transfer_map(
            ak, av, bk, bv, layer_scores=relative_depth_scores(4, 6), k=2,
            ridge_lambda=0.01, source_model_id="tinyA", source_revision="r0",
            target_model_id="tinyB", target_revision="r0",
        )
        self.assertEqual(artifact.source_kv_heads, 2)
        self.assertEqual(len(artifact.layer_maps), 6)
        # design = k source layers x 2 heads x head_dim(16) = 64 inputs per head map
        self.assertEqual(tuple(artifact.layer_maps[0].key_maps[0].weights.shape), (64, 16))

        prefix = torch.randint(0, 128, (1, 40))
        tail = torch.randint(0, 128, (1, 5))
        cache = bridged_prefix_cache(
            source, target, artifact, prefix, bridge="mapped",
            source_rope=QwenRotaryAdapter(source), target_rope=QwenRotaryAdapter(target),
        )
        result = run_on_prefix(target, tail, cache)
        self.assertEqual(len(result.cache), 6)
        self.assertEqual(result.cache[0][0].shape[1], 4)
        self.assertTrue(torch.isfinite(result.logits).all())

        native = run_native(target, torch.cat([prefix, tail], dim=1))
        kl = torch.nn.functional.kl_div(
            torch.log_softmax(result.logits.float(), -1),
            torch.log_softmax(native.logits.float(), -1),
            log_target=True, reduction="sum",
        )
        self.assertTrue(torch.isfinite(kl))


if __name__ == "__main__":
    unittest.main()
