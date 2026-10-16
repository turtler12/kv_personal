"""CPU equivalence tests for the packed bridge fast path (round 3 W-B).

The packed path (KVT_PACKED=1, the default) must be BITWISE identical to the
historical unpacked path on one device: it runs the same elementwise RoPE
strip/apply (same cos/sin, same dtype) and the same centered einsum contraction,
only with prepacked, device-resident parameters and each source layer stripped
exactly once. Any numerical drift here would silently change every eval, so the
test demands exact equality, not a tolerance.
"""

from __future__ import annotations

import os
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


class PackedBridgeEquivalenceTest(unittest.TestCase):
    def setUp(self):
        from kvt.calibration import capture_content_cache
        from kvt.layer_selection import relative_depth_scores
        from kvt.mapper import fit_transfer_map

        torch.manual_seed(0)
        self.source = _tiny(4, 2, 4, 64)
        self.target = _tiny(6, 4, 8, 128)
        docs = [torch.randint(0, 128, (48,)).tolist() for _ in range(6)]
        ak, av = capture_content_cache(self.source, docs, stride=1, dtype="float32")
        bk, bv = capture_content_cache(self.target, docs, stride=1, dtype="float32")
        self.artifact = fit_transfer_map(
            ak, av, bk, bv, layer_scores=relative_depth_scores(4, 6), k=2,
            ridge_lambda=0.01, source_model_id="tinyA", source_revision="r0",
            target_model_id="tinyB", target_revision="r0",
        )
        self._env = {k: os.environ.get(k) for k in ("KVT_PACKED", "KVT_MAP_FP32")}

    def tearDown(self):
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _bridge(self, packed: bool, *, prompt, fp32: bool = False, timer=None):
        from kvt.arm import bridged_prefix_cache
        from kvt.modeling import QwenRotaryAdapter

        os.environ["KVT_PACKED"] = "1" if packed else "0"
        if fp32:
            os.environ["KVT_MAP_FP32"] = "1"
        else:
            os.environ.pop("KVT_MAP_FP32", None)
        return bridged_prefix_cache(
            self.source, self.target, self.artifact, prompt, bridge="mapped",
            source_rope=QwenRotaryAdapter(self.source),
            target_rope=QwenRotaryAdapter(self.target), timer=timer,
        )

    def test_packed_cache_bitwise_equals_unpacked(self) -> None:
        prompt = torch.randint(0, 128, (1, 40))
        slow = self._bridge(False, prompt=prompt)
        fast = self._bridge(True, prompt=prompt)
        self.assertEqual(len(slow), len(fast))
        for (ks, vs), (kf, vf) in zip(slow, fast):
            self.assertEqual(ks.dtype, kf.dtype)
            self.assertTrue(torch.equal(ks, kf), "packed keys differ from unpacked keys")
            self.assertTrue(torch.equal(vs, vf), "packed values differ from unpacked values")

    def test_packed_logits_bitwise_equal(self) -> None:
        from kvt.arm import run_on_prefix

        for seed in (1, 2):  # two docs (numerical-equivalence gate before timing)
            torch.manual_seed(seed)
            prompt = torch.randint(0, 128, (1, 40))
            tail = torch.tensor([[7]])
            slow = run_on_prefix(self.target, tail, self._bridge(False, prompt=prompt))
            fast = run_on_prefix(self.target, tail, self._bridge(True, prompt=prompt))
            self.assertTrue(torch.equal(slow.logits, fast.logits))

    def test_packed_fp32_diagnostic_matches_unpacked(self) -> None:
        prompt = torch.randint(0, 128, (1, 32))
        slow = self._bridge(False, prompt=prompt, fp32=True)
        fast = self._bridge(True, prompt=prompt, fp32=True)
        for (ks, vs), (kf, vf) in zip(slow, fast):
            self.assertTrue(torch.equal(ks, kf))
            self.assertTrue(torch.equal(vs, vf))

    def test_streaming_fp32_on_bf16_models_matches_unpacked(self) -> None:
        """bf16 caches + KVT_MAP_FP32 take the STREAMING packed path; must match unpacked fp32."""
        self.source = self.source.to(torch.bfloat16)
        self.target = self.target.to(torch.bfloat16)
        prompt = torch.randint(0, 128, (1, 32))
        slow = self._bridge(False, prompt=prompt, fp32=True)
        fast = self._bridge(True, prompt=prompt, fp32=True)
        for (ks, vs), (kf, vf) in zip(slow, fast):
            self.assertEqual(ks.dtype, kf.dtype)
            torch.testing.assert_close(ks.float(), kf.float(), rtol=0, atol=0)
            torch.testing.assert_close(vs.float(), vf.float(), rtol=0, atol=0)

    def test_key_renorm_refuses_fast_path(self) -> None:
        """key_renorm must keep the validated unpacked path (renorm re-applies RoPE itself)."""
        from kvt.arm import _fast_path_ropes
        from kvt.modeling import QwenRotaryAdapter

        srope = QwenRotaryAdapter(self.source)
        trope = QwenRotaryAdapter(self.target)
        self.assertTrue(_fast_path_ropes(srope, trope, key_renorm=False))
        self.assertFalse(_fast_path_ropes(srope, None, key_renorm=True))
        self.assertFalse(_fast_path_ropes(object(), trope, key_renorm=False))

    def test_phase_timer_covers_pipeline(self) -> None:
        from kvt.timing import PhaseTimer

        timer = PhaseTimer(synchronize=lambda: None)
        prompt = torch.randint(0, 128, (1, 24))
        self._bridge(True, prompt=prompt, timer=timer)
        phases = timer.snapshot()
        for name in ("A_prefill", "transfer", "strip", "map", "reapply", "per_layer_moves"):
            self.assertIn(name, phases)
            self.assertGreaterEqual(phases[name], 0.0)


if __name__ == "__main__":
    unittest.main()
