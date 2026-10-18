"""GLM-5 pair (1018) native path, CPU, transformers >= 5.15 only (skipped on 4.57): kvt/glm5.py + kvt.chat GLM5.

Tiny random GlmMoeDsa (MLA + DSA indexer, top-k 4 so the sparse selection is active) and Glm4MoeLite (MLA) models:

(a) chunked prefill == one full pass (last logits, every cache slot incl. the indexer keys), and the RowCache <->
    DynamicCache round trip;
(b) kvt.arm.run_native / run_on_prefix (the eval paths) keep the RowCache and reproduce the full-prompt logits;
(c) kvt.reason.generate dispatches to the left-padded continuous batching: greedy tokens with 2 slots (refills, padding,
    shrinking) == the one-row-at-a-time generation == a plain argmax loop over full forwards;
(chat formats: tests/kvt/test_chat_glm5.py.)
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    import transformers

    HAVE_TF5 = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 15)
except ImportError:  # pragma: no cover
    HAVE_TF5 = False

VOCAB = 97


def _dsa(layers: int = 4, seed: int = 1):
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    torch.manual_seed(seed)
    # 16 indexer heads: no exact relu-zero ties in the top-k scores (a tie breaks by tensor layout, which differs
    # between a chunked and a full pass; with 2 heads the tiny model has many)
    cfg = GlmMoeDsaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                          num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16,
                          q_lora_rank=24, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_routed_experts=8,
                          num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, index_n_heads=16,
                          index_head_dim=16, index_topk=4, indexer_types=["full", "shared", "full", "shared"][:layers],
                          pad_token_id=0, eos_token_id=1, max_position_embeddings=512,
                          rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"})
    cfg._attn_implementation = "sdpa"
    return GlmMoeDsaForCausalLM(cfg).eval()


def _lite(layers: int = 3, seed: int = 2):
    from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

    torch.manual_seed(seed)
    cfg = Glm4MoeLiteConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                            num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16,
                            q_lora_rank=24, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_routed_experts=8,
                            num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, pad_token_id=0,
                            eos_token_id=1, max_position_embeddings=512)
    cfg._attn_implementation = "sdpa"
    return Glm4MoeLiteForCausalLM(cfg).eval()


def _ids(n: int, seed: int) -> list[int]:
    return torch.randint(2, VOCAB, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class PrefillCacheTest(unittest.TestCase):
    def test_chunked_equals_full(self) -> None:
        from kvt.glm5 import RowCache, from_dynamic, prefill, to_dynamic

        for model in (_dsa(), _lite()):
            ids = _ids(37, 0)
            full_logits, full = prefill(model, ids, chunk=1000)
            for chunk in (5, 16):
                logits, rc = prefill(model, ids, chunk=chunk)
                self.assertIsInstance(rc, RowCache)
                self.assertEqual(rc.length, 37)
                torch.testing.assert_close(logits, full_logits, rtol=1e-4, atol=1e-4)
                for (k, v), (k0, v0) in zip(rc, full, strict=True):
                    self.assertEqual((k.shape[-1], v.shape[-1]), (16, 8))  # latent, rope key
                    torch.testing.assert_close(k, k0, rtol=1e-4, atol=1e-5)
                    torch.testing.assert_close(v, v0, rtol=1e-4, atol=1e-5)
                for i, i0 in zip(rc.indexer, full.indexer, strict=True):
                    self.assertEqual(i is None, i0 is None)
                    if i is not None:
                        torch.testing.assert_close(i, i0, rtol=1e-4, atol=1e-5)
            if model.config.model_type == "glm_moe_dsa":
                self.assertEqual([i is not None for i in full.indexer], [True, False, True, False])
            back = from_dynamic(to_dynamic(model, full))
            self.assertTrue(all(a[0] is b[0] and a[1] is b[1] for a, b in zip(back, full)))

    def test_prefix_then_tail_equals_full(self) -> None:
        from kvt import arm as arm_mod
        from kvt.glm5 import RowCache

        for model in (_dsa(), _lite()):
            ids = _ids(30, 1)
            ref = arm_mod.run_native(model, torch.tensor([ids]))
            self.assertIsInstance(ref.cache, RowCache)
            prefix = arm_mod.native_prefix_cache(model, torch.tensor([ids[:21]]))
            before = [k.clone() for k, _v in prefix]
            out = arm_mod.run_on_prefix(model, torch.tensor([ids[21:]]), prefix)
            self.assertIsInstance(out.cache, RowCache)
            self.assertEqual(out.cache.length, 30)
            torch.testing.assert_close(out.logits, ref.logits, rtol=1e-4, atol=1e-4)
            self.assertTrue(all(torch.equal(a, k) for a, (k, _v) in zip(before, prefix)))  # prefix unchanged


def _greedy_loop(model, ids: list[int], n: int, stop: set[int]) -> list[int]:
    out, cur = [], list(ids)
    with torch.no_grad():
        for _ in range(n):
            t = int(model(input_ids=torch.tensor([cur])).logits[0, -1].argmax())
            out.append(t)
            if t in stop:
                break
            cur.append(t)
    return out


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class GenerateTest(unittest.TestCase):
    def test_batched_equals_sequential_and_plain_loop(self) -> None:
        from kvt import arm as arm_mod
        from kvt.reason import GenJob, generate

        for model in (_dsa(), _lite()):
            prompts = [_ids(n, 10 + n) for n in (9, 23, 14, 6, 17)]
            budgets = [12, 5, 9, 15, 7]

            def run(slots: int) -> dict[int, list[int]]:
                got: dict[int, list[int]] = {}

                def start(p):
                    res = arm_mod.run_native(model, torch.tensor([p]))
                    return res.logits[0], res.cache

                jobs = [GenJob(key=i, seed=i, length=len(p), budget=b, start=lambda p=p: start(p))
                        for i, (p, b) in enumerate(zip(prompts, budgets))]
                st = generate(model, jobs, slots=slots, cache_len=0, stop_ids=set(), greedy=True,
                              on_done=lambda job, g, _f: got.__setitem__(job.key, list(g)))
                self.assertEqual(st["jobs"], len(prompts))
                return got

            two, one = run(2), run(1)
            for i, (p, b) in enumerate(zip(prompts, budgets)):
                self.assertEqual(len(two[i]), b)
                self.assertEqual(two[i], one[i], (model.config.model_type, i))
                self.assertEqual(two[i], _greedy_loop(model, p, b, set()), (model.config.model_type, i))


if __name__ == "__main__":
    unittest.main()
