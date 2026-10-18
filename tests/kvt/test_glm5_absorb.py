"""Absorbed-MLA decode (kvt/glm5_absorb.py, 1018), CPU, transformers >= 5.15: a decode step in the absorbed form ==
the transformers expand_kv path (float tolerance) on a tiny GlmMoeDsa (top-k 4: the DSA mask is active), with a plain
kv_b_proj and with an FP8-like kv_b_proj (fp8 weights + block scales whose forward quantises activations like the
fine-grained FP8 kernel); greedy generation (kvt.glm5.generate) is unchanged."""

from __future__ import annotations

import os
import unittest
from unittest import mock

try:
    import torch
    import transformers

    HAVE_TF5 = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 15)
except ImportError:  # pragma: no cover
    HAVE_TF5 = False

VOCAB = 97


def _dsa(seed: int = 1, kv_lora: int = 128):
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    torch.manual_seed(seed)
    cfg = GlmMoeDsaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                          num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=kv_lora,
                          q_lora_rank=24, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_routed_experts=8,
                          num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, index_n_heads=16,
                          index_head_dim=16, index_topk=4, indexer_types=["full", "shared", "full", "shared"],
                          pad_token_id=0, eos_token_id=1, max_position_embeddings=512,
                          rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"})
    cfg._attn_implementation = "sdpa"
    return GlmMoeDsaForCausalLM(cfg).eval()


class _FakeFP8Linear(torch.nn.Module if HAVE_TF5 else object):
    """FP8 weight + 128x128 block scales; forward = the fine-grained kernel's math (activations fake-quantised)."""

    def __init__(self, lin: "torch.nn.Linear") -> None:
        super().__init__()
        w = lin.weight.detach().float()
        n, k = w.shape
        self.block_size = [128, 128]
        s = w.reshape(-(-n // 128), min(128, n), k // 128, 128).abs().amax((1, 3)) / 448.0 if n % 128 == 0 else None
        if s is None:
            s = torch.full((-(-n // 128), k // 128), float(w.abs().max()) / 448.0)
        full = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
        self.weight = torch.nn.Parameter((w / full).to(torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)

    def forward(self, x):
        from kvt.fp8_grad import dequant_fp8_block
        from kvt.glm5_absorb import fake_quant

        w = dequant_fp8_block(self.weight, self.weight_scale_inv, self.block_size)
        return torch.nn.functional.linear(fake_quant(x), w).to(x.dtype)


def _ids(n: int, seed: int) -> list[int]:
    return torch.randint(2, VOCAB, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class AbsorbTest(unittest.TestCase):
    def _step_logits(self, model, ids, absorbed: bool):
        from kvt.glm5 import prefill, to_dynamic
        from kvt.glm5_absorb import install_absorbed_decode

        if absorbed:
            install_absorbed_decode(model)
        _, rc = prefill(model, ids[:-1])
        with torch.no_grad(), mock.patch.dict(os.environ, {"KVT_GLM5_ABSORB": "1" if absorbed else "0"}):
            mask = torch.ones(1, len(ids), dtype=torch.long)
            out = model(input_ids=torch.tensor([ids[-1:]]), attention_mask=mask,
                        position_ids=torch.tensor([[len(ids) - 1]]), past_key_values=to_dynamic(model, rc),
                        use_cache=True)
        return out.logits[0, -1]

    def test_decode_step_equals_expand(self) -> None:
        for fp8 in (False, True):
            model = _dsa()
            if fp8:
                for layer in model.model.layers:
                    layer.self_attn.kv_b_proj = _FakeFP8Linear(layer.self_attn.kv_b_proj)
            ids = _ids(23, 3)
            ref = self._step_logits(model, ids, absorbed=False)
            got = self._step_logits(model, ids, absorbed=True)
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4, msg=f"fp8={fp8}")

    def test_greedy_generation_unchanged(self) -> None:
        from kvt import arm as arm_mod
        from kvt.reason import GenJob, generate

        def run(absorbed: bool) -> dict:
            model = _dsa(seed=5)
            got: dict = {}

            def start(p):
                r = arm_mod.run_native(model, torch.tensor([p]))
                return r.logits[0], r.cache

            prompts = [_ids(n, 30 + n) for n in (9, 17, 12)]
            jobs = [GenJob(key=i, seed=i, length=len(p), budget=8, start=lambda p=p: start(p))
                    for i, p in enumerate(prompts)]
            with mock.patch.dict(os.environ, {"KVT_GLM5_ABSORB": "1" if absorbed else "0"}):
                generate(model, jobs, slots=2, cache_len=0, stop_ids=set(), greedy=True,
                         on_done=lambda job, g, _f: got.__setitem__(job.key, list(g)))
            return got

        self.assertEqual(run(True), run(False))


if __name__ == "__main__":
    unittest.main()
