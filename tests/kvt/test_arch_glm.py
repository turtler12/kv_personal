"""CPU exactness tests for the GLM pair (1018): GLM-4-9B-0414 (``glm4``) -> GLM-4.7 (``glm4_moe``).

Both rotate only the first ``rotary_dim`` = head_dim * partial_rotary_factor dims of each head (the rest pass through):
``glm4`` INTERLEAVED in the key dtype, ``glm4_moe`` HALF-SPLIT (kvt/arch.py). Tiny random models built here (CPU):

(a) the rotary adapter reproduces each model's cache keys from the pre-RoPE keys (``glm4``: k_proj output, no k_norm;
    ``glm4_moe``: k_norm output) bitwise in fp32 and bf16, strips them back (round trip), leaves the pass-through dims
    untouched, and differs from a full-width rotation (the test discriminates partial from full);
(b) transformers' own ``apply_rotary_pos_emb`` of each module == the adapter's apply on random keys;
(c) ``require_half_split`` refuses both (interleaved / partial), so the direct-angle paths (HeteroFold attention
    calibration, task stage 2) cannot silently rotate the whole head;
(d) ``capture_content_cache`` keys == the pre-RoPE keys; identity bridge 9B-like -> itself reproduces native logits;
    the fused apply == the per-head apply for 2 -> 4 heads with the two partial conventions;
(e) DocObjective forward + backward glm4 -> glm4_moe: finite loss, finite non-zero grads.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

VOCAB, HEAD_DIM = 97, 16
IDS = dict(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r")


def _frozen(model):
    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _glm4(layers: int = 3, seed: int = 1, dtype=None):
    from transformers import Glm4Config, Glm4ForCausalLM

    torch.manual_seed(seed)
    cfg = Glm4Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=HEAD_DIM, partial_rotary_factor=0.5,
                     rope_theta=10_000.0, max_position_embeddings=256, pad_token_id=0, eos_token_id=1)
    cfg._attn_implementation = "sdpa"
    m = Glm4ForCausalLM(cfg)
    return _frozen(m.to(dtype) if dtype is not None else m)


def _glm4_moe(layers: int = 4, seed: int = 2, qk_norm: bool = True, dtype=None):
    from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

    torch.manual_seed(seed)
    cfg = Glm4MoeConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4, head_dim=HEAD_DIM,
                        partial_rotary_factor=0.5, rope_theta=1_000_000.0, max_position_embeddings=256,
                        n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1,
                        n_group=1, topk_group=1, use_qk_norm=qk_norm, pad_token_id=0, eos_token_id=1)
    cfg._attn_implementation = "sdpa"
    m = Glm4MoeForCausalLM(cfg)
    return _frozen(m.to(dtype) if dtype is not None else m)


def _cache_and_preroped(model, ids):
    """(legacy cache [(k, v)], per-layer pre-RoPE keys as [1, kv, seq, d]): k_norm output when the model has it,
    else k_proj output."""
    from kvt.cache_adapter import to_legacy_cache

    caps: dict[int, torch.Tensor] = {}
    hooks = []
    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        mod = getattr(attn, "k_norm", None) if getattr(attn, "use_qk_norm", False) else None
        hooks.append((mod or attn.k_proj).register_forward_hook(lambda _m, _i, o, li=li: caps.__setitem__(li, o)))
    try:
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    legacy = to_legacy_cache(out.past_key_values)
    pre = []
    for li, (k, _v) in enumerate(legacy):
        b, h, s, d = k.shape
        c = caps[li]
        pre.append(c.view(b, s, h, d).transpose(1, 2) if c.shape[-1] != d else c.transpose(1, 2))
    return legacy, pre


@unittest.skipUnless(HAVE_TORCH, "torch required")
class GlmRopeTest(unittest.TestCase):
    def test_dispatch_and_geometry(self) -> None:
        from kvt.arch import HALF_SPLIT, INTERLEAVED, kv_geometry, rope_convention
        from kvt.modeling import QwenRotaryAdapter

        a, b = _glm4(), _glm4_moe()
        self.assertEqual((rope_convention(a.config), rope_convention(b.config)), (INTERLEAVED, HALF_SPLIT))
        for m, heads in ((a, 2), (b, 4)):
            geo = kv_geometry(m.config)
            self.assertEqual((geo.kv_heads, geo.head_dim, geo.rotary_dim), (heads, HEAD_DIM, HEAD_DIM // 2))
            self.assertTrue(QwenRotaryAdapter(m).partial)

    def test_adapter_reproduces_model_cache(self) -> None:
        from kvt.modeling import QwenRotaryAdapter

        ids = torch.randint(2, VOCAB, (1, 24), generator=torch.Generator().manual_seed(0))
        pos = torch.arange(24)
        for dtype in (torch.float32, torch.bfloat16):
            for model, heads in ((_glm4(dtype=dtype), 2), (_glm4_moe(dtype=dtype), 4),
                                 (_glm4_moe(qk_norm=False, dtype=dtype), 4)):
                rope = QwenRotaryAdapter(model)
                legacy, pre = _cache_and_preroped(model, ids)
                for li, (k, _v) in enumerate(legacy):
                    self.assertEqual(tuple(k.shape), (1, heads, 24, HEAD_DIM))
                    self.assertTrue(torch.equal(rope.apply_keys(pre[li], pos), k), (model.config.model_type, dtype, li))
                    # pass-through dims are the pre-RoPE dims, unchanged
                    self.assertTrue(torch.equal(k[..., HEAD_DIM // 2:], pre[li][..., HEAD_DIM // 2:]))
                    stripped = rope.strip_keys(k, pos)
                    tol = (0, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)  # bf16: one ulp of the rotated value
                    torch.testing.assert_close(stripped.float(), pre[li].float(), rtol=tol[0], atol=tol[1])
                    self.assertTrue(torch.equal(stripped[..., HEAD_DIM // 2:], k[..., HEAD_DIM // 2:]))

    def test_matches_transformers_apply_rotary(self) -> None:
        from transformers.models.glm4 import modeling_glm4
        from transformers.models.glm4_moe import modeling_glm4_moe

        from kvt.modeling import QwenRotaryAdapter

        pos = torch.arange(30)
        g = torch.Generator().manual_seed(1)
        for model, mod in ((_glm4(), modeling_glm4), (_glm4_moe(), modeling_glm4_moe)):
            rope = QwenRotaryAdapter(model)
            for dtype in (torch.float32, torch.bfloat16):
                k = torch.randn(2, 3, 30, HEAD_DIM, generator=g).to(dtype)
                ref_in = torch.zeros((2, 30, 1), dtype=dtype)
                cos, sin = model.model.rotary_emb(ref_in, pos.unsqueeze(0).expand(2, -1))
                self.assertEqual(int(cos.shape[-1]), HEAD_DIM // 2)
                _q, ref = mod.apply_rotary_pos_emb(k, k, cos, sin)
                self.assertTrue(torch.equal(rope.apply_keys(k, pos), ref), (model.config.model_type, dtype))
                if dtype == torch.float32:
                    torch.testing.assert_close(rope.strip_keys(ref, pos), k, rtol=0, atol=1e-5)

    def test_partial_differs_from_full_and_between_conventions(self) -> None:
        from kvt.modeling import QwenRotaryAdapter
        from kvt.rope import apply_rope

        pos = torch.arange(20)
        k = torch.randn(1, 2, 20, HEAD_DIM, generator=torch.Generator().manual_seed(2))
        a, b = QwenRotaryAdapter(_glm4()), QwenRotaryAdapter(_glm4_moe())
        ka, kb = a.apply_keys(k, pos), b.apply_keys(k, pos)
        self.assertGreater(float((ka - kb).abs().max()), 1e-2)  # interleaved vs half-split
        cos, sin = b._cos_sin(k, pos)
        wrong = apply_rope(k, cos, sin)  # kvt.rope would widen 8-wide angles to the whole head
        self.assertGreater(float((wrong - kb).abs().max()), 1e-2)

    def test_direct_angle_paths_refuse(self) -> None:
        from kvt.modeling import QwenRotaryAdapter

        for m in (_glm4(), _glm4_moe()):
            with self.assertRaises(NotImplementedError):
                QwenRotaryAdapter(m).require_half_split("test")

    def test_sibling_rope_compatibility(self) -> None:
        from kvt.device import _sibling_rope_compatible

        self.assertFalse(_sibling_rope_compatible(_glm4(), _glm4_moe()))
        self.assertTrue(_sibling_rope_compatible(_glm4(seed=3), _glm4(seed=4)))


def _random_artifact(n_src: int, n_tgt: int, src_heads: int, tgt_heads: int, *, nu: int, seed: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(seed)
    fh = src_heads * HEAD_DIM
    maps = []
    for t in range(n_tgt):
        lo = min(n_src - nu, (t * n_src) // n_tgt)
        src = tuple(range(lo, lo + nu))
        per = {kind: tuple(LinearHeadMap(
            weights=torch.randn(len(src) * fh, HEAD_DIM, generator=g) / (len(src) * fh) ** 0.5,
            x_mean=torch.zeros(len(src) * fh), y_mean=torch.zeros(HEAD_DIM),
            source_layers=src, target_layer=t, target_head=h, kind=kind) for h in range(tgt_heads))
            for kind in ("key", "value")}
        maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=per["key"], value_maps=per["value"]))
    return TransferMapArtifact(**IDS, layer_maps=tuple(maps), source_kv_heads=src_heads, head_dim=HEAD_DIM)


def _identity_artifact(layers: int, heads: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    maps = []
    for t in range(layers):
        per = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(heads):
                w = torch.zeros(heads * HEAD_DIM, HEAD_DIM)
                w[h * HEAD_DIM:(h + 1) * HEAD_DIM] = torch.eye(HEAD_DIM)
                hm.append(LinearHeadMap(weights=w, x_mean=torch.zeros(heads * HEAD_DIM), y_mean=torch.zeros(HEAD_DIM),
                                        source_layers=(t,), target_layer=t, target_head=h, kind=kind))
            per[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=t, source_layers=(t,), key_maps=per["key"], value_maps=per["value"]))
    return TransferMapArtifact(**IDS, layer_maps=tuple(maps), source_kv_heads=heads, head_dim=HEAD_DIM)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class GlmPipelineTest(unittest.TestCase):
    def test_capture_content_cache(self) -> None:
        from kvt.calibration import capture_content_cache

        g = torch.Generator().manual_seed(4)
        docs = [torch.randint(2, VOCAB, (n,), generator=g).tolist() for n in (21, 16)]
        for model, layers, heads in ((_glm4(), 3, 2), (_glm4_moe(), 4, 4)):
            keys, values = capture_content_cache(model, docs, stride=2, dtype="float32")
            self.assertEqual(tuple(keys.shape[:3]), (layers, 1, heads))
            legacy, pre = _cache_and_preroped(model, torch.tensor([docs[0]]))
            n0 = len(range(0, 21, 2))
            for li in range(layers):
                torch.testing.assert_close(keys[li, :, :, :n0], pre[li][:, :, ::2], rtol=0, atol=1e-5)
                self.assertTrue(torch.equal(values[li, :, :, :n0], legacy[li][1][:, :, ::2]))

    def test_identity_bridge_reproduces_native(self) -> None:
        from kvt.arm import bridged_prefix_cache, run_native, run_on_prefix
        from kvt.map_fused import clear_fused_cache
        from kvt.modeling import QwenRotaryAdapter

        for model, heads in ((_glm4(3, seed=7), 2), (_glm4_moe(3, seed=8), 4)):
            rope = QwenRotaryAdapter(model)
            art = _identity_artifact(3, heads)
            prompt = torch.randint(2, VOCAB, (1, 30), generator=torch.Generator().manual_seed(8))
            native = run_native(model, prompt).logits
            for fused in ("0", "1"):
                clear_fused_cache()
                with mock.patch.dict(os.environ, {"KVT_MAP_FUSED": fused}):
                    cache = bridged_prefix_cache(model, model, art, prompt[:, :24], bridge="mapped",
                                                 source_rope=rope, target_rope=rope)
                    out = run_on_prefix(model, prompt[:, 24:], cache).logits
                torch.testing.assert_close(out, native, rtol=0, atol=1e-4, msg=f"{model.config.model_type} {fused}")
            clear_fused_cache()

    def test_fused_equals_per_head_2_to_4(self) -> None:
        from kvt.map_fused import map_source_cache_to_target_cache_fused, pack_fused_mapper
        from kvt.mapper import CacheLayer, map_source_cache_to_target_cache
        from kvt.modeling import QwenRotaryAdapter

        srope, trope = QwenRotaryAdapter(_glm4(3)), QwenRotaryAdapter(_glm4_moe(4))
        g = torch.Generator().manual_seed(9)
        T = 20
        layers = tuple(CacheLayer(keys=torch.randn(1, 2, T, HEAD_DIM, generator=g),
                                  values=torch.randn(1, 2, T, HEAD_DIM, generator=g)) for _ in range(3))
        pos = torch.arange(T)
        art = _random_artifact(3, 4, 2, 4, nu=2, seed=10)
        ref = map_source_cache_to_target_cache(layers, art, positions=pos, source_rope=srope, target_rope=trope)
        packed = pack_fused_mapper(art, device="cpu", dtype=torch.float32)
        out = map_source_cache_to_target_cache_fused(layers, packed, positions=pos, source_rope=srope,
                                                     target_rope=trope)
        for a, b in zip(out, ref, strict=True):
            self.assertEqual(tuple(a.keys.shape), (1, 4, T, HEAD_DIM))
            torch.testing.assert_close(a.keys, b.keys, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(a.values, b.values, rtol=1e-5, atol=1e-5)

    def test_doc_objective_glm4_to_moe(self) -> None:
        from kvt.calibration import capture_content_cache
        from kvt.distill import DistillConfig, DocObjective, fit_relative_depth_base, init_trainable
        from kvt.layer_selection import relative_depth_scores

        src, tgt = _glm4(3, seed=1), _glm4_moe(4, seed=2)
        g = torch.Generator().manual_seed(6)
        base_docs = [torch.randint(2, VOCAB, (64,), generator=g).tolist() for _ in range(4)]
        sk, sv = capture_content_cache(src, base_docs, stride=1, dtype="float32")
        tk, tv = capture_content_cache(tgt, base_docs, stride=1, dtype="float32")
        base = fit_relative_depth_base(sk, sv, tk, tv, layer_scores=relative_depth_scores(3, 4), k=2,
                                       ridge_lambda=0.01, standardize=False, center=False, **IDS)
        cfg = DistillConfig(distill_rank=4, continuation_len=8)
        dev = torch.device("cpu")
        params, coefs, lora, means = init_trainable(base, cfg, dev)
        with torch.no_grad():
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=dev, rt_dtype=torch.float32)
        docs = [torch.randint(2, VOCAB, (40,), generator=g).tolist() for _ in range(2)]
        for p in params:
            p.grad = None
        for di, doc in enumerate(docs):
            loss = obj.loss(doc, di) / len(docs)
            self.assertTrue(bool(torch.isfinite(loss.detach())))
            loss.backward()
        for p in params:
            self.assertIsNotNone(p.grad)
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(float(p.grad.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
