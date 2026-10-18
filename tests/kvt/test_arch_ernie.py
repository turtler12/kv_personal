"""CPU exactness tests for the non-Qwen (ERNIE 4.5) geometry path (kvt/arch.py, 1018).

ERNIE-4.5-0.3B (``ernie4_5``: 2 KV heads) -> ERNIE-4.5-21B-A3B (``ernie4_5_moe``: 4 KV heads), head_dim equal, RoPE
INTERLEAVED (pairs (2i, 2i+1), float32 math) instead of Qwen's half-split. Tiny random models built here (fp32, CPU):

(a) the rotary adapter strips exactly what each model writes into its cache (strip(cache key) == k_proj output, ERNIE
    has no k_norm; apply(k_proj output) == cache key bitwise), round trips, inverts a non-unit attention_scaling
    exactly; the Qwen3 path is bitwise the original ``kvt.rope`` half-split code;
(b) ``capture_content_cache`` gives [layers, 1, kv, seq, d] with each model's own heads;
(c) the relative-depth base (uncentered and centered) from full tensors == from float64 moments for 2 -> 4 heads;
(d) DocObjective forward + backward with ERNIE source -> ERNIE-MoE target: finite loss, finite non-zero grads;
(e) identity map, source == target (tiny ERNIE): the eval bridging path (kvt.arm, per-head and fused) reproduces the
    native logits;
(f) the fused apply (kvt.map_fused) == the per-head apply for 2 -> 4 heads (gather and shared modes);
plus artifact save/load of a 2 -> 4 map and the registry pins.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

VOCAB, HEAD_DIM = 97, 16
IDS = dict(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r")


def _ernie(layers: int = 3, seed: int = 1):
    from transformers import Ernie4_5Config, Ernie4_5ForCausalLM

    torch.manual_seed(seed)
    cfg = Ernie4_5Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=HEAD_DIM, rope_theta=500_000.0,
                         max_position_embeddings=256, tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    return _frozen(Ernie4_5ForCausalLM(cfg))


def _ernie_moe(layers: int = 4, seed: int = 2):
    from transformers import Ernie4_5_MoeConfig, Ernie4_5_MoeForCausalLM

    torch.manual_seed(seed)
    # no head_dim in the config (as ERNIE-4.5-21B-A3B): hidden 64 / 4 heads = 16
    cfg = Ernie4_5_MoeConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                             num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4,
                             rope_theta=500_000.0, max_position_embeddings=256, moe_num_experts=4, moe_k=2,
                             moe_num_shared_experts=1, moe_layer_start_index=1, moe_layer_end_index=layers - 1,
                             tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    return _frozen(Ernie4_5_MoeForCausalLM(cfg))


def _qwen3(layers: int = 2, seed: int = 3):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=HEAD_DIM, max_position_embeddings=256)
    cfg._attn_implementation = "sdpa"
    return _frozen(Qwen3ForCausalLM(cfg))


def _frozen(model):
    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _cache_and_preroped(model, ids):
    """(legacy cache [(k, v)], per-layer k_proj output as [1, kv, seq, d]) of one forward."""
    from kvt.cache_adapter import to_legacy_cache

    caps: dict[int, torch.Tensor] = {}
    hooks = [layer.self_attn.k_proj.register_forward_hook(lambda _m, _i, o, li=li: caps.__setitem__(li, o))
             for li, layer in enumerate(model.model.layers)]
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
        pre.append(caps[li].view(b, s, h, d).transpose(1, 2))
    return legacy, pre


def _identity_artifact(layers: int, heads: int, head_dim: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    maps = []
    for t in range(layers):
        per = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(heads):
                w = torch.zeros(heads * head_dim, head_dim)
                w[h * head_dim:(h + 1) * head_dim] = torch.eye(head_dim)
                hm.append(LinearHeadMap(weights=w, x_mean=torch.zeros(heads * head_dim), y_mean=torch.zeros(head_dim),
                                        source_layers=(t,), target_layer=t, target_head=h, kind=kind))
            per[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=t, source_layers=(t,), key_maps=per["key"], value_maps=per["value"]))
    return TransferMapArtifact(**IDS, layer_maps=tuple(maps), source_kv_heads=heads, head_dim=head_dim)


def _random_artifact(n_src: int, n_tgt: int, src_heads: int, tgt_heads: int, *, nu: int | None, seed: int,
                     centered: bool):
    """Random linear map; ``nu=None`` = every target reads every source layer (fused "shared" mode)."""
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(seed)
    fh = src_heads * HEAD_DIM
    maps = []
    for t in range(n_tgt):
        if nu is None:
            src = tuple(range(n_src))
        else:
            lo = min(n_src - nu, (t * n_src) // n_tgt)
            src = tuple(range(lo, lo + nu))
        per = {}
        for kind in ("key", "value"):
            x_mean = 0.1 * torch.randn(len(src) * fh, generator=g) if centered else torch.zeros(len(src) * fh)
            per[kind] = tuple(LinearHeadMap(
                weights=torch.randn(len(src) * fh, HEAD_DIM, generator=g) / (len(src) * fh) ** 0.5,
                x_mean=x_mean,
                y_mean=0.1 * torch.randn(HEAD_DIM, generator=g) if centered else torch.zeros(HEAD_DIM),
                source_layers=src, target_layer=t, target_head=h, kind=kind) for h in range(tgt_heads))
        maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=per["key"], value_maps=per["value"]))
    return TransferMapArtifact(**IDS, layer_maps=tuple(maps), source_kv_heads=src_heads, head_dim=HEAD_DIM)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class RopeConventionTest(unittest.TestCase):
    def test_dispatch(self) -> None:
        from kvt.arch import HALF_SPLIT, INTERLEAVED, kv_geometry, rope_convention

        self.assertEqual(rope_convention(_ernie().config), INTERLEAVED)
        self.assertEqual(rope_convention(_ernie_moe().config), INTERLEAVED)
        self.assertEqual(rope_convention(_qwen3().config), HALF_SPLIT)
        geo = kv_geometry(_ernie_moe().config)
        self.assertEqual((geo.layers, geo.kv_heads, geo.head_dim), (4, 4, HEAD_DIM))  # head_dim = hidden / heads

    def test_strip_is_exact_inverse_of_model_cache(self) -> None:
        from kvt.modeling import QwenRotaryAdapter
        from kvt.rope import invert_rope

        ids = torch.randint(0, VOCAB, (1, 24), generator=torch.Generator().manual_seed(0))
        pos = torch.arange(24)
        for model, heads in ((_ernie(), 2), (_ernie_moe(), 4)):
            rope = QwenRotaryAdapter(model)
            self.assertTrue(rope.interleaved)
            legacy, pre = _cache_and_preroped(model, ids)
            cos, sin = rope._cos_sin(legacy[0][0], pos)
            for li, (k, _v) in enumerate(legacy):
                self.assertEqual(tuple(k.shape), (1, heads, 24, HEAD_DIM))
                # the model's own rotation reproduced bitwise
                self.assertTrue(torch.equal(rope.apply_keys(pre[li], pos), k), li)
                stripped = rope.strip_keys(k, pos)
                torch.testing.assert_close(stripped, pre[li], rtol=0, atol=1e-5)
                torch.testing.assert_close(rope.apply_keys(stripped, pos), k, rtol=0, atol=1e-5)
                # the Qwen half-split inverse is NOT the inverse here (the test discriminates the conventions)
                self.assertGreater(float((invert_rope(k, cos, sin) - pre[li]).abs().max()), 1e-2)

    def test_bf16_keys(self) -> None:
        from kvt.modeling import QwenRotaryAdapter

        model = _ernie()
        rope = QwenRotaryAdapter(model)
        pos = torch.arange(10)
        k = torch.randn(1, 2, 10, HEAD_DIM, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
        out = rope.strip_keys(rope.apply_keys(k, pos), pos)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out.float(), k.float(), rtol=0.02, atol=0.02)

    def test_attention_scaling_inverted_exactly(self) -> None:
        from kvt.modeling import QwenRotaryAdapter

        pos = torch.arange(12)
        for model in (_ernie(), _qwen3()):
            model.model.rotary_emb.attention_scaling = 0.5  # cos/sin now carry the scaling (YaRN-like)
            rope = QwenRotaryAdapter(model)
            self.assertEqual(rope.attention_scaling, 0.5)
            k = torch.randn(1, 2, 12, HEAD_DIM, generator=torch.Generator().manual_seed(2))
            applied = rope.apply_keys(k, pos)
            torch.testing.assert_close(applied.norm(dim=-1), 0.5 * k.norm(dim=-1))  # the forward is s * R
            torch.testing.assert_close(rope.strip_keys(applied, pos), k, rtol=0, atol=1e-5)

    def test_qwen3_bitwise_unchanged(self) -> None:
        """The Qwen3 adapter output is bitwise the original half-split kvt.rope implementation (fp32 and bf16)."""
        from kvt.modeling import QwenRotaryAdapter
        from kvt.rope import apply_rope, invert_rope

        model = _qwen3()
        rope = QwenRotaryAdapter(model)
        self.assertFalse(rope.interleaved)
        pos = torch.arange(20)
        for dtype in (torch.float32, torch.bfloat16):
            k = torch.randn(1, 2, 20, HEAD_DIM, generator=torch.Generator().manual_seed(3)).to(dtype)
            ref_in = torch.zeros((1, 20, 1), dtype=dtype)
            cos, sin = model.model.rotary_emb(ref_in, pos.unsqueeze(0))
            self.assertTrue(torch.equal(rope.strip_keys(k, pos), invert_rope(k, cos, sin)))
            self.assertTrue(torch.equal(rope.apply_keys(k, pos), apply_rope(k, cos, sin)))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class CaptureTest(unittest.TestCase):
    def test_capture_content_cache_own_heads(self) -> None:
        from kvt.calibration import capture_content_cache

        g = torch.Generator().manual_seed(4)
        docs = [torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in (21, 16)]
        for model, layers, heads in ((_ernie(), 3, 2), (_ernie_moe(), 4, 4)):
            keys, values = capture_content_cache(model, docs, stride=2, dtype="float32")
            seq_total = len(range(0, 21, 2)) + len(range(0, 16, 2))
            self.assertEqual(tuple(keys.shape), (layers, 1, heads, seq_total, HEAD_DIM))
            self.assertEqual(tuple(values.shape), tuple(keys.shape))
            legacy, pre = _cache_and_preroped(model, torch.tensor([docs[0]]))
            n0 = len(range(0, 21, 2))
            for li in range(layers):  # content keys == the pre-RoPE keys (ERNIE: no k_norm); values untouched
                torch.testing.assert_close(keys[li, :, :, :n0], pre[li][:, :, ::2], rtol=0, atol=1e-5)
                self.assertTrue(torch.equal(values[li, :, :, :n0], legacy[li][1][:, :, ::2]))


def _captures(ls: int, lt: int, hs: int, ht: int, seq: int = 1600, dim: int = HEAD_DIM):
    """Synthetic KV-like captures (shared latent factors, per-feature means, noise), different head counts."""
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(1, seq, 24, generator=g)

    def mk(layers: int, heads: int, seed: int):
        gg = torch.Generator().manual_seed(seed)
        w = torch.randn(layers, heads, 24, dim, generator=gg)
        mu = 3 * torch.randn(layers, 1, heads, 1, dim, generator=gg)
        x = torch.einsum("bsr,lhrd->lbhsd", lat, w) + mu + 0.5 * torch.randn(layers, 1, heads, seq, dim, generator=gg)
        return x.to(torch.bfloat16)

    return mk(ls, hs, 1), mk(ls, hs, 2), mk(lt, ht, 3), mk(lt, ht, 4)


def _rel(a, b) -> float:
    return float((a.double() - b.double()).norm() / max(float(b.double().norm()), 1e-12))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class HeadMismatchBaseFitTest(unittest.TestCase):
    def test_relative_depth_base_full_vs_moments_2_to_4(self) -> None:
        from kvt.distill import fit_relative_depth_base
        from kvt.layer_selection import relative_depth_scores
        from kvt.suffstats import accumulate_kv_moments

        sk, sv, tk, tv = _captures(5, 7, 2, 4)
        ak, av = accumulate_kv_moments(sk, sv, tk, tv, device="cpu", chunk_rows=500)
        self.assertEqual((ak.source_kv_heads, ak.target_kv_heads), (2, 4))
        with self.assertRaises(ValueError):
            _ = ak.kv_heads  # no single head count when they differ
        rd = relative_depth_scores(5, 7)
        for center in (False, True):
            full = fit_relative_depth_base(sk, sv, tk, tv, layer_scores=rd, k=2, ridge_lambda=0.01,
                                           standardize=False, center=center, **IDS)
            mom = fit_relative_depth_base(None, None, None, None, layer_scores=rd, k=2, ridge_lambda=0.01,
                                          standardize=False, center=center, moments=(ak, av), **IDS)
            for art in (full, mom):
                self.assertEqual((art.source_kv_heads, art.head_dim), (2, HEAD_DIM))
                for lm in art.layer_maps:
                    self.assertEqual((len(lm.key_maps), len(lm.value_maps)), (4, 4))
                    self.assertEqual(tuple(lm.key_maps[0].weights.shape), (2 * 2 * HEAD_DIM, HEAD_DIM))
            worst = 0.0
            for la, lb in zip(mom.layer_maps, full.layer_maps, strict=True):
                self.assertEqual(la.source_layers, lb.source_layers)
                for ha, hb in zip(la.key_maps + la.value_maps, lb.key_maps + lb.value_maps, strict=True):
                    worst = max(worst, _rel(ha.weights, hb.weights))
                    if center:
                        worst = max(worst, _rel(ha.x_mean, hb.x_mean), _rel(ha.y_mean, hb.y_mean))
                    else:
                        self.assertEqual(float(ha.x_mean.abs().max()), 0.0)
            self.assertLess(worst, 2e-4, center)

    def test_head_dim_mismatch_refused(self) -> None:
        from kvt.distill import fit_relative_depth_base
        from kvt.layer_selection import relative_depth_scores

        sk, sv, _tk, _tv = _captures(3, 3, 2, 4, seq=200)
        tk = torch.randn(3, 1, 4, 200, 2 * HEAD_DIM)
        with self.assertRaisesRegex(ValueError, "head_dim"):
            fit_relative_depth_base(sk, sv, tk, tk, layer_scores=relative_depth_scores(3, 3), k=1, ridge_lambda=0.01,
                                    standardize=False, center=False, **IDS)

    def test_artifact_save_load_2_to_4(self) -> None:
        from kvt.mapper import load_mapper_artifact, save_mapper_artifact

        art = _random_artifact(3, 4, 2, 4, nu=2, seed=5, centered=False)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.safetensors"
            save_mapper_artifact(art, path)
            back = load_mapper_artifact(path)
        self.assertEqual(back.digest(), art.digest())
        self.assertEqual(back.source_kv_heads, 2)
        self.assertEqual([lm.kv_heads for lm in back.layer_maps], [4] * 4)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class DocObjectiveErnieTest(unittest.TestCase):
    def test_forward_backward_ernie_to_moe(self) -> None:
        from kvt.calibration import capture_content_cache
        from kvt.distill import DistillConfig, DocObjective, fit_relative_depth_base, init_trainable
        from kvt.layer_selection import relative_depth_scores

        src, tgt = _ernie(3, seed=1), _ernie_moe(4, seed=2)
        g = torch.Generator().manual_seed(6)
        base_docs = [torch.randint(0, VOCAB, (64,), generator=g).tolist() for _ in range(4)]
        sk, sv = capture_content_cache(src, base_docs, stride=1, dtype="float32")
        tk, tv = capture_content_cache(tgt, base_docs, stride=1, dtype="float32")
        base = fit_relative_depth_base(sk, sv, tk, tv, layer_scores=relative_depth_scores(3, 4), k=2,
                                       ridge_lambda=0.01, standardize=False, center=False, **IDS)
        self.assertEqual(base.source_kv_heads, 2)
        cfg = DistillConfig(distill_rank=4, continuation_len=8)
        dev = torch.device("cpu")
        params, coefs, lora, means = init_trainable(base, cfg, dev)
        with torch.no_grad():  # B starts at 0 (=> dL/dA = 0); randomise so every factor gets a real gradient
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=dev, rt_dtype=torch.float32)
        docs = [torch.randint(0, VOCAB, (40,), generator=g).tolist() for _ in range(2)]
        for p in params:
            p.grad = None
        for di, doc in enumerate(docs):
            loss = obj.loss(doc, di) / len(docs)
            self.assertTrue(bool(torch.isfinite(loss.detach())))
            self.assertGreater(float(loss.detach()), 0.0)
            loss.backward()
        for p in params:
            self.assertIsNotNone(p.grad)
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(float(p.grad.abs().max()), 0.0)
        # mapped cache has the TARGET's head count
        from kvt.mapper import CacheLayer

        pos = torch.arange(10)
        layers = [CacheLayer(keys=torch.randn(1, 2, 10, HEAD_DIM), values=torch.randn(1, 2, 10, HEAD_DIM))
                  for _ in range(3)]
        with torch.no_grad():
            k, v = obj.map_layer(obj.ordered[0], layers, pos)
        self.assertEqual((tuple(k.shape), tuple(v.shape)), ((1, 4, 10, HEAD_DIM),) * 2)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class BridgeAndFusedTest(unittest.TestCase):
    def test_identity_bridge_reproduces_native(self) -> None:
        from kvt.arm import bridged_prefix_cache, run_native, run_on_prefix
        from kvt.map_fused import clear_fused_cache
        from kvt.modeling import QwenRotaryAdapter

        model = _ernie(3, seed=7)
        rope = QwenRotaryAdapter(model)
        art = _identity_artifact(3, 2, HEAD_DIM)
        prompt = torch.randint(0, VOCAB, (1, 30), generator=torch.Generator().manual_seed(8))
        native = run_native(model, prompt).logits
        for fused in ("0", "1"):
            clear_fused_cache()
            with mock.patch.dict(os.environ, {"KVT_MAP_FUSED": fused}):
                cache = bridged_prefix_cache(model, model, art, prompt[:, :24], bridge="mapped", source_rope=rope,
                                             target_rope=rope)
                out = run_on_prefix(model, prompt[:, 24:], cache).logits
            lp, lq = torch.log_softmax(native.float(), -1), torch.log_softmax(out.float(), -1)
            kl = float((lp.exp() * (lp - lq)).sum())
            self.assertLess(abs(kl), 1e-8, fused)
            torch.testing.assert_close(out, native, rtol=0, atol=1e-4)
        clear_fused_cache()

    def test_fused_equals_per_head_2_to_4(self) -> None:
        from kvt.map_fused import map_source_cache_to_target_cache_fused, pack_fused_mapper
        from kvt.mapper import CacheLayer, map_source_cache_to_target_cache
        from kvt.modeling import QwenRotaryAdapter

        srope, trope = QwenRotaryAdapter(_ernie(3)), QwenRotaryAdapter(_ernie_moe(4))
        g = torch.Generator().manual_seed(9)
        T = 20
        layers = tuple(CacheLayer(keys=torch.randn(1, 2, T, HEAD_DIM, generator=g),
                                  values=torch.randn(1, 2, T, HEAD_DIM, generator=g)) for _ in range(3))
        pos = torch.arange(T)
        for nu, centered in ((2, False), (2, True), (None, False)):
            art = _random_artifact(3, 4, 2, 4, nu=nu, seed=10, centered=centered)
            ref = map_source_cache_to_target_cache(layers, art, positions=pos, source_rope=srope, target_rope=trope)
            packed = pack_fused_mapper(art, device="cpu", dtype=torch.float32)
            self.assertEqual(packed.mode, "shared" if nu is None else "gather")
            self.assertEqual((packed.source_kv_heads, packed.target_kv_heads), (2, 4))
            out = map_source_cache_to_target_cache_fused(layers, packed, positions=pos, source_rope=srope,
                                                         target_rope=trope)
            self.assertEqual(len(out), len(ref))
            for a, b in zip(out, ref, strict=True):
                self.assertEqual(tuple(a.keys.shape), (1, 4, T, HEAD_DIM))
                torch.testing.assert_close(a.keys, b.keys, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(a.values, b.values, rtol=1e-5, atol=1e-5)


class RegistryTest(unittest.TestCase):
    def test_ernie_pins_and_names(self) -> None:
        from kvt.registry import model_size_b, resolve, split_pair

        a, b = resolve("ernie-0.3B"), resolve("ernie-21B")
        self.assertEqual((a.expected_layers, a.expected_kv_heads, a.expected_head_dim), (18, 2, 128))
        self.assertEqual((b.expected_layers, b.expected_kv_heads, b.expected_head_dim), (28, 4, 128))
        self.assertEqual(split_pair("ernie-0.3B-ernie-21B"), ("ernie-0.3B", "ernie-21B"))
        self.assertEqual(split_pair("1.7B-8B"), ("1.7B", "8B"))
        self.assertEqual([model_size_b(n) for n in ("1.7B", "ernie-0.3B", "ernie-21B")], [1.7, 0.3, 21.0])

    @unittest.skipUnless(HAVE_TORCH, "torch required")
    def test_real_configs_match_pins(self) -> None:
        """The pinned configs (tokenizer/config-only HF cache, if present) satisfy the registry's expected shape."""
        from kvt.modeling import assert_expected_shape, infer_model_shape
        from kvt.registry import resolve

        try:
            from transformers import AutoConfig

            for name in ("ernie-0.3B", "ernie-21B"):
                spec = resolve(name)
                cfg = AutoConfig.from_pretrained(spec.model_id, revision=spec.revision, local_files_only=True)
                assert_expected_shape(spec, infer_model_shape(cfg))
        except OSError:
            self.skipTest("ERNIE configs not in the local HF cache")


if __name__ == "__main__":
    unittest.main()
