"""CPU exactness tests for ridge_distill (kvt.distill) -- no model required.

Mirrors tests/kvt/test_moment_match.py and tests/kvt/test_attn_calib.py: pure-tensor property
checks plus an artifact round-trip. The model-driven distill_artifact is exercised by the GPU smoke
(`kvt learn --map-method ridge_distill --distill-config distill-smoke`), not here.
"""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

REPO = Path(__file__).resolve().parents[2]


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestSplitter(unittest.TestCase):
    def test_split_lengths_and_index(self) -> None:
        from kvt.calibration import split_prefix_continuation

        doc = list(range(100))
        prefix, cont, split = split_prefix_continuation(doc, 16)
        self.assertEqual(split, 84)
        self.assertEqual(len(prefix), 84)
        self.assertEqual(len(cont), 16)
        self.assertEqual(prefix + cont, doc)

    def test_rejects_out_of_range(self) -> None:
        from kvt.calibration import split_prefix_continuation

        with self.assertRaises(ValueError):
            split_prefix_continuation(list(range(10)), 10)
        with self.assertRaises(ValueError):
            split_prefix_continuation(list(range(10)), 0)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestAffineRoundTrip(unittest.TestCase):
    """reconstruct -> reslice is bit-exact when coef/y_mean are unchanged (the step -1 path)."""

    def _head_maps(self, in_features: int, n_kv: int, head_dim: int):
        from kvt.mapper import LinearHeadMap

        torch.manual_seed(0)
        shared_x = torch.randn(in_features, dtype=torch.float64)
        maps = []
        for head in range(n_kv):
            maps.append(LinearHeadMap(
                weights=torch.randn(in_features, head_dim, dtype=torch.float64),
                x_mean=shared_x,
                y_mean=torch.randn(head_dim, dtype=torch.float64),
                source_layers=(0, 1),
                target_layer=3,
                target_head=head,
                kind="key",
            ))
        return tuple(maps)

    def test_reconstruct_reslice_identity(self) -> None:
        from kvt.distill import reconstruct_layer_affine, reslice_layer_affine

        in_features, n_kv, head_dim = 6, 4, 5
        maps = self._head_maps(in_features, n_kv, head_dim)
        x_mean, coef, y_mean = reconstruct_layer_affine(maps)
        self.assertEqual(tuple(coef.shape), (in_features, n_kv * head_dim))
        self.assertEqual(tuple(y_mean.shape), (n_kv * head_dim,))
        resliced = reslice_layer_affine(maps, coef, y_mean, head_dim)
        for original, new in zip(maps, resliced, strict=True):
            self.assertTrue(torch.allclose(torch.as_tensor(original.weights), torch.as_tensor(new.weights)))
            self.assertTrue(torch.allclose(torch.as_tensor(original.y_mean), torch.as_tensor(new.y_mean)))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTokenEmbeddingResidual(unittest.TestCase):
    def _artifact(self, down=None):
        from kvt.mapper import EmbeddingResidual, LinearHeadMap, TargetLayerMap, TransferMapArtifact

        down = torch.zeros(2, 2) if down is None else down
        head = LinearHeadMap(weights=torch.tensor([[1.0, 0.0], [0.0, 1.0]]), x_mean=torch.zeros(2),
                             y_mean=torch.zeros(2), source_layers=(0,), target_layer=0, target_head=0, kind="key")
        value = LinearHeadMap(weights=head.weights.clone(), x_mean=head.x_mean.clone(), y_mean=head.y_mean.clone(),
                              source_layers=(0,), target_layer=0, target_head=0, kind="value")
        residual = EmbeddingResidual(cache_up=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                                     embed_up=torch.tensor([[2.0, 0.0], [0.0, 3.0], [1.0, -1.0]]), down=down)
        layer = TargetLayerMap(target_layer=0, source_layers=(0,), key_maps=(head,), value_maps=(value,),
                               key_embedding=residual, value_embedding=residual)
        return TransferMapArtifact("source", "rev", "target", "rev", (layer,), source_kv_heads=1, head_dim=2)

    def test_zero_down_starts_exactly_at_base(self) -> None:
        from kvt.mapper import CacheLayer, map_source_cache_to_target_cache

        cache = (CacheLayer(keys=torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]),
                            values=torch.tensor([[[[5.0, 6.0], [7.0, 8.0]]]])),)
        embeddings = torch.randn(1, 2, 3)
        mapped = map_source_cache_to_target_cache(cache, self._artifact(), source_embeddings=embeddings)
        self.assertTrue(torch.equal(mapped[0].keys, cache[0].keys))
        self.assertTrue(torch.equal(mapped[0].values, cache[0].values))

    def test_public_mapper_requires_and_consumes_embeddings(self) -> None:
        from kvt.mapper import CacheLayer, map_source_cache_to_target_cache

        cache = (CacheLayer(keys=torch.tensor([[[[1.0, 2.0]]]]), values=torch.tensor([[[[3.0, 4.0]]]])),)
        artifact = self._artifact(torch.eye(2))
        with self.assertRaisesRegex(ValueError, "source_embeddings"):
            map_source_cache_to_target_cache(cache, artifact)
        embeddings = torch.tensor([[[1.0, 2.0, 3.0]]])
        mapped = map_source_cache_to_target_cache(cache, artifact, source_embeddings=embeddings)
        # key base [1,2] + cache latent [1,2] + embedding latent [5,3]
        self.assertTrue(torch.equal(mapped[0].keys, torch.tensor([[[[7.0, 7.0]]]])))
        self.assertTrue(torch.equal(mapped[0].values, torch.tensor([[[[11.0, 11.0]]]])))

    def test_artifact_round_trip_and_digest(self) -> None:
        import importlib.util
        import tempfile

        from kvt.mapper import load_mapper_artifact, save_mapper_artifact

        if importlib.util.find_spec("safetensors") is None:
            self.skipTest("safetensors required")
        artifact = self._artifact(torch.eye(2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mapper.safetensors"
            save_mapper_artifact(artifact, path)
            loaded = load_mapper_artifact(path)
        self.assertEqual(loaded.digest(), artifact.digest())
        self.assertTrue(loaded.has_embedding_residual)
        self.assertTrue(torch.equal(loaded.layer_maps[0].key_embedding.embed_up,
                                    artifact.layer_maps[0].key_embedding.embed_up))

    def test_trainable_branch_shapes_and_zero_B(self) -> None:
        from kvt.distill import DistillConfig, init_trainable

        cfg = DistillConfig(distill_rank=2, token_embedding_conditioning=True)
        params, _coefs, lora, _means = init_trainable(self._artifact(), cfg, torch.device("cpu"), embed_dim=3)
        cache_up, embed_up, down = lora[(0, "key")]
        self.assertEqual(tuple(cache_up.shape), (2, 2))
        self.assertEqual(tuple(embed_up.shape), (3, 2))
        self.assertTrue(torch.count_nonzero(down) == 0)
        self.assertTrue(any(parameter is embed_up for parameter in params))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestForwardKL(unittest.TestCase):
    def test_full_kl_zero_when_identical(self) -> None:
        from kvt.distill import full_forward_kl

        torch.manual_seed(1)
        logits = torch.randn(8, 50)
        self.assertAlmostEqual(float(full_forward_kl(logits, logits)), 0.0, places=5)

    def test_topk_floor_is_minus_log_retained_mass(self) -> None:
        """With student == teacher logits, top-k forward-KL equals -mean(log Z), where Z is the
        retained top-k probability mass (a teacher-constant offset that does not affect gradients
        or step-to-step checkpoint comparisons)."""
        from kvt.distill import topk_forward_kl

        torch.manual_seed(1)
        logits = torch.randn(8, 50)
        prob = torch.softmax(logits, dim=-1)
        raw_p, top_i = torch.topk(prob, 10, dim=-1)
        retained = raw_p.sum(-1)                       # Z per position
        top_p = raw_p / retained.unsqueeze(-1)         # renormalised teacher over top-k
        expected_floor = float((-torch.log(retained)).mean())
        self.assertAlmostEqual(float(topk_forward_kl(top_i, top_p, logits)), expected_floor, places=4)

    def test_positive_when_different(self) -> None:
        from kvt.distill import full_forward_kl

        torch.manual_seed(2)
        teacher = torch.randn(8, 50)
        student = torch.randn(8, 50)
        self.assertGreater(float(full_forward_kl(teacher, student)), 0.0)

    def test_topk_descent(self) -> None:
        """A trainable logit vector pushed toward a teacher by top-k forward-KL converges."""
        from kvt.distill import topk_forward_kl

        torch.manual_seed(3)
        teacher_logits = torch.randn(4, 40)
        prob = torch.softmax(teacher_logits, dim=-1)
        top_p, top_i = torch.topk(prob, 12, dim=-1)
        top_p = top_p / top_p.sum(-1, keepdim=True)
        student = torch.zeros(4, 40, requires_grad=True)
        opt = torch.optim.Adam([student], lr=0.2)
        first = None
        for _ in range(200):
            opt.zero_grad()
            loss = topk_forward_kl(top_i, top_p, student)
            loss.backward()
            opt.step()
            if first is None:
                first = float(loss.detach())
        self.assertLess(float(loss.detach()), 0.5 * first)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestFineWebGuard(unittest.TestCase):
    def test_rejects_non_fineweb_calibration(self) -> None:
        """ridge_distill must refuse an eval-adjacent (non-FineWeb) calibration before loading models."""
        from dataclasses import replace

        from kvt.calibration import FINEWEB_1K
        from kvt.learn import _learn_ridge_distill
        from kvt.registry import WIKITEXT

        non_fineweb = replace(FINEWEB_1K, dataset=WIKITEXT)
        with self.assertRaises(ValueError) as ctx:
            _learn_ridge_distill(
                "1.7B", "4B", spec=non_fineweb, ridge_lambda=0.01, standardize=False, reuse=False,
                device="cpu", dtype="float32", fit_device=None, calibrate=True, distill_config=None,
            )
        self.assertIn("FineWeb", str(ctx.exception))

    def test_accepts_fineweb_preset(self) -> None:
        """A fineweb-* preset passes the guard (fails later only for lack of a GPU/model, not the guard)."""
        from kvt.calibration import CALIBRATIONS, FINEWEB

        for name in ("fineweb-1k", "fineweb-4x", "fineweb-chat-16x"):
            self.assertEqual(CALIBRATIONS[name].dataset.dataset_id, FINEWEB.dataset_id)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRelativeDepth(unittest.TestCase):
    def test_identity_for_shape_preserving(self) -> None:
        """S == T, nu=1 -> each target layer reads its own-index source layer."""
        from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

        scores = relative_depth_scores(28, 28)
        for t in range(28):
            self.assertEqual(select_top_k_source_layers(scores, target_layer=t, k=1), (t,))

    def test_band_centered_on_relative_depth(self) -> None:
        """Cross-layer 28->36, nu=2 -> the 2 source layers nearest c(t)=t*27/35."""
        from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

        scores = relative_depth_scores(28, 36)
        self.assertEqual(set(select_top_k_source_layers(scores, target_layer=0, k=2)), {0, 1})
        self.assertEqual(set(select_top_k_source_layers(scores, target_layer=35, k=2)), {26, 27})
        center = 18 * 27 / 35  # ~13.89 -> nearest two are 14 and 13
        picked = set(select_top_k_source_layers(scores, target_layer=18, k=2))
        self.assertTrue(picked <= {13, 14, 15} and len(picked) == 2)
        self.assertIn(round(center), picked)

    def test_band_is_contiguous(self) -> None:
        from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

        scores = relative_depth_scores(28, 36)
        for t in range(36):
            band = sorted(select_top_k_source_layers(scores, target_layer=t, k=3))
            self.assertEqual(band, list(range(band[0], band[0] + 3)))  # 3 consecutive source layers


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestCenteringToggle(unittest.TestCase):
    def test_uncentered_is_pure_linear_no_bias(self) -> None:
        """center=False -> zero means, and predict() is exactly x @ coef (no intercept)."""
        from kvt.ridge import fit_centered_ridge

        torch.manual_seed(0)
        x = torch.randn(200, 6, dtype=torch.float64) + 3.0  # off-origin, so centering would matter
        w_true = torch.randn(6, 4, dtype=torch.float64)
        y = x @ w_true + 0.5  # true affine with a bias
        m = fit_centered_ridge(x, y, regularization=0.0, center=False)
        self.assertTrue(torch.allclose(m.x_mean, torch.zeros_like(m.x_mean)))
        self.assertTrue(torch.allclose(m.y_mean, torch.zeros_like(m.y_mean)))
        self.assertTrue(torch.allclose(m.predict(x), x @ m.coef, atol=1e-8))

    def test_centered_recovers_affine_better(self) -> None:
        """On data with a nonzero intercept, the centered fit reconstructs y far better."""
        from kvt.ridge import fit_centered_ridge

        torch.manual_seed(1)
        x = torch.randn(200, 6, dtype=torch.float64) + 3.0
        y = x @ torch.randn(6, 4, dtype=torch.float64) + 0.5
        c = fit_centered_ridge(x, y, regularization=0.0, center=True)
        u = fit_centered_ridge(x, y, regularization=0.0, center=False)
        self.assertLess(float((c.predict(x) - y).pow(2).mean()),
                        float((u.predict(x) - y).pow(2).mean()))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestConfig(unittest.TestCase):
    def test_resolve_variants(self) -> None:
        from kvt.distill import DistillConfig

        self.assertEqual(DistillConfig.resolve(None).steps, 400)
        self.assertEqual(DistillConfig.resolve(None).distill_docs, 200)
        self.assertEqual(DistillConfig.resolve(None).distill_rank, 16)  # low-rank residual default
        self.assertEqual(DistillConfig.resolve(None).continuation_len, 128)
        self.assertFalse(DistillConfig.resolve(None).center_ridge)  # paper-faithful no-bias map
        self.assertEqual(DistillConfig.resolve({"distill_rank": 8}).distill_rank, 8)
        self.assertEqual(DistillConfig.resolve("distill-smoke").steps, 20)
        self.assertEqual(DistillConfig.resolve({"steps": 7, "center_ridge": True}).steps, 7)
        self.assertTrue(DistillConfig.resolve({"center_ridge": True}).center_ridge)
        with self.assertRaises(ValueError):
            DistillConfig.resolve("nope")


if __name__ == "__main__":
    unittest.main()


class TestPerLayerCapture(unittest.TestCase):
    """New-method losses: with the student's prefix cache EXACTLY the native one, every per-layer term is ~0;
    with a perturbed cache they are positive; shapes of teacher/student captures match."""

    def _model(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
        cfg._attn_implementation = "sdpa"
        return Qwen3ForCausalLM(cfg).eval()

    def _losses(self, perturb: float, **w):
        import torch
        from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
        from kvt.distill import DistillConfig, PerLayerCapture

        model = self._model()
        cfg = DistillConfig(**w)
        plc = PerLayerCapture(model, cfg, torch.device("cpu"))
        ids = torch.randint(0, 97, (1, 40))
        split, m = 32, 8
        with torch.no_grad():
            pre = model(input_ids=ids[:, :split], use_cache=True)
            legacy = [(k + perturb * torch.randn_like(k), v + perturb * torch.randn_like(v))
                      for k, v in to_legacy_cache(pre.past_key_values)]
            pos = torch.arange(split, split + m)
            plc.start(slice(0, m))
            model(input_ids=ids[:, split:], past_key_values=create_dynamic_cache(legacy), cache_position=pos,
                  position_ids=pos.unsqueeze(0), use_cache=True)
            sc = plc.stop()
            plc.start(slice(split, split + m))
            model(input_ids=ids, use_cache=False)
            tc = plc.stop()
        for key in ("ao", "aw", "hs"):
            for i in sc[key]:
                self.assertEqual(tuple(sc[key][i].shape), tuple(tc[key][i].shape))
        plc.remove()
        return float(plc.loss(tc, sc)), plc.layers

    def test_zero_when_cache_is_native(self) -> None:
        for w in ({"loss_attn_out": 1.0}, {"loss_hidden": 1.0}, {"loss_attn_map": 1.0}):
            loss, _ = self._losses(0.0, **w)
            self.assertLess(loss, 1e-4, w)

    def test_positive_when_cache_perturbed(self) -> None:
        for w in ({"loss_attn_out": 1.0}, {"loss_hidden": 1.0}, {"loss_attn_map": 1.0}):
            loss, _ = self._losses(0.5, **w)
            self.assertGreater(loss, 1e-3, w)

    def test_every_n_layers_includes_last(self) -> None:
        _, layers = self._losses(0.0, loss_attn_out=1.0, loss_every=3)
        self.assertEqual(layers, [2, 3])
