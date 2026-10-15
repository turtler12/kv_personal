"""CPU tests for the 1016 manifold arms (kvt/distill.py): on-policy rollout distillation, the
moment (manifold) penalty, the Recolor stage-1 base option, and the Muon optimizer.

Tiny random Qwen3 models (fp32, CPU) as in tests/kvt/test_distill_memory.py; pure-tensor reference
computations for the sampler, Newton-Schulz, and the moment penalty."""

from __future__ import annotations

import unittest

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

N_KV, HEAD_DIM, VOCAB = 2, 16, 97


def _model(layers: int, seed: int, hidden: int):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=N_KV, head_dim=HEAD_DIM,
                      max_position_embeddings=256, tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _base(n_src: int, n_tgt: int, k: int, seed: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(seed)
    in_f = k * N_KV * HEAD_DIM
    layer_maps = []
    for t in range(n_tgt):
        lo = min(n_src - k, (t * n_src) // n_tgt)
        src = tuple(range(lo, lo + k))
        maps = {}
        for kind in ("key", "value"):
            x_mean = 0.1 * torch.randn(in_f, generator=g)
            maps[kind] = tuple(LinearHeadMap(
                weights=torch.randn(len(src) * N_KV * HEAD_DIM, HEAD_DIM, generator=g) / in_f ** 0.5,
                x_mean=x_mean, y_mean=0.1 * torch.randn(HEAD_DIM, generator=g),
                source_layers=src, target_layer=t, target_head=h, kind=kind) for h in range(N_KV))
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=src,
                                         key_maps=maps["key"], value_maps=maps["value"]))
    return TransferMapArtifact(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r",
                               layer_maps=tuple(layer_maps), source_kv_heads=N_KV, head_dim=HEAD_DIM)


def _objective(cfg_kwargs: dict, seed: int = 0):
    """(objective, params, source, target) with tiny models and a random rank-4 base."""
    from kvt.distill import DistillConfig, DocObjective, init_trainable

    cfg = DistillConfig(**{"teacher_topk": None, "distill_rank": 4, "continuation_len": 8, **cfg_kwargs})
    source, target = _model(3, 10 + seed, 64), _model(5, 20 + seed, 64)
    base = _base(3, 5, 2, 30 + seed)
    dev = torch.device("cpu")
    params, coefs, lora, means = init_trainable(base, cfg, dev)
    obj = DocObjective(source, target, base, cfg, coefs=coefs, lora=lora, means=means,
                       teacher=None, plc=None, train_dev=dev, rt_dtype=torch.float32)
    obj.teacher_memo_budget = 0  # determinism across variants in these tests
    return obj, params


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestSampleNextToken(unittest.TestCase):
    def test_topk_restricts_support(self) -> None:
        from kvt.distill import sample_next_token

        torch.manual_seed(0)
        logits = torch.randn(50)
        top5 = set(torch.topk(logits, 5).indices.tolist())
        g = torch.Generator().manual_seed(1)
        for _ in range(200):
            tok = sample_next_token(logits, temperature=1.0, top_p=1.0, top_k=5, generator=g)
            self.assertIn(tok, top5)

    def test_topp_keeps_nucleus_with_crossing_token(self) -> None:
        from kvt.distill import sample_next_token

        # probs 0.5, 0.3, 0.2 -> top_p=0.6: cumulative-before 0, 0.5, 0.8 => keep tokens 0 and 1 (crossing)
        logits = torch.log(torch.tensor([0.5, 0.3, 0.2]))
        g = torch.Generator().manual_seed(2)
        seen = {sample_next_token(logits, temperature=1.0, top_p=0.6, top_k=0, generator=g) for _ in range(300)}
        self.assertEqual(seen, {0, 1})

    def test_low_temperature_is_near_greedy(self) -> None:
        from kvt.distill import sample_next_token

        torch.manual_seed(3)
        logits = torch.randn(40)
        g = torch.Generator().manual_seed(4)
        for _ in range(50):
            self.assertEqual(sample_next_token(logits, temperature=1e-4, top_p=1.0, top_k=0, generator=g),
                             int(logits.argmax()))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestNewtonSchulz(unittest.TestCase):
    def test_orthogonalizes_tall_and_wide(self) -> None:
        """Muon's quintic Newton-Schulz drives every singular value into a band around 1 (NOT exact
        orthogonality -- the published coefficients trade exactness for speed); the singular
        VECTORS are those of the input (same polar orientation)."""
        from kvt.distill import newton_schulz_orthogonalize

        torch.manual_seed(5)
        for shape in ((24, 6), (6, 24), (16, 16)):
            g = torch.randn(*shape)
            o = newton_schulz_orthogonalize(g, steps=10)
            self.assertEqual(tuple(o.shape), shape)
            sv = torch.linalg.svdvals(o.float())
            self.assertGreater(float(sv.min()), 0.6)
            self.assertLess(float(sv.max()), 1.4)
            # orientation: positive alignment with the exact polar factor UV^T
            u, _s, vh = torch.linalg.svd(g.float(), full_matrices=False)
            polar = u @ vh
            cos = (o * polar).sum() / (o.norm() * polar.norm())
            self.assertGreater(float(cos), 0.95)

    def test_rejects_non_2d(self) -> None:
        from kvt.distill import newton_schulz_orthogonalize

        with self.assertRaises(ValueError):
            newton_schulz_orthogonalize(torch.randn(3))

    def test_muon_descends_and_adamw_default_unchanged(self) -> None:
        from kvt.distill import DistillConfig, make_optimizer

        cfg = DistillConfig(optimizer="adamw")
        p = torch.zeros(4, 4, requires_grad=True)
        self.assertIsInstance(make_optimizer([p], cfg), torch.optim.AdamW)

        torch.manual_seed(6)
        target = torch.randn(8, 4)
        w = torch.zeros(8, 4, requires_grad=True)
        opt = make_optimizer([w], DistillConfig(optimizer="muon", lr=0.05))
        first = None
        for _ in range(60):
            opt.zero_grad()
            loss = ((w - target) ** 2).mean()
            loss.backward()
            opt.step()
            if first is None:
                first = float(loss)
        self.assertLess(float(loss), 0.2 * first)

    def test_muon_mixed_params_grouped(self) -> None:
        from kvt.distill import DistillConfig, make_optimizer

        a = torch.zeros(4, 4, requires_grad=True)
        b = torch.zeros(4, requires_grad=True)
        opt = make_optimizer([a, b], DistillConfig(optimizer="muon"))
        groups = opt.param_groups
        self.assertEqual(sum(len(g["params"]) for g in groups), 2)
        a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
        opt.step()  # both get updated
        self.assertTrue((a != 0).any() and (b != 0).any())
        opt.zero_grad()
        self.assertTrue(a.grad is None or not a.grad.any())


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestOnPolicy(unittest.TestCase):
    def test_rollout_trains_with_finite_grads_and_sampled_tokens(self) -> None:
        obj, params = _objective({"onpolicy_frac": 1.0, "onpolicy_temperature": 0.6,
                                  "onpolicy_top_p": 0.95, "onpolicy_top_k": 20})
        torch.manual_seed(7)
        doc = torch.randint(0, VOCAB, (40,)).tolist()
        loss = obj.loss(doc, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(obj.onpolicy_docs, 1)
        loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_rollout_first_token_is_gold_and_length_matches(self) -> None:
        obj, _ = _objective({"onpolicy_frac": 1.0})
        torch.manual_seed(8)
        doc = torch.randint(0, VOCAB, (40,)).tolist()
        split = len(doc) - obj.cont_len
        src = obj.source_layers(doc[:split])
        with torch.no_grad():
            mapped = obj.map_cache(src, torch.arange(split))
        tokens = obj._rollout([(k, v) for k, v in mapped], doc[split], split, obj.cont_len)
        self.assertEqual(len(tokens), obj.cont_len)
        self.assertEqual(tokens[0], doc[split])

    def test_heldout_pure_kl_identical_to_teacher_forced_arm(self) -> None:
        """Checkpoint selection (pure_kl, no grad) must be byte-identical math with and without the knob."""
        torch.manual_seed(9)
        doc = torch.randint(0, VOCAB, (40,)).tolist()
        obj_a, _ = _objective({"onpolicy_frac": 0.0})
        obj_b, _ = _objective({"onpolicy_frac": 1.0})
        with torch.no_grad():
            kl_a = float(obj_a.loss(doc, 0, pure_kl=True))
            kl_b = float(obj_b.loss(doc, 0, pure_kl=True))
        self.assertAlmostEqual(kl_a, kl_b, places=6)
        self.assertEqual(obj_b.onpolicy_docs, 0)  # never samples on the held-out path


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestMomentPenalty(unittest.TestCase):
    def test_penalty_matches_reference(self) -> None:
        """_moment_penalty == sum over layers/kinds of ||dmu||^2/d + ||dvar||^2/d on random stats."""
        obj, _ = _objective({"moment_weight": 0.01})
        torch.manual_seed(10)
        d = N_KV * HEAD_DIM
        mapped, native, expected = [], [], 0.0
        for _ in range(3):
            row_m = tuple(torch.randn(d) for _ in range(4))
            row_n = tuple(torch.randn(d) for _ in range(4))
            mapped.append(row_m)
            native.append(row_n)
            for m_, n_ in zip(row_m, row_n, strict=True):
                expected += float(((m_ - n_) ** 2).sum()) / d
        self.assertAlmostEqual(float(obj._moment_penalty(mapped, native)), expected, places=4)

    def test_stats_match_direct_computation(self) -> None:
        """_mapped_stats / _native_stats = per-layer mean/var over positions of the flattened K and V."""
        obj, _ = _objective({"moment_weight": 0.01})
        torch.manual_seed(11)
        key, value = torch.randn(1, N_KV, 12, HEAD_DIM), torch.randn(1, N_KV, 12, HEAD_DIM)
        (mk, vk, mv, vv), = obj._mapped_stats([(key, value)])
        ref_k = key[0].permute(1, 0, 2).reshape(12, -1)
        self.assertTrue(torch.allclose(mk, ref_k.mean(0), atol=1e-6))
        self.assertTrue(torch.allclose(vk, ref_k.var(0, unbiased=False), atol=1e-6))
        ref_v = value[0].permute(1, 0, 2).reshape(12, -1)
        self.assertTrue(torch.allclose(mv, ref_v.mean(0), atol=1e-6))
        self.assertTrue(torch.allclose(vv, ref_v.var(0, unbiased=False), atol=1e-6))

    def test_native_stats_from_model_cache(self) -> None:
        """_native_moment_stats equals stats computed from an independent native prefill, and is memoised."""
        obj, _ = _objective({"moment_weight": 0.01})
        torch.manual_seed(12)
        doc = torch.randint(0, VOCAB, (24,)).tolist()
        split = len(doc) - obj.cont_len
        stats = obj._native_moment_stats(doc, 0, split)
        self.assertEqual(len(stats), 5)  # target layers
        from kvt.cache_adapter import to_legacy_cache

        with torch.no_grad():
            out = obj.target_model(input_ids=torch.tensor([doc[:split]]), use_cache=True)
        legacy = to_legacy_cache(out.past_key_values)
        k0 = legacy[0][0][0, :, :split].permute(1, 0, 2).reshape(split, -1).float()
        self.assertTrue(torch.allclose(stats[0][0], k0.mean(0), atol=1e-5))
        self.assertTrue(torch.allclose(stats[0][1], k0.var(0, unbiased=False), atol=1e-5))
        self.assertIs(obj._native_moment_stats(doc, 0, split), stats)  # memo hit

    def test_training_loss_adds_weighted_penalty_with_finite_grads(self) -> None:
        torch.manual_seed(13)
        doc = torch.randint(0, VOCAB, (40,)).tolist()
        obj0, _ = _objective({"moment_weight": 0.0})
        obj1, params = _objective({"moment_weight": 0.5})
        loss0, loss1 = obj0.loss(doc, 0), obj1.loss(doc, 0)
        self.assertGreater(float(loss1), float(loss0))  # penalty is positive at init
        self.assertAlmostEqual((float(loss1) - float(loss0)) / 0.5, obj1.terms_log["moment"], places=3)
        loss1.backward()
        grads = [p.grad for p in params if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        with torch.no_grad():  # held-out checks stay pure KL
            self.assertAlmostEqual(float(obj0.loss(doc, 0, pure_kl=True)),
                                   float(obj1.loss(doc, 0, pure_kl=True)), places=6)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRecolorBase(unittest.TestCase):
    def test_recolor_artifact_feeds_distill_affine(self) -> None:
        """A fit_heterofold_map base reconstructs into the (x_mean, coef, y_mean) affine distill trains."""
        from kvt.distill import reconstruct_layer_affine
        from kvt.mapper import fit_heterofold_map

        torch.manual_seed(14)
        n_src, n_tgt, s = 3, 5, 64
        src_k = torch.randn(n_src, 1, N_KV, s, HEAD_DIM)
        src_v = torch.randn(n_src, 1, N_KV, s, HEAD_DIM)
        tgt_k = torch.randn(n_tgt, 1, N_KV, s, HEAD_DIM)
        tgt_v = torch.randn(n_tgt, 1, N_KV, s, HEAD_DIM)
        art = fit_heterofold_map(src_k, src_v, tgt_k, tgt_v, radius=1,
                                 source_model_id="s", source_revision="r",
                                 target_model_id="t", target_revision="r")
        self.assertEqual(len(art.layer_maps), n_tgt)
        for lm in art.layer_maps:
            x_mean, coef, y_mean = reconstruct_layer_affine(lm.key_maps)
            self.assertEqual(coef.shape[1], N_KV * HEAD_DIM)
            self.assertEqual(x_mean.shape[0], coef.shape[0])
            self.assertEqual(y_mean.shape[0], N_KV * HEAD_DIM)
            self.assertTrue(torch.isfinite(coef).all())

    def test_config_knob_validation(self) -> None:
        from kvt.distill import DistillConfig

        DistillConfig(base_fit="recolor")
        with self.assertRaises(ValueError):
            DistillConfig(base_fit="banana")
        with self.assertRaises(ValueError):
            DistillConfig(optimizer="sgd")
        with self.assertRaises(ValueError):
            DistillConfig(onpolicy_frac=1.5)
        with self.assertRaises(ValueError):
            DistillConfig(moment_weight=-1.0)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRunConfigPlumbing(unittest.TestCase):
    def _stage(self, **kw):
        from kvt.runconfig import DistillStage

        base = dict(n_train=1280, n_heldout=100, context_len=1024, draw_len=0, steps=160, rank=16,
                    continuation=128, eff_batch=8, lr=3e-4, weight_decay=0.0, warmup_frac=0.05,
                    grad_clip=1.0, init_std=0.02, eval_every=5, train_means=False, teacher_topk=None,
                    loss_kl=1.0, loss_attn_out=0.0, loss_attn_map=0.0, loss_hidden=0.0, loss_every=1,
                    lr_schedule="constant", stopping="early_stop", es_patience=4, doc_overlap="allow")
        return DistillStage(**{**base, **kw})

    def test_default_knobs_do_not_enter_the_hash(self) -> None:
        from kvt.runconfig import _learned_dict

        d = _learned_dict(self._stage())
        for f in ("onpolicy_frac", "onpolicy_temperature", "onpolicy_top_p", "onpolicy_top_k",
                  "moment_weight", "base_fit", "optimizer"):
            self.assertNotIn(f, d)
        d2 = _learned_dict(self._stage(onpolicy_frac=0.5, moment_weight=0.01))
        self.assertEqual(d2["onpolicy_frac"], 0.5)
        self.assertEqual(d2["moment_weight"], 0.01)
        self.assertNotIn("base_fit", d2)

    def test_stage_configs_carry_the_knobs(self) -> None:
        from kvt.runconfig import BaseFit, RunConfig

        base = BaseFit(corpus="fineweb", n_train=200, n_select=32, context_len=32768, stride=16, draw_len=0,
                       scan_limit=160000, extra_pool="rows250k-2250k")
        for kw, field, want in ((dict(onpolicy_frac=0.5), "onpolicy_frac", 0.5),
                                (dict(moment_weight=0.01), "moment_weight", 0.01),
                                (dict(base_fit="recolor"), "base_fit", "recolor"),
                                (dict(optimizer="muon", lr=0.02), "optimizer", "muon")):
            rc = RunConfig(method="ridge_distill", base=base, learned=self._stage(**kw),
                           kv_nu=4, kv_center_ridge=False, seed=0)
            _attn, distill = rc.stage_configs()
            self.assertEqual(getattr(distill, field), want)
            self.assertTrue(rc.run_hash())  # run_hash computes without error
        # the four arms hash differently from the plain recipe and from each other
        hashes = {RunConfig(method="ridge_distill", base=base, learned=self._stage(**kw),
                            kv_nu=4, kv_center_ridge=False, seed=0).run_hash()
                  for kw in (dict(), dict(onpolicy_frac=0.5), dict(moment_weight=0.01),
                             dict(moment_weight=0.1), dict(base_fit="recolor"), dict(optimizer="muon", lr=0.02))}
        self.assertEqual(len(hashes), 6)

    def test_round_trip(self) -> None:
        from kvt.runconfig import BaseFit, RunConfig

        base = BaseFit(corpus="fineweb", n_train=200, n_select=32, context_len=32768, stride=16, draw_len=0,
                       scan_limit=160000, extra_pool="rows250k-2250k")
        rc = RunConfig(method="ridge_distill", base=base, learned=self._stage(onpolicy_frac=0.5),
                       kv_nu=4, kv_center_ridge=False, seed=0)
        rc2 = RunConfig.from_dict(rc.to_dict())
        self.assertEqual(rc2.run_hash(), rc.run_hash())
        self.assertEqual(rc2.learned.onpolicy_frac, 0.5)


if __name__ == "__main__":
    unittest.main()
