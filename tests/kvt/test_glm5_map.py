"""GLM-5 pair map (1018, kvt/glm5_map.py), CPU, transformers >= 5.15: tiny Glm4MoeLite source -> tiny GlmMoeDsa target.

(a) slot RoPE: the stripped rope key is the model's de-interleaved pre-RoPE key (kv_a_proj_with_mqa output) and
    re-applying the rotation reproduces the cached key; the indexer key likewise on its first rope dims (rest pass);
(b) stage-1 moments + solve == a direct uncentered ridge on the stacked features; held-out NRMSE finite;
(c) identity map (source == target, nu = 1): map_cache reproduces the native latent / rope key bitwise-close, and with
    a dense indexer (top-k >= T) the bridged prefix + tail logits equal the native ones; save / load / digest and
    kvt.mapper.load_mapper_artifact dispatch;
(d) stage 2: frozen_cache gives gradients to the mapped prefix; distill() runs 2 steps (finite KL, adapters move,
    the best map is the folded W0 + A B); the index slot is not trained;
(e) the stage-1 documents of a GLM tokenizer start with [gMASK] <sop> and keep the context length (Qwen unchanged).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
    import transformers

    HAVE_TF5 = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 15)
except ImportError:  # pragma: no cover
    HAVE_TF5 = False

VOCAB = 97
IDS = ("s", "r", "t", "r")


def _dsa(layers: int = 4, seed: int = 1, topk: int = 4):
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    torch.manual_seed(seed)
    cfg = GlmMoeDsaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                          num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16,
                          q_lora_rank=24, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_routed_experts=8,
                          num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, index_n_heads=16,
                          index_head_dim=16, index_topk=topk, indexer_types=["full", "shared"] * (layers // 2),
                          pad_token_id=0, eos_token_id=1, max_position_embeddings=512,
                          rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"})
    cfg._attn_implementation = "sdpa"
    return GlmMoeDsaForCausalLM(cfg).eval()


def _lite(layers: int = 3, seed: int = 2):
    from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

    torch.manual_seed(seed)
    cfg = Glm4MoeLiteConfig(vocab_size=VOCAB, hidden_size=48, intermediate_size=96, moe_intermediate_size=32,
                            num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16,
                            q_lora_rank=24, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_routed_experts=8,
                            num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, pad_token_id=0,
                            eos_token_id=1, max_position_embeddings=512)
    cfg._attn_implementation = "sdpa"
    return Glm4MoeLiteForCausalLM(cfg).eval()


def _ids(n: int, seed: int) -> list[int]:
    return torch.randint(2, VOCAB, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def _deinterleave(x):
    return torch.cat([x[..., 0::2], x[..., 1::2]], dim=-1)


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class SlotRopeTest(unittest.TestCase):
    def test_strip_is_the_preroped_key(self) -> None:
        from kvt.glm5 import prefill
        from kvt.glm5_map import _rope, cache_features

        for model in (_lite(), _dsa()):
            caps: dict = {}
            hooks = [layer.self_attn.kv_a_proj_with_mqa.register_forward_hook(
                lambda _m, _i, o, li=li: caps.__setitem__(("kv", li), o)) for li, layer in enumerate(model.model.layers)]
            for li, layer in enumerate(model.model.layers):
                ix = getattr(layer.self_attn, "indexer", None)
                if ix is not None:
                    hooks.append(ix.k_norm.register_forward_hook(lambda _m, _i, o, li=li: caps.__setitem__(("ix", li), o)))
            ids = _ids(20, 0)
            _, rc = prefill(model, ids, chunk=1000)
            for h in hooks:
                h.remove()
            feats = cache_features(model, rc, index=True)
            rope, pos = _rope(model), torch.arange(20)
            r = model.config.qk_rope_head_dim
            for li, (lat, k_rot) in enumerate(rc):
                pre = caps[("kv", li)][0, :, -r:]
                # features are rounded to bf16 after the strip (as the Qwen capture): one bf16 ulp
                torch.testing.assert_close(feats["key"][li], _deinterleave(pre), rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(rope.apply_keys(feats["key"][li][None, None], pos), k_rot, rtol=1e-2,
                                           atol=1e-2)
                if rc.indexer[li] is not None:
                    pk = caps[("ix", li)][0]
                    want = torch.cat([_deinterleave(pk[:, :r]), pk[:, r:]], -1)
                    torch.testing.assert_close(feats["index"][li], want, rtol=1e-2, atol=1e-2)
                    back = rope.apply_keys(feats["index"][li][None, None], pos)[0, 0]
                    torch.testing.assert_close(back, rc.indexer[li][0], rtol=1e-2, atol=1e-2)


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class Stage1Test(unittest.TestCase):
    def test_moments_solve_equals_direct_ridge(self) -> None:
        from kvt.glm5 import prefill
        from kvt.glm5_map import cache_features, capture_moments, heldout_nrmse, solve_base

        src, tgt = _lite(), _dsa()
        docs = [_ids(40, i) for i in range(3)]
        acc = capture_moments(src, tgt, docs, stride=2, device="cpu")
        art = solve_base(acc, 2, 0.01, ids=IDS, index_intercept=False)
        on = solve_base(acc, 2, 0.01, ids=IDS, index_intercept=True)
        # direct: stack the features of target layer 2's band and solve the ridge in float64
        sf, tf = {"key": [], "value": []}, {"key": [], "value": [], "index": []}
        for d in docs:
            s = cache_features(src, prefill(src, d)[1], positions=slice(0, 40, 2))
            t = cache_features(tgt, prefill(tgt, d)[1], positions=slice(0, 40, 2), index=True)
            for k in sf:
                sf[k].append(s[k])
            for k in tf:
                tf[k].append(t[k])
        band = art.source_layers[2]
        xk = torch.cat([torch.cat([f[s] for s in band], -1) for f in sf["key"]]).double()
        xv = torch.cat([torch.cat([f[s] for s in band], -1) for f in sf["value"]]).double()
        for kind, x in (("key", xk), ("value", xv), ("index", torch.cat([xk, xv], -1))):
            y = torch.cat([f[2] for f in tf[kind]]).double()
            w = torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1], dtype=x.dtype), x.T @ y)
            torch.testing.assert_close(art.weights[f"2.{kind}"].double(), w, rtol=2e-3, atol=2e-3)  # fp32 solve
        xi = torch.cat([xk, xv, torch.ones(xk.shape[0], 1, dtype=xk.dtype)], -1)
        y = torch.cat([f[2] for f in tf["index"]]).double()
        w = torch.linalg.solve(xi.T @ xi + 0.01 * torch.eye(xi.shape[1], dtype=xi.dtype), xi.T @ y)
        torch.testing.assert_close(on.weights["2.index"].double(), w[:-1], rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(on.weights["2.index_bias"].double(), w[-1], rtol=2e-3, atol=2e-3)
        self.assertFalse(art.has_index(1))  # a "shared" indexer layer has no index slot
        self.assertEqual(len(art.source_layers), 4)
        self.assertTrue(all(len(b) == 2 for b in art.source_layers))
        # held-out NRMSE (stride 1, raw sum ref^2) == a direct computation
        held = [_ids(40, 9)]
        per = heldout_nrmse(src, tgt, {"a": art, "b": on}, held)
        s_, t_ = cache_features(src, prefill(src, held[0])[1]), cache_features(tgt, prefill(tgt, held[0])[1], index=True)
        num = den = 0.0
        for t, b in enumerate(art.source_layers):
            xk_, xv_ = torch.cat([s_["key"][i] for i in b], -1), torch.cat([s_["value"][i] for i in b], -1)
            for kind, pred in (("key", xk_ @ art.weights[f"{t}.key"]), ("value", xv_ @ art.weights[f"{t}.value"])):
                num += float(((pred.double() - t_[kind][t].double()) ** 2).sum())
                den += float((t_[kind][t].double() ** 2).sum())
            if art.has_index(t):
                pred = torch.cat([xk_, xv_], -1) @ art.weights[f"{t}.index"]
                num += float(((pred.double() - t_["index"][t].double()) ** 2).sum())
                den += float((t_["index"][t].double() ** 2).sum())
        self.assertAlmostEqual(per["a"]["pooled"], (num / den) ** 0.5, places=5)
        self.assertEqual(set(per["b"]), {"key", "value", "index", "pooled"})


def _identity_map(model, n_layers: int, index_from=None):
    from kvt.glm5_map import Glm5Map

    r, kv = model.config.qk_rope_head_dim, model.config.kv_lora_rank
    w = {}
    for t in range(n_layers):
        w[f"{t}.key"] = torch.eye(r)
        w[f"{t}.value"] = torch.eye(kv)
        if index_from is not None and index_from[t] is not None:
            w[f"{t}.index"] = index_from[t]
    return Glm5Map(*IDS, source_layers=[(t,) for t in range(n_layers)], weights=w, metadata={"fit": "test"})


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class IdentityBridgeTest(unittest.TestCase):
    def test_identity_map_reproduces_native(self) -> None:
        from kvt import arm as arm_mod
        from kvt.glm5 import prefill
        from kvt.glm5_map import Glm5Map, load, map_cache
        from kvt.mapper import load_mapper_artifact

        model = _dsa(topk=1000)  # dense indexer: the (unmappable-by-identity) indexer keys do not change attention
        n = len(model.model.layers)
        idx = [torch.zeros(8 + 16, 16) if t % 2 == 0 else None for t in range(n)]  # any index map
        art = _identity_map(model, n, idx)
        ids = _ids(30, 3)
        _, rc = prefill(model, ids[:22])
        mapped = map_cache(art, model, model, rc)
        for (lat, kr), (lat0, kr0) in zip(mapped, rc):  # the stripped rope key is rounded to bf16 (Qwen capture)
            torch.testing.assert_close(lat, lat0, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(kr, kr0, rtol=1e-2, atol=1e-2)
        self.assertEqual([i is None for i in mapped.indexer], [i is None for i in rc.indexer])
        native = arm_mod.run_native(model, torch.tensor([ids])).logits
        cache = arm_mod.bridged_prefix_cache(model, model, art, torch.tensor([ids[:22]]), bridge="mapped",
                                             source_rope=None, target_rope=None)
        out = arm_mod.run_on_prefix(model, torch.tensor([ids[22:]]), cache).logits
        lp, lq = torch.log_softmax(native.float(), -1), torch.log_softmax(out.float(), -1)
        self.assertLess(float((lp.exp() * (lp - lq)).sum()), 1e-4)  # bf16-rounded keys: KL ~ 0, not bitwise
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.safetensors"
            art.save(p)
            back = load(p)
            via = load_mapper_artifact(p)
        self.assertIsInstance(via, Glm5Map)
        self.assertEqual(back.digest(), art.digest())
        self.assertEqual(back.source_layers, art.source_layers)


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class Stage2Test(unittest.TestCase):
    def test_distill_two_steps(self) -> None:
        from kvt.glm5_map import capture_moments, distill, solve_base

        src, tgt = _lite(), _dsa()
        for p in list(src.parameters()) + list(tgt.parameters()):
            p.requires_grad_(False)
        base = solve_base(capture_moments(src, tgt, [_ids(40, i) for i in range(3)], stride=1, device="cpu"),
                          2, 0.01, ids=IDS)
        cfg = SimpleNamespace(distill_rank=4, distill_init_std=0.02, lr=1e-2, weight_decay=0.0, steps=2, eff_batch=2,
                              eval_every=1, warmup_frac=0.0, lr_schedule="constant", stopping="early_stop",
                              es_patience=4, es_min_delta=0.0, grad_clip=1.0)
        docs = [_ids(30, 20 + i) for i in range(4)]
        with mock.patch.dict(os.environ, {"KVT_TEACHER_MEMO_GB": "1"}):
            out, summ = distill(src, tgt, base, cfg, (docs[:3], [8, 8, 8]), (docs[3:], [8]), train_dev="cpu",
                                log=lambda *_: None)
        self.assertEqual(len(summ["history"]), 3)  # step 0 + 2 steps
        self.assertTrue(all(torch.isfinite(torch.tensor(kl)) for _s, kl in summ["history"]))
        self.assertEqual(out.metadata["index_trained"], "false")
        for k, v in base.weights.items():
            if k.endswith(".index"):
                self.assertTrue(torch.equal(out.weights[k], v))
        if summ["best_step"] > 0:
            self.assertTrue(any(not torch.equal(out.weights[k], v) for k, v in base.weights.items()))

    def test_frozen_cache_passes_gradients(self) -> None:
        from kvt.glm5 import RowCache, prefill
        from kvt.glm5_map import _logits_on, frozen_cache

        model = _dsa()
        for p in model.parameters():
            p.requires_grad_(False)
        ids = _ids(20, 5)
        _, rc = prefill(model, ids[:14])
        leaves = [(lat.clone().requires_grad_(True), kr.clone().requires_grad_(True)) for lat, kr in rc]
        rc2 = RowCache(leaves, rc.indexer)
        before = [k.shape for k, _ in leaves]
        logits = _logits_on(model, ids[14:], frozen_cache(model, rc2), 14)
        logits.float().logsumexp(-1).sum().backward()
        self.assertTrue(all(lat.grad is not None and float(lat.grad.abs().sum()) > 0 for lat, _ in leaves))
        self.assertEqual([k.shape for k, _ in leaves], before)


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class GuardsTest(unittest.TestCase):
    def test_read_policy_validates(self) -> None:
        import json

        from kvt.glm5_map import read_policy

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pol.json"
            rec = {"decode": "glm5.3", "chat_family": "glm5_high", "rows": {"0": [5, 6, 7], "1": [8] * 12}}
            p.write_text(json.dumps(rec))
            rows, st = read_policy(p, n_rows=2, cap=10, stop_ids={7}, chat_family="glm5_high")
            self.assertEqual((rows[0], len(rows[1]), st["truncated_to_cap"], st["stopped"]), ([5, 6, 7], 10, 1, 1))
            with self.assertRaisesRegex(ValueError, "chat family"):
                read_policy(p, n_rows=2, cap=10, stop_ids={7}, chat_family="glm5_max")
            p.write_text(json.dumps({**rec, "decode": "glm4.7-flash"}))
            with self.assertRaisesRegex(ValueError, "decode"):
                read_policy(p, n_rows=2, cap=10, stop_ids={7})
            p.write_text(json.dumps({**rec, "rows": {"0": [7, 5]}}))
            with self.assertRaises(ValueError):  # missing row 1 / stop id inside a turn
                read_policy(p, n_rows=2, cap=10, stop_ids={7})

    def test_experts_grad_wrapper_equals_autograd(self) -> None:
        """Inside fp8_input_grads every experts module keeps its own forward and gets the recompute backward: the
        gradients w.r.t. the input embeddings (through experts AND router weights) equal plain autograd."""
        from kvt.fp8_grad import _experts_modules, fp8_input_grads

        model = _dsa()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        ids = torch.tensor([_ids(12, 4)])

        def grad() -> torch.Tensor:
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            logits = model(inputs_embeds=emb).logits
            (logits.float().logsumexp(-1).sum()).backward()
            return emb.grad

        ref = grad()
        with fp8_input_grads(model), mock.patch.dict(os.environ, {"KVT_FP8_BWD_DTYPE": "fp32"}):
            self.assertTrue(all(getattr(m.forward, "_kvt_experts_grad", False) for m in _experts_modules(model)))
            got = grad()
            moe = next(m for m in model.modules() if type(m).__name__.endswith("MoE"))
            with mock.patch.object(type(moe), "forward", lambda self, h: h.detach() * 1.0):  # a grad-less kernel
                with self.assertRaisesRegex(RuntimeError, "grad_fn"):
                    moe(torch.randn(1, 3, 64, requires_grad=True))
        self.assertFalse(any("forward" in m.__dict__ for m in _experts_modules(model)))  # unpatched on exit
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)

    def test_bf16_checkpoint_modules_check(self) -> None:
        from kvt.glm5 import check_bf16_modules

        model = _dsa()
        check_bf16_modules(model)  # weights_proj is a plain (bf16/fp32) linear
        ix = next(m for m in model.modules() if type(m).__name__.endswith("Indexer"))
        ix.weights_proj.weight = torch.nn.Parameter(ix.weights_proj.weight.to(torch.float8_e4m3fn), requires_grad=False)
        with self.assertRaisesRegex(RuntimeError, "loaded as FP8"):
            check_bf16_modules(model)

    def test_config_guard(self) -> None:
        import json

        from kvt.distill import DistillConfig
        from kvt.glm5_map import check_config
        from kvt.runconfig import RunConfig

        d = os.environ.get("KVT_TEST_GLM5_DOMAIN_DIR")
        if not d or not (Path(d) / "generic-mix-v1.json").exists():
            self.skipTest("set KVT_TEST_GLM5_DOMAIN_DIR (the generic-mix pool sidecar) to rebuild the run config")
        with mock.patch.dict(os.environ, {"KVT_DOMAIN_DIR": d}):
            rc = RunConfig.from_dict(json.load(open(Path(__file__).resolve().parents[2] / "sweeps/1018_glm5_sup1k.json")))
            cfg = DistillConfig.resolve(rc.stage_configs()[1])
        check_config(cfg)  # the sup1k recipe passes
        import dataclasses

        for field, value in (("loss_hidden", 0.1), ("adapter", "mlp"), ("teacher_topk", 64), ("train_means", True),
                             ("continuation_source", "next"), ("center_ridge", True)):
            with self.assertRaisesRegex(ValueError, field):
                check_config(dataclasses.replace(cfg, **{field: value}))

    def test_calib_key_carries_the_effort(self) -> None:
        from kvt.glm5_map import calib_key

        spec = SimpleNamespace(key=lambda: "abc")
        self.assertEqual(calib_key(spec), "abc-glm5_high")
        with mock.patch.dict(os.environ, {"KVT_GLM5_EFFORT": "max"}):
            self.assertEqual(calib_key(spec), "abc-glm5_max")


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class BatchedStudentTest(unittest.TestCase):
    def test_doc_kl_many_equals_per_doc(self) -> None:
        """Several docs in one padded student forward == one doc at a time: per-doc KLs and adapter gradients."""
        from kvt.glm5_map import capture_moments, doc_kl, doc_kl_many, solve_base, teacher_logits

        src, tgt = _lite(), _dsa()
        for p_ in list(src.parameters()) + list(tgt.parameters()):
            p_.requires_grad_(False)
        base = solve_base(capture_moments(src, tgt, [_ids(40, i) for i in range(3)], stride=1, device="cpu"),
                          2, 0.01, ids=IDS)
        docs, conts = [_ids(n, 50 + n) for n in (30, 22, 35)], [8, 5, 11]
        teachers = [teacher_logits(tgt, d, c).clone() for d, c in zip(docs, conts)]
        g = torch.Generator().manual_seed(0)
        ad = {(t, k): ((torch.randn(base.weights[f"{t}.{k}"].shape[0], 4, generator=g) * 0.1).requires_grad_(True),
                       (torch.randn(4, base.weights[f"{t}.{k}"].shape[1], generator=g) * 0.1).requires_grad_(True))
              for t in range(base.n_target) for k in ("key", "value")}
        ref = [doc_kl(src, tgt, base, d, c, adapters=ad, teacher=t, train_dev="cpu")
               for d, c, t in zip(docs, conts, teachers)]
        sum(ref).backward()
        g_ref = {k: (a.grad.clone(), b.grad.clone()) for k, (a, b) in ad.items()}
        for a, b in ad.values():
            a.grad = b.grad = None
        got = doc_kl_many(src, tgt, base, docs, conts, adapters=ad, teachers=teachers, train_dev="cpu")
        sum(got).backward()
        for r, x in zip(ref, got):
            torch.testing.assert_close(x.detach(), r.detach(), rtol=1e-4, atol=1e-6)
        for k, (a, b) in ad.items():
            torch.testing.assert_close(a.grad, g_ref[k][0], rtol=1e-3, atol=1e-6)
            torch.testing.assert_close(b.grad, g_ref[k][1], rtol=1e-3, atol=1e-6)

    def test_batched_distill_equals_unbatched(self) -> None:
        from kvt.glm5_map import capture_moments, distill, solve_base

        src, tgt = _lite(), _dsa()
        base = solve_base(capture_moments(src, tgt, [_ids(40, i) for i in range(3)], stride=1, device="cpu"),
                          2, 0.01, ids=IDS)
        cfg = SimpleNamespace(distill_rank=4, distill_init_std=0.02, lr=1e-2, weight_decay=0.0, steps=3, eff_batch=3,
                              eval_every=1, warmup_frac=0.0, lr_schedule="constant", stopping="early_stop",
                              es_patience=10, es_min_delta=0.0, grad_clip=1.0)
        docs = [_ids(25 + 3 * i, 70 + i) for i in range(6)]
        args = (src, tgt, base, cfg, (docs[:4], [8, 6, 9, 7]), (docs[4:], [8, 5]))

        def run(env):
            torch.manual_seed(0)
            with mock.patch.dict(os.environ, env):
                return distill(*args, train_dev="cpu", log=lambda *_: None)

        ref, rs = run({})
        got, gs = run({"KVT_GLM5_HELDOUT_BATCH": "2", "KVT_GLM5_TRAIN_BATCH": "3"})
        for (s1, k1), (s2, k2) in zip(rs["history"], gs["history"]):
            self.assertEqual(s1, s2)
            self.assertAlmostEqual(k1, k2, delta=1e-5 * max(1.0, abs(k1)))
        for k, v in ref.weights.items():
            torch.testing.assert_close(got.weights[k], v, rtol=1e-3, atol=1e-5)


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class ResumeTest(unittest.TestCase):
    """An interrupted + resumed fit equals an uninterrupted one (kvt.resume.ResumeState on a temp KVT_RESUME_ROOT)."""

    def test_stage1_moments_resume(self) -> None:
        from kvt.glm5_map import _MOMENT_FIELDS, capture_moments
        from kvt.resume import ResumeState, SimulatedCrash

        src, tgt = _lite(), _dsa()
        docs = [_ids(30, i) for i in range(4)]
        ref = capture_moments(src, tgt, docs, stride=2, device="cpu")
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KVT_RESUME_ROOT": d}):
            rs = ResumeState("a", "b", "s1", {"k": 1})
            with mock.patch.dict(os.environ, {"KVT_TEST_CRASH_AT": "glm5_stage1:doc3"}):
                with self.assertRaises(SimulatedCrash):
                    capture_moments(src, tgt, docs, stride=2, device="cpu", resume=rs, every=2)
            rs2 = ResumeState("a", "b", "s1", {"k": 1})
            self.assertTrue(rs2.resumed)
            got = capture_moments(src, tgt, docs, stride=2, device="cpu", resume=rs2, every=2)
        self.assertEqual(got.n, ref.n)
        for f in _MOMENT_FIELDS:
            torch.testing.assert_close(getattr(got, f), getattr(ref, f), rtol=1e-12, atol=1e-12)

    def test_stage2_resume_equals_uninterrupted(self) -> None:
        from kvt.glm5_map import capture_moments, distill, solve_base
        from kvt.resume import ResumeState, SimulatedCrash

        src, tgt = _lite(), _dsa()
        base = solve_base(capture_moments(src, tgt, [_ids(40, i) for i in range(3)], stride=1, device="cpu"),
                          2, 0.01, ids=IDS)
        cfg = SimpleNamespace(distill_rank=4, distill_init_std=0.02, lr=1e-2, weight_decay=0.0, steps=5, eff_batch=2,
                              eval_every=1, warmup_frac=0.0, lr_schedule="constant", stopping="early_stop",
                              es_patience=10, es_min_delta=0.0, grad_clip=1.0)
        docs = [_ids(30, 20 + i) for i in range(5)]
        args = (src, tgt, base, cfg, (docs[:4], [8, 8, 9, 7]), (docs[4:], [8]))

        def run(**kw):
            torch.manual_seed(0)
            return distill(*args, train_dev="cpu", log=lambda *_: None, **kw)

        ref, ref_s = run()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KVT_RESUME_ROOT": d}):
            with mock.patch.dict(os.environ, {"KVT_TEST_CRASH_AT": "glm5_stage2:step3"}):
                with self.assertRaises(SimulatedCrash):
                    run(resume=ResumeState("a", "b", "s2", {"k": 2}))
            torch.manual_seed(123)  # a different init: everything must come from the checkpoint
            got, got_s = distill(*args, train_dev="cpu", log=lambda *_: None, resume=ResumeState("a", "b", "s2", {"k": 2}))
            stop = os.path.join(d, "STOP")
            open(stop, "w").close()
            with mock.patch.dict(os.environ, {"KVT_DISTILL_STOP_FILE": stop}):
                _o, st = run()
        self.assertEqual(got_s["history"], ref_s["history"])
        self.assertEqual(got_s["best_step"], ref_s["best_step"])
        for k, v in ref.weights.items():
            torch.testing.assert_close(got.weights[k], v, rtol=1e-6, atol=1e-7)
        self.assertTrue(st["stopped_by_file"])
        self.assertEqual(st["steps_run"], 1)  # stopped at the first held-out check


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class MomentsReuseTest(unittest.TestCase):
    """The stage-1 moments are nu-free: a fit with another nu on the same docs finds them (own key, the legacy per-base
    key of a fit begun with older code, or a kept copy via KVT_GLM5_MOMENTS_IMPORT) and re-solves instead of
    recapturing; an import from other docs is refused."""

    def _keys(self, nu: int, train, sel):
        from kvt import basecache
        from kvt.calibration import CalibrationSpec

        spec = CalibrationSpec(train_sequences=2, selection_prompts=1, sequence_length=8, capture_stride=2,
                               scan_limit=10)
        b, _ = basecache.base_key("glm5_base", "glm4.7-flash", "glm5.3", spec, ridge_lambda=0.01, standardize=False,
                                  dtype="bfloat16", fit_device_type="cpu",
                                  tokens_sha=basecache.tokens_digest(train, sel), nu=nu, chat="glm5_high")
        return spec, b

    def _states(self, nu, train, sel):
        from kvt.glm5_map import stage1_states

        spec, b = self._keys(nu, train, sel)
        return stage1_states("glm4.7-flash", "glm5.3", spec, train, sel, bkey=b, ridge_lambda=0.01,
                             standardize=False, dtype="bfloat16", fit_device_type="cpu", chat="glm5_high",
                             stats_dev="cpu")

    def test_moments_found_across_nu_and_legacy_and_import(self) -> None:
        import json

        from kvt.resume import ResumeState

        train, sel = [[1, 2, 3, 4]] * 2, [[5, 6, 7, 8]]
        t = {"G": torch.ones(2, 2, dtype=torch.float64)}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KVT_RESUME_ROOT": d}):
            m8, n8 = self._states(8, train, sel)
            m8.save_tensors("moments", t, docs_done=2, n=4)
            m16, n16 = self._states(16, train, sel)
            self.assertEqual(m16.dir, m8.dir)  # one nu-free moments state
            self.assertIsNotNone(m16.load_tensors("moments"))
            self.assertNotEqual(n16.dir, n8.dir)  # NRMSE sums depend on the maps: per nu
            m8.clear()
            # legacy: a fit begun with the older code keeps its moments under glm5_stage1-<its base key>
            _spec, b8 = self._keys(8, train, sel)
            leg = ResumeState("glm4.7-flash", "glm5.3", f"glm5_stage1-{b8}",
                              {"kind": "glm5_stage1", "base_key": b8, "gpu": "cpu"})
            leg.save_tensors("moments", t, docs_done=2, n=4)
            m8b, _ = self._states(8, train, sel)
            self.assertIsNotNone(m8b.load_tensors("moments"))
            # import: the legacy dir kept (hard link) after the older code cleared it, used by the nu=16 fit
            keep = Path(d) / "keep"
            keep.mkdir()
            (keep / "state.json").write_text(leg.path.read_text())
            os.link(leg.dir / "moments.safetensors", keep / "moments.safetensors")
            m8b.clear()
            leg.clear()
            with mock.patch.dict(os.environ, {"KVT_GLM5_MOMENTS_IMPORT": str(keep)}):
                m16b, _ = self._states(16, train, sel)
                got = m16b.load_tensors("moments")
                self.assertIsNotNone(got)
                self.assertTrue(torch.equal(got[0]["G"], t["G"]))
                m16b.clear()
                with self.assertRaisesRegex(ValueError, "not this run"):
                    self._states(16, [[9, 9, 9, 9]] * 2, sel)  # other docs


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class DocPrefixTest(unittest.TestCase):
    def test_stage1_docs_start_with_gmask_sop(self) -> None:
        from transformers import AutoTokenizer

        from kvt import domain
        from kvt.calibration import CalibrationSpec, _domain_pin, select_calibration_tokens

        d = os.environ.get("KVT_TEST_GLM5_TOKDIR")
        if not d or not (Path(d) / "GLM-5.3" / "tokenizer.json").exists():
            self.skipTest("GLM-5 tokenizer files not available (set KVT_TEST_GLM5_TOKDIR)")
        tok = AutoTokenizer.from_pretrained(Path(d) / "GLM-5.3")
        rows = [{"text": f"Document {i}. " + "word " * 300, "id": str(i)} for i in range(12)]
        spec = CalibrationSpec(train_sequences=3, selection_prompts=1, sequence_length=64, capture_stride=4,
                               scan_limit=100, dataset=_domain_pin("generic-mix"))
        with mock.patch.object(domain, "eligible_records", lambda *a, **k: (rows, len(rows), False)):
            train, sel = select_calibration_tokens(spec, tok)
        for doc in train + sel:
            self.assertEqual(len(doc), 64)
            self.assertEqual(doc[:2], [154822, 154824])
            self.assertNotIn(154822, doc[2:])


if __name__ == "__main__":
    unittest.main()
