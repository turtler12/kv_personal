"""CPU tests of the KVLingo teacher option (DistillConfig.teacher / DistillStage.teacher, 1017 big->small).

* Default path unchanged: with no teacher the run-config hash / slug / record of an existing run (G2n8-sup1k,
  rc-8660e1807241) rebuild bit for bit, the DistillConfig has teacher=None, and DocObjective's teacher model IS the
  decode model (loss + gradients equal the verbatim pre-change reference of tests/kvt/test_distill_memory.py).
* Teacher path: with teacher_model = another model (same vocab), the loss is forward KL(teacher's native logits over the
  whole doc || the decode model on the mapped prefix) -- checked against the same reference with the teacher forward
  routed to the other model -- per doc, from the memo, and batched (loss_many).
"""

from __future__ import annotations

import json
import types
import unittest

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

SUP1K = json.loads(
    '{"base":{"chat_wrap":false,"context_len":32768,"corpus":"domain:generic-mix","dedupe":false,"draw_len":0,'
    '"extra_pool":"","n_select":32,"n_train":200,"reseed":0,"scan_limit":160000,"stride":16},"base_samples":409600,'
    '"calib_key":"f3e50568ec81","k_candidates":[1,2,4],"kv_center_ridge":false,"kv_nu":8,"learned":{"context_len":9216,'
    '"continuation":1024,"continuation_mode":"natural","continuation_source":"policy","data":'
    '"reasoning:generic-selfstudy","doc_overlap":"allow","draw_len":0,"eff_batch":8,"es_patience":4,"eval_every":5,'
    '"grad_clip":1.0,"init_std":0.02,"loss_attn_map":0.0,"loss_attn_out":0.0,"loss_every":1,"loss_hidden":0.0,'
    '"loss_kl":1.0,"lr":0.0003,"lr_schedule":"constant","max_train_docs":null,"n_heldout":100,"n_train":1280,"rank":16,'
    '"steps":640,"stopping":"early_stop","teacher_topk":null,"train_means":false,"warmup_frac":0.05,"weight_decay":0.0},'
    '"learned_corpus":"reasoning:generic-selfstudy","learned_kind":"DistillStage","legacy_id":"",'
    '"legacy_v1_doc_order":false,"method":"ridge_distill","ridge_lambda":0.01,"run_hash":"8660e1807241","seed":0,'
    '"slug":"kvlingo \\u00b7 domain:generic-mix n200+32 L32768 s16 scan160000 \\u00b7 base nu8 uncentered \\u00b7 '
    'distill n1280+100 L9216 steps640 (4.0 passes/doc) rank16 cont1024:policy:natural data:generic-selfstudy loss:kl1 '
    'lr:constant docs:overlap-base \\u00b7 stop:early(p4,every5) \\u00b7 seed0","store_tag":"kv-n1280-L9k-st640-f3fba713"}')


# calib_key folds in the domain pool's sha (kvt.domain.pin reads the built pool's sidecar), so it is only checked where
# the pool is present; run_hash / store tag / slug do not depend on it.
def _record(d: dict) -> dict:
    from kvt.domain import meta_path

    return d if meta_path("generic-mix").exists() else {k: v for k, v in d.items() if k != "calib_key"}


class TestRunConfigTeacher(unittest.TestCase):
    def test_default_record_rebuilds_unchanged(self):
        from kvt.runconfig import RunConfig

        rc = RunConfig.from_dict(_record(SUP1K))
        self.assertEqual(rc.run_hash(), "8660e1807241")
        self.assertEqual(rc.tag(), "kv-n1280-L9k-st640-f3fba713")
        self.assertEqual(rc.slug(), SUP1K["slug"])
        self.assertNotIn("teacher", rc.to_dict()["learned"])
        self.assertEqual(rc.learned.teacher, "")
        self.assertIsNone(rc.stage_configs()[1].teacher)

    def test_teacher_is_one_hashed_knob(self):
        import dataclasses

        from kvt.runconfig import RunConfig

        rc = RunConfig.from_dict(_record(SUP1K))
        big = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, teacher="8B"), store_tag=None)
        self.assertNotEqual(big.run_hash(), rc.run_hash())
        d = big.to_dict()
        self.assertEqual(d["learned"]["teacher"], "8B")
        self.assertIn(" teacher:8B", big.slug())
        self.assertEqual(RunConfig.from_dict(d).run_hash(), big.run_hash())  # round trip
        self.assertEqual(big.stage_configs()[1].teacher, "8B")
        # every other learned / base field identical to the parent
        self.assertEqual({k: v for k, v in d["learned"].items() if k != "teacher"}, SUP1K["learned"])
        self.assertEqual(d["base"], SUP1K["base"])

    def test_teacher_refuses_unsupported_objectives(self):
        from kvt.distill import DistillConfig

        DistillConfig(teacher="8B")
        for bad in ({"teacher_topk": 64}, {"loss_hidden": 1.0}):  # (traces + teacher: allowed since 10-18, task maps)
            with self.assertRaises(ValueError):
                DistillConfig(teacher="8B", **bad)
        with self.assertRaises(ValueError):
            DistillConfig(teacher="")


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTeacherObjective(unittest.TestCase):
    RTOL = 1e-6

    def _setup(self, teacher_is_source: bool = False):
        from kvt.distill import DistillConfig, DocObjective, init_trainable
        from test_distill_memory import VOCAB, _base, _model

        torch.manual_seed(0)
        src, tgt = _model(3, seed=1, hidden=48), _model(4, seed=2, hidden=64)
        base = _base(3, 4, k=2, seed=3)
        cfg = DistillConfig(distill_rank=4, continuation_len=8)
        dev = torch.device("cpu")
        params, coefs, lora, means = init_trainable(base, cfg, dev)
        with torch.no_grad():
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        g = torch.Generator().manual_seed(4)
        docs = [torch.randint(0, VOCAB, (40,), generator=g).tolist() for _ in range(3)]
        kw = {"teacher_model": src} if teacher_is_source else {}
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=dev, rt_dtype=torch.float32, **kw)
        return obj, params, docs, src, tgt

    @staticmethod
    def _grads(fn, obj, params, docs):
        for p in params:
            p.grad = None
        total = 0.0
        for di, doc in enumerate(docs):
            loss = fn(obj, doc, di) / len(docs)
            loss.backward()
            total += float(loss.detach())
        return total, [p.grad.detach().clone() for p in params]

    def _check(self, new, ref):
        (nl, ng), (rl, rg) = new, ref
        self.assertGreater(rl, 0.0)
        self.assertLessEqual(abs(nl - rl), self.RTOL * abs(rl))
        for a, b in zip(ng, rg, strict=True):
            self.assertGreater(float(b.abs().max()), 0.0)
            torch.testing.assert_close(a, b, rtol=self.RTOL, atol=self.RTOL * float(b.abs().max()))

    def test_default_teacher_is_decode_model(self):
        from kvt.distill import DocObjective
        from test_distill_memory import reference_loss

        obj, params, docs, _src, tgt = self._setup()
        self.assertIs(obj.teacher_model, tgt)
        self.assertEqual(obj.teacher_dev, obj.tgt_dev)
        self._check(self._grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs),
                    self._grads(reference_loss, obj, params, docs))

    def test_other_teacher_model(self):
        from kvt.distill import DocObjective
        from test_distill_memory import reference_loss

        # the teacher = the SOURCE model (big->small: the model that prefills also teaches), same vocab
        obj, params, docs, src, tgt = self._setup(teacher_is_source=True)
        self.assertIs(obj.teacher_model, src)

        class Route:  # the reference's student calls carry past_key_values; its teacher call does not
            def __call__(self, **kw):
                return (tgt if kw.get("past_key_values") is not None else src)(**kw)

        ref_obj = types.SimpleNamespace(**vars(obj))
        ref_obj.target_model = Route()
        new = self._grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs)
        ref = self._grads(lambda o, d, i: reference_loss(ref_obj, d, i), obj, params, docs)
        self._check(new, ref)
        # it is NOT the self-teacher loss
        own = self._grads(reference_loss, obj, params, docs)
        self.assertGreater(abs(own[0] - ref[0]), 1e-3 * abs(ref[0]))
        # memo replay (second pass reads the memoised teacher of the other model) and the batched path
        self.assertGreater(len(obj.teacher_memo), 0)
        again = self._grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs)
        self._check(again, ref)
        with torch.no_grad():
            obj.teacher_memo.clear()
            many = obj.loss_many(docs, [0, 1, 2], pure_kl=True)
            one = [reference_loss(ref_obj, d, i, pure_kl=True) for i, d in enumerate(docs)]
        for a, b in zip(many, one, strict=True):
            self.assertLessEqual(abs(float(a) - float(b)), 1e-5 * abs(float(b)))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestSelfControlIdentityBase(unittest.TestCase):
    """tools/self_control_1017.py: the identity base maps a model's own cache to itself, so the student pass on the
    mapped prefix reproduces the native logits (KL ~ 0) and the rank-r correction starts exactly there."""

    def test_identity_base_is_native(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from self_control_1017 import identity_artifact
        from test_distill_memory import HEAD_DIM, N_KV, VOCAB, _model

        from kvt.distill import DistillConfig, DocObjective, init_trainable

        m = _model(4, seed=5, hidden=64)
        base = identity_artifact(4, N_KV, HEAD_DIM, nu=3)
        self.assertEqual([lm.source_layers[0] for lm in base.layer_maps], [0, 1, 2, 3])
        cfg = DistillConfig(distill_rank=4, continuation_len=8)
        dev = torch.device("cpu")
        _params, coefs, lora, means = init_trainable(base, cfg, dev)
        obj = DocObjective(m, m, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=dev, rt_dtype=torch.float32)
        g = torch.Generator().manual_seed(6)
        doc = torch.randint(0, VOCAB, (40,), generator=g).tolist()
        with torch.no_grad():
            kl = float(obj.loss(doc, 0, pure_kl=True))
        self.assertLess(kl, 1e-6)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestFusion(unittest.TestCase):
    """kvt/fusion.py + DistillConfig.adapter_skip (tools/fusion_1017.py): the dual source cache is [big ; small] exactly,
    the fusion base reproduces the small model's native logits, and the correction never reads the own block."""

    def _models(self):
        from test_distill_memory import _model

        return _model(3, seed=7, hidden=48), _model(4, seed=8, hidden=64)

    def test_dual_cache_and_identity(self):
        from test_distill_memory import HEAD_DIM, N_KV, VOCAB

        from kvt.cache_adapter import to_legacy_cache
        from kvt.distill import DistillConfig, DocObjective, init_trainable
        from kvt.fusion import DualPrefillModel, fusion_base

        big, small = self._models()
        dual = DualPrefillModel(big, small).eval()
        g = torch.Generator().manual_seed(9)
        ids = torch.randint(0, VOCAB, (1, 30), generator=g)
        with torch.no_grad():
            out = dual(input_ids=ids, use_cache=True, logits_to_keep=1)
            ref = list(to_legacy_cache(big(input_ids=ids, use_cache=True).past_key_values)) + list(
                to_legacy_cache(small(input_ids=ids, use_cache=True).past_key_values))
        self.assertEqual(len(out.past_key_values), 7)
        for (k, v), (rk, rv) in zip(out.past_key_values, ref, strict=True):
            torch.testing.assert_close(k, rk)
            torch.testing.assert_close(v, rv)
        base = fusion_base(3, 4, N_KV, HEAD_DIM, nu=2)
        self.assertEqual([lm.source_layers[0] for lm in base.layer_maps], [3, 4, 5, 6])
        cfg = DistillConfig(distill_rank=4, continuation_len=8, adapter_skip=N_KV * HEAD_DIM)
        _p, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        obj = DocObjective(dual, small, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=torch.device("cpu"), rt_dtype=torch.float32)
        doc = torch.randint(0, VOCAB, (40,), generator=g).tolist()
        with torch.no_grad():
            self.assertLess(float(obj.loss(doc, 0, pure_kl=True)), 1e-6)  # = the small model's native cache

    def test_adapter_skip_keeps_own_block_frozen(self):
        from test_distill_memory import HEAD_DIM, N_KV, VOCAB

        from kvt.distill import DistillConfig, DocObjective, init_trainable
        from kvt.fusion import DualPrefillModel, fusion_base

        big, small = self._models()
        dual = DualPrefillModel(big, small).eval()
        skip = N_KV * HEAD_DIM
        base = fusion_base(3, 4, N_KV, HEAD_DIM, nu=2)
        cfg = DistillConfig(distill_rank=4, continuation_len=8, adapter_skip=skip)
        params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        with torch.no_grad():
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        before = {k: a.detach().clone() for k, (a, _b) in lora.items()}
        for a, _b in lora.values():
            self.assertEqual(float(a[:skip].abs().max()), 0.0)
        # teacher = the BIG model (KL to it), as in the arm
        obj = DocObjective(dual, small, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=torch.device("cpu"), rt_dtype=torch.float32, teacher_model=big)
        opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
        g = torch.Generator().manual_seed(10)
        doc = torch.randint(0, VOCAB, (40,), generator=g).tolist()
        loss = obj.loss(doc, 0)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        opt.step()
        for key, (a, _b) in lora.items():
            self.assertEqual(float(a[:skip].abs().max()), 0.0)          # own block: never read
            self.assertGreater(float((a[skip:] - before[key][skip:]).abs().max()), 0.0)  # the big band trains
        with self.assertRaises(ValueError):
            DistillConfig(adapter="mlp", adapter_skip=8)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestContextWeightedKL(unittest.TestCase):
    """DistillConfig.cw_eps (FUSION-CW): eps = 1 (all weights 1) reproduces the plain loss and gradients; eps = .1 equals
    the hand-computed weighted KL; the held-out (pure_kl) value is weighted the same way."""

    def _obj(self, eps, teacher_is_source=True):
        from kvt.distill import DistillConfig, DocObjective, init_trainable
        from test_distill_memory import _base, _model

        torch.manual_seed(0)
        src, tgt = _model(3, seed=1, hidden=48), _model(4, seed=2, hidden=64)
        base = _base(3, 4, k=2, seed=3)
        cfg = DistillConfig(distill_rank=4, continuation_len=8, cw_eps=eps)
        params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        with torch.no_grad():
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=torch.device("cpu"), rt_dtype=torch.float32,
                           **({"teacher_model": src} if teacher_is_source else {}))
        obj.cw_header = [5, 6]
        return obj, params, src, tgt

    def _docs(self):
        from test_distill_memory import VOCAB

        g = torch.Generator().manual_seed(4)
        return [[5, 6] + torch.randint(0, VOCAB, (38,), generator=g).tolist() for _ in range(3)]

    def test_eps_one_is_plain(self):
        from kvt.distill import DocObjective

        docs = self._docs()
        plain, p_params, _s, _t = self._obj(None)
        cw, c_params, _s2, _t2 = self._obj(1.0)
        res = []
        for obj, params in ((plain, p_params), (cw, c_params)):
            for p in params:
                p.grad = None
            tot = 0.0
            for di, d in enumerate(docs):
                loss = DocObjective.loss(obj, d, di) / len(docs)
                loss.backward()
                tot += float(loss)
            res.append((tot, [p.grad.clone() for p in params]))
        self.assertAlmostEqual(res[0][0], res[1][0], places=6)
        for a, b in zip(res[0][1], res[1][1], strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)

    def test_eps_weighting_matches_hand_computation(self):
        from kvt.distill import full_forward_kl
        from test_distill_memory import reference_loss

        obj, _params, src, tgt = self._obj(0.1)
        doc = self._docs()[0]
        c = 8
        split = len(doc) - c

        class Route:  # the reference's student calls carry past_key_values; its teacher call does not
            def __call__(self, **kw):
                return (tgt if kw.get("past_key_values") is not None else src)(**kw)

        import types

        ref_obj = types.SimpleNamespace(**vars(obj))
        ref_obj.target_model = Route()
        with torch.no_grad():
            plain = float(reference_loss(ref_obj, doc, 0, pure_kl=True))
            t = src(input_ids=torch.tensor([doc])).logits[0, split:split + c]
            t0 = src(input_ids=torch.tensor([[5, 6] + doc[split:]])).logits[0, -c:]
            tp, t0p = torch.log_softmax(t, -1), torch.log_softmax(t0, -1)
            dd = (tp.exp() * (tp - t0p)).sum(-1)
            w = 0.1 + 0.9 * dd / dd.mean()
            got_train = float(obj.loss(doc, 0))
            got_val = float(obj.loss(doc, 0, pure_kl=True))
        # weighted KL with the same student: recover per-position KL through the unweighted value's student
        self.assertAlmostEqual(float(w.mean()), 1.0, places=5)
        self.assertAlmostEqual(got_train, got_val, places=6)
        self.assertNotAlmostEqual(got_val, plain, places=4)
        # hand: student logits from the objective's own pass, weights from the two teacher passes
        from kvt.distill import prefix_cache

        with torch.no_grad():
            srcl = obj.source_layers(doc[:split], None)
            mapped = obj.map_cache(srcl, torch.arange(split))
            cache = prefix_cache(mapped)
            pos = torch.arange(split, len(doc))
            s = tgt(input_ids=torch.tensor([doc[split:]]), past_key_values=cache, cache_position=pos,
                    position_ids=pos[None], use_cache=True).logits[0]
            hand = float(full_forward_kl(t, s, w))
            self.assertAlmostEqual(float(full_forward_kl(t, s)), plain, places=5)
        self.assertAlmostEqual(got_val, hand, places=5)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestAnchor(unittest.TestCase):
    """DistillConfig.anchor_alpha (FUSION-anchor): training loss = teacher KL + alpha KL(decode native || student);
    alpha = 0 is the plain loss; the held-out (pure_kl) value is the teacher KL alone."""

    def test_anchor(self):
        from kvt.distill import DistillConfig, DocObjective, full_forward_kl, init_trainable, prefix_cache
        from test_distill_memory import VOCAB, _base, _model

        torch.manual_seed(0)
        src, tgt = _model(3, seed=1, hidden=48), _model(4, seed=2, hidden=64)
        base = _base(3, 4, k=2, seed=3)
        g = torch.Generator().manual_seed(4)
        doc = torch.randint(0, VOCAB, (40,), generator=g).tolist()
        vals = {}
        for alpha in (0.0, 0.3):
            cfg = DistillConfig(distill_rank=4, continuation_len=8, anchor_alpha=alpha)
            torch.manual_seed(5)
            _p, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
            with torch.no_grad():
                for _a, b in lora.values():
                    b.normal_(0.0, 0.05)
            obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                               train_dev=torch.device("cpu"), rt_dtype=torch.float32, teacher_model=src)
            with torch.no_grad():
                vals[alpha] = (float(obj.loss(doc, 0)), float(obj.loss(doc, 0, pure_kl=True)))
                split = len(doc) - 8
                mapped = obj.map_cache(obj.source_layers(doc[:split], None), torch.arange(split))
                pos = torch.arange(split, len(doc))
                s = tgt(input_ids=torch.tensor([doc[split:]]), past_key_values=prefix_cache(mapped),
                        cache_position=pos, position_ids=pos[None], use_cache=True).logits[0]
                nat = tgt(input_ids=torch.tensor([doc])).logits[0, split:]
                anchor = float(full_forward_kl(nat, s))
        self.assertAlmostEqual(vals[0.0][0], vals[0.0][1], places=6)
        self.assertAlmostEqual(vals[0.3][1], vals[0.0][1], places=6)
        self.assertAlmostEqual(vals[0.3][0], vals[0.0][0] + 0.3 * anchor, places=5)


class TestRound4Config(unittest.TestCase):
    """Round 4 plumbing: '<model>+lora:<name>' resolves to the base pin; the decoder-LoRA / freeze-map / mlp-fusion
    configs validate; defaults leave the resume-state key unchanged."""

    def test_lora_name_and_configs(self):
        from kvt.distill import DistillConfig
        from kvt.registry import resolve

        self.assertEqual(resolve("1.7B+lora:FUSELORA1017"), resolve("1.7B"))
        DistillConfig(decoder_lora_rank=32, freeze_map=True)
        DistillConfig(adapter="mlp", distill_rank=1024, teacher="8B")
        self.assertEqual(DistillConfig().decoder_lora_rank, 0)
        self.assertFalse(DistillConfig().freeze_map)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestDecoderLoraMerge(unittest.TestCase):
    """kvt.reason_sft.add_lora starts exactly at the model (B = 0) and merge_lora of the saved factors reproduces the
    wrapped forward (the READER-LoRA eval path merges the best checkpoint into the decode model)."""

    def test_add_then_merge(self):
        import json as _json
        import tempfile
        from pathlib import Path

        from safetensors.torch import save_file

        from kvt.reason_sft import add_lora, merge_lora
        from test_distill_memory import VOCAB, _model

        m = _model(2, seed=11, hidden=48)
        ids = torch.randint(0, VOCAB, (1, 12), generator=torch.Generator().manual_seed(12))
        with torch.no_grad():
            ref = m(input_ids=ids).logits
        state = add_lora(m, 4, 4.0, 0.02, torch.device("cpu"))
        with torch.no_grad():
            torch.testing.assert_close(m(input_ids=ids).logits, ref)  # B = 0: unchanged
            for _a, b in state.values():
                b.normal_(0.0, 0.05)
            wrapped = m(input_ids=ids).logits
        m2 = _model(2, seed=11, hidden=48)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.lora.safetensors"
            save_file({f"{n}.A": a.detach().contiguous() for n, (a, b) in state.items()}
                      | {f"{n}.B": b.detach().contiguous() for n, (a, b) in state.items()}, str(path))
            path.with_suffix(".json").write_text(_json.dumps({"args": {"rank": 4, "alpha": 4.0}}))
            merge_lora(m2, path)
        with torch.no_grad():
            torch.testing.assert_close(m2(input_ids=ids).logits, wrapped, rtol=1e-4, atol=1e-4)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestDualExtend(unittest.TestCase):
    """kvt.fusion.DualPrefillModel extends its own [big ; small] cache (protocol B's 'full' split): prefill 20 tokens
    then extend by 10 == prefill all 30 at once (both parts), and the logits are the big model's."""

    def test_extend(self):
        from test_distill_memory import VOCAB, _model

        from kvt.cache_adapter import to_legacy_cache
        from kvt.fusion import DualPrefillModel

        big, small = _model(3, seed=21, hidden=48), _model(4, seed=22, hidden=64)
        dual = DualPrefillModel(big, small).eval()
        ids = torch.randint(0, VOCAB, (1, 30), generator=torch.Generator().manual_seed(23))
        with torch.no_grad():
            full = dual(input_ids=ids, use_cache=True, logits_to_keep=1)
            a = dual(input_ids=ids[:, :20], use_cache=True, logits_to_keep=1)
            pos = torch.arange(20, 30)
            b = dual(input_ids=ids[:, 20:], use_cache=True, logits_to_keep=1, past_key_values=a.past_key_values,
                     cache_position=pos, position_ids=pos[None])
            ref_logits = big(input_ids=ids).logits[:, -1:]
        lf, lb = to_legacy_cache(full.past_key_values), to_legacy_cache(b.past_key_values)
        self.assertEqual(len(lb), 7)
        for (k1, v1), (k2, v2) in zip(lf, lb, strict=True):
            torch.testing.assert_close(k1, k2, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b.logits, ref_logits, rtol=1e-4, atol=1e-4)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestSplitMask(unittest.TestCase):
    """split_at_context: the decode model runs a longer span natively (instruction + continuation) and the KL covers only
    the masked-in continuation rows; a mask of all ones over the plain continuation reproduces the plain loss."""

    def test_split_mask(self):
        from kvt.distill import DistillConfig, DocObjective, full_forward_kl, init_trainable, prefix_cache
        from test_distill_memory import VOCAB, _base, _model

        torch.manual_seed(0)
        src, tgt = _model(3, seed=1, hidden=48), _model(4, seed=2, hidden=64)
        base = _base(3, 4, k=2, seed=3)
        cfg = DistillConfig(distill_rank=4, continuation_len=8)
        _p, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        with torch.no_grad():
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=torch.device("cpu"), rt_dtype=torch.float32, teacher_model=src)
        doc = torch.randint(0, VOCAB, (40,), generator=torch.Generator().manual_seed(4)).tolist()
        with torch.no_grad():
            plain = float(obj.loss(doc, 0, pure_kl=True))
            obj.doc_conts, obj.doc_masks = [8], {0: torch.ones(8)}
            obj.teacher_memo.clear()
            self.assertAlmostEqual(float(obj.loss(doc, 0, pure_kl=True)), plain, places=6)
            # split 5 tokens earlier: decode side runs 13 tokens, KL over the last 8
            obj.doc_conts, obj.doc_masks = [13], {0: torch.cat([torch.zeros(5), torch.ones(8)])}
            obj.teacher_memo.clear()
            got = float(obj.loss(doc, 0, pure_kl=True))
            split = len(doc) - 13
            mapped = obj.map_cache(obj.source_layers(doc[:split], None), torch.arange(split))
            pos = torch.arange(split, len(doc))
            s = tgt(input_ids=torch.tensor([doc[split:]]), past_key_values=prefix_cache(mapped), cache_position=pos,
                    position_ids=pos[None], use_cache=True).logits[0][5:]
            t = src(input_ids=torch.tensor([doc])).logits[0, -8:]
            self.assertAlmostEqual(got, float(full_forward_kl(t, s)), places=5)
            self.assertNotAlmostEqual(got, plain, places=4)
