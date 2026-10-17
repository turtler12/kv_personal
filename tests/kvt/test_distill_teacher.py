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
        for bad in ({"teacher_topk": 64}, {"loss_hidden": 1.0}, {"data": "traces"}):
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
