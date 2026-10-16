"""KVLingo stage 2 with the WHOLE linear map trained directly (DistillStage / DistillConfig adapter="full").

adapter unset keeps every run hash (pinned: the 1013 generic KVLingo config and the 1016 G2n8 config); "full" is hashed,
round-trips and reaches DistillConfig as trainable_rank 0; the fit is exactly the historical rank-0 path (bitwise on
CPU), starts at the ridge base (step-0 held-out KL == the rank-16 adapter's), only the per-layer W copies get
gradients, and the saved artifact is the trained W (folded linear maps, no mlp residual). CPU, tiny Qwen3 models."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]

# /root/r4/G2n8.json on the pod (rc-55454b9da9ab, fitted 2026-10-16 before adapter="full" existed): its hash must hold
G2N8 = {
    "method": "ridge_distill",
    "base": {"corpus": "domain:generic-mix", "n_train": 200, "n_select": 32, "context_len": 32768, "stride": 16,
             "draw_len": 0, "scan_limit": 160000, "extra_pool": "", "reseed": 0, "chat_wrap": False, "dedupe": False},
    "learned_kind": "DistillStage",
    "learned": {"n_train": 1280, "n_heldout": 100, "context_len": 12288, "draw_len": 0, "steps": 640, "rank": 16,
                "continuation": 4096, "eff_batch": 8, "lr": 0.0003, "weight_decay": 0.0, "warmup_frac": 0.05,
                "grad_clip": 1.0, "init_std": 0.02, "eval_every": 5, "train_means": False, "teacher_topk": None,
                "loss_kl": 1.0, "loss_attn_out": 0.0, "loss_attn_map": 0.0, "loss_hidden": 0.0, "loss_every": 1,
                "max_train_docs": None, "lr_schedule": "constant", "stopping": "early_stop", "es_patience": 4,
                "doc_overlap": "allow", "data": "reasoning:generic-selfstudy", "continuation_source": "policy",
                "continuation_mode": "natural"},
    "ridge_lambda": 0.01, "k_candidates": [1, 2, 4], "kv_nu": 8, "kv_center_ridge": False, "seed": 0,
    "store_tag": "kv-n1280-L12k-st640-e4ca45fc", "legacy_id": "", "legacy_v1_doc_order": False,
}


def _h(name):
    return importlib.import_module(name)


class ConfigTest(unittest.TestCase):
    def _rcs(self):
        from kvt.runconfig import RunConfig

        return {"55454b9da9ab": RunConfig.from_dict(json.loads(json.dumps(G2N8))),
                "a11b3dc31fd7": RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_kvlingo.json").read_text()))}

    def test_unset_keeps_hashes(self):
        for want, rc in self._rcs().items():
            self.assertEqual(rc.run_hash(), want)
            self.assertNotIn("adapter", rc.to_dict()["learned"])
            self.assertNotIn("adapter", rc.slug())
            self.assertEqual(rc.stage_configs()[1].adapter, "linear")
            self.assertEqual(rc.stage_configs()[1].trainable_rank, rc.learned.rank)

    def test_full_is_hashed_and_round_trips(self):
        from kvt.runconfig import RunConfig
        from kvt.sweeps import vary

        for rc in self._rcs().values():
            full = vary(rc, "learned.adapter", "full")
            self.assertNotEqual(full.run_hash(), rc.run_hash())
            self.assertNotEqual(full.calib_key(), rc.calib_key())  # the store tag hashes the whole learned stage
            self.assertIn(f"rank{rc.learned.rank} adapter:full cont", full.slug())
            d = json.loads(json.dumps(full.to_dict()))
            self.assertEqual(d["learned"]["adapter"], "full")
            self.assertEqual(RunConfig.from_dict(d).run_hash(), full.run_hash())
            dc = full.stage_configs()[1]
            self.assertEqual((dc.adapter, dc.trainable_rank, dc.distill_rank), ("full", 0, rc.learned.rank))
            # the declared coupling of the 1016 configs: a full-rank map at a smaller lr
            lr = vary(full, "learned.lr", 1e-4)
            self.assertEqual(lr.stage_configs()[1].lr, 1e-4)
            self.assertNotEqual(lr.run_hash(), full.run_hash())

    def test_invalid_refused(self):
        from kvt.distill import DistillConfig

        with self.assertRaises(ValueError):
            DistillConfig(adapter="full", distill_alpha=16.0)
        with self.assertRaises(ValueError):
            DistillConfig(adapter="fullrank")
        self.assertEqual(DistillConfig(adapter="full").trainable_rank, 0)
        self.assertEqual(DistillConfig().trainable_rank, 16)
        self.assertEqual(DistillConfig(adapter="mlp", distill_rank=5).trainable_rank, 5)

    def test_resume_key(self):
        from kvt.distill import DistillConfig, distill_resume_state

        base = _h("test_distill_memory")._base(3, 4, k=2, seed=3)
        kw = dict(docs=[[1, 2, 3]], n_train=1, dtype="float32", device="cpu")
        lin = distill_resume_state("S", "T", base, cfg=DistillConfig(), **kw)
        full = distill_resume_state("S", "T", base, cfg=DistillConfig(adapter="full"), **kw)
        self.assertNotIn("adapter", lin.fields["cfg"])
        self.assertEqual(full.fields["cfg"]["adapter"], "full")
        self.assertNotEqual(lin.dir, full.dir)


class FullFitTest(unittest.TestCase):
    def _models(self):
        h = _h("test_distill_memory")
        return h, {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}

    def _run(self, **kw):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h, models = self._models()
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (40,), generator=g).tolist() for _ in range(6)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(**{**dict(steps=6, eff_batch=2, eval_every=1, distill_docs=4, heldout_docs=2,
                                      distill_seq_len=40, continuation_len=8, distill_rank=4, lr=1e-2,
                                      stopping="early_stop", lr_schedule="constant", es_patience=100), **kw})
        torch.manual_seed(0)
        with mock.patch("kvt.registry.load_model", lambda name, **k: SimpleNamespace(model=models[name],
                                                                                       tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **k: (docs[2:], docs[:2])), \
                mock.patch.dict(os.environ, {"KVT_RESUME": "off"}):
            art = distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                   config=cfg)
        return art, base, models

    def test_full_is_the_rank0_path_starts_at_base_and_trains(self):
        from kvt.mapper import load_mapper_artifact, save_mapper_artifact

        lin, _b, _m = self._run()                     # rank-4 linear adapter (unchanged path)
        rank0, _b, _m = self._run(distill_rank=0)     # the historical full-coef path
        art, base, _m = self._run(adapter="full", lr=1e-3)
        full_hi, _b, _m = self._run(adapter="full")   # same lr as rank0 -> must equal it bitwise
        c_lin, c_full = json.loads(lin.metadata["distill_es_curve"]), json.loads(art.metadata["distill_es_curve"])
        self.assertEqual(c_full["0"], c_lin["0"])     # step 0 is exactly the ridge base
        self.assertLess(min(c_full.values()), c_full["0"])  # and it trains
        self.assertEqual(json.loads(full_hi.metadata["distill_es_curve"]), json.loads(rank0.metadata["distill_es_curve"]))
        for a, b in zip(full_hi.layer_maps, rank0.layer_maps):
            for x, y in zip((*a.key_maps, *a.value_maps), (*b.key_maps, *b.value_maps)):
                self.assertTrue(torch.equal(x.weights, y.weights))
        self.assertEqual(art.metadata["distill_adapter"], "full")
        self.assertEqual(art.metadata["distill_rank"], "0")
        n_w = sum(int(hm.weights.numel()) for lm in base.layer_maps for hm in (*lm.key_maps, *lm.value_maps))
        self.assertEqual(int(art.metadata["distill_trainable_params"]), n_w)
        self.assertEqual(float(art.metadata["distill_best_heldout_kl"]), min(c_full.values()))
        self.assertNotIn("distill_adapter", lin.metadata)
        self.assertNotIn("distill_adapter", rank0.metadata)
        self.assertFalse(art.has_mlp)
        moved = 0
        for lm, bm in zip(art.layer_maps, base.layer_maps):  # every W moved; means (zero / frozen) unchanged
            for a, b in zip((*lm.key_maps, *lm.value_maps), (*bm.key_maps, *bm.value_maps)):
                self.assertEqual(a.weights.shape, b.weights.shape)
                self.assertTrue(torch.equal(a.y_mean, b.y_mean) and torch.equal(a.x_mean, b.x_mean))
                moved += not torch.equal(a.weights, b.weights)
        self.assertEqual(moved, sum(len(lm.key_maps) + len(lm.value_maps) for lm in base.layer_maps))
        with tempfile.TemporaryDirectory() as tmp:  # the usual linear artifact format
            save_mapper_artifact(art, Path(tmp) / "m.safetensors")
            back = load_mapper_artifact(Path(tmp) / "m.safetensors")
        self.assertEqual(back.digest(), art.digest())

    def test_other_adapters_bitwise_unchanged(self):
        """Fitted artifacts (digest = weights + metadata) pinned with the code BEFORE adapter='full' (HEAD 964d1be1)."""
        want = {"linear": ({}, "a8562b5e42bbf04b"), "mlp": ({"adapter": "mlp"}, "02654d545f419840"),
                "rank0": ({"distill_rank": 0}, "79c729519cd53c02"), "alpha": ({"distill_alpha": 8.0}, "f5064dcc79aebc68")}
        for name, (kw, digest) in want.items():
            self.assertEqual(self._run(**kw)[0].digest()[:16], digest, name)

    def test_only_w_gets_gradients(self):
        from kvt.distill import DistillConfig, DocObjective, init_trainable

        h, models = self._models()
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(adapter="full", continuation_len=8)
        for m in models.values():
            for p in m.parameters():
                p.requires_grad_(False)
        params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        self.assertEqual(lora, {})
        self.assertEqual(len(params), 2 * len(base.layer_maps))  # one W per layer and kind
        from kvt.distill import reconstruct_layer_affine

        for li, lm in enumerate(base.layer_maps):
            for kind, hms in (("key", lm.key_maps), ("value", lm.value_maps)):
                self.assertTrue(torch.equal(coefs[(li, kind)].detach(), reconstruct_layer_affine(hms)[1].float()))
                self.assertTrue(coefs[(li, kind)].requires_grad)
                self.assertFalse(any(t.requires_grad for t in means[(li, kind)]))
        obj = DocObjective(models["S"], models["T"], base, cfg, coefs=coefs, lora=lora, means=means, teacher=None,
                           plc=None, train_dev=torch.device("cpu"), rt_dtype=torch.float32)
        self.assertEqual(obj.rank, 0)
        doc = torch.randint(0, h.VOCAB, (40,), generator=torch.Generator().manual_seed(1)).tolist()
        obj.loss(doc, 0).backward()
        self.assertTrue(all(p.grad is not None and float(p.grad.abs().max()) > 0 for p in params))
        self.assertTrue(all(p.grad is None for m in models.values() for p in m.parameters()))


if __name__ == "__main__":
    unittest.main()
