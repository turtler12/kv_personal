"""KVLingo non-linear residual adapter (DistillStage / DistillConfig adapter="mlp"; kvt.mapper.MlpResidual).

Linear maps are untouched (digest, saved file and mapped outputs pinned to the pre-mlp code); adapter unset keeps every
run hash; the mlp fit starts exactly at the ridge base (step-0 held-out KL == the linear adapter's), gradients reach
U, b1 and V, and the saved artifact round-trips (load -> apply == the in-training apply). CPU, tiny Qwen3 models."""

import hashlib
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

# Pinned with the code BEFORE the mlp adapter existed (git HEAD 2c55db7d): test_distill_memory._base(3, 4, k=2, seed=3)
LINEAR_DIGEST = "900c2431d8eeed23eb0795f9fe15ded65f63184b1cb79a6e465870cf4f35db88"
LINEAR_OUT_SHA = "fa275c80f4861913"


def _h(name):
    return importlib.import_module(name)


def _src(seed=11, n_layers=3, seq=9):
    h = _h("test_distill_memory")
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(1, h.N_KV, seq, h.HEAD_DIM, generator=g), torch.randn(1, h.N_KV, seq, h.HEAD_DIM, generator=g))
            for _ in range(n_layers)]


class ConfigTest(unittest.TestCase):
    def _generic(self):
        from kvt.runconfig import RunConfig

        return RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_kvlingo.json").read_text()))

    def test_unset_keeps_hash(self):
        rc = self._generic()
        self.assertEqual(rc.run_hash(), "a11b3dc31fd7")
        self.assertNotIn("adapter", rc.to_dict()["learned"])
        self.assertNotIn("adapter", rc.slug())
        self.assertEqual(rc.stage_configs()[1].adapter, "linear")

    def test_set_is_hashed_and_round_trips(self):
        from kvt.runconfig import RunConfig
        from kvt.sweeps import vary

        rc = self._generic()
        mlp = vary(rc, "learned.adapter", "mlp")
        self.assertNotEqual(mlp.run_hash(), rc.run_hash())
        self.assertIn(f"rank{rc.learned.rank} adapter:mlp cont", mlp.slug())
        d = json.loads(json.dumps(mlp.to_dict()))
        self.assertEqual(d["learned"]["adapter"], "mlp")
        self.assertEqual(RunConfig.from_dict(d).run_hash(), mlp.run_hash())
        self.assertEqual(mlp.stage_configs()[1].adapter, "mlp")
        self.assertEqual(mlp.stage_configs()[1].distill_rank, rc.learned.rank)

    def test_train_means_in_slug(self):
        from kvt.sweeps import vary

        rc = self._generic()
        self.assertNotIn("means:trained", rc.slug())
        tm = vary(rc, "learned.train_means", True)
        self.assertIn(f"rank{rc.learned.rank} means:trained cont", tm.slug())
        self.assertNotEqual(tm.run_hash(), rc.run_hash())

    def test_invalid_refused(self):
        from kvt.distill import DistillConfig

        with self.assertRaises(ValueError):
            DistillConfig(adapter="relu")
        with self.assertRaises(ValueError):
            DistillConfig(adapter="mlp", distill_rank=0)
        with self.assertRaises(ValueError):
            DistillConfig(adapter="mlp", distill_alpha=16.0)

    def test_resume_key_unchanged_for_linear(self):
        from kvt.distill import DistillConfig, distill_resume_state

        h = _h("test_distill_memory")
        base = h._base(3, 4, k=2, seed=3)
        kw = dict(docs=[[1, 2, 3]], n_train=1, dtype="float32", device="cpu")
        lin = distill_resume_state("S", "T", base, cfg=DistillConfig(), **kw)
        mlp = distill_resume_state("S", "T", base, cfg=DistillConfig(adapter="mlp"), **kw)
        self.assertNotIn("adapter", lin.fields["cfg"])
        self.assertEqual(mlp.fields["cfg"]["adapter"], "mlp")
        self.assertNotEqual(lin.dir, mlp.dir)


class LinearUnchangedTest(unittest.TestCase):
    def test_linear_artifact_bit_identical(self):
        from kvt.mapper import _artifact_json, load_mapper_artifact, map_source_cache_to_target_cache, \
            save_mapper_artifact

        base = _h("test_distill_memory")._base(3, 4, k=2, seed=3)
        self.assertEqual(base.digest(), LINEAR_DIGEST)
        self.assertFalse(base.has_mlp)
        for lm in _artifact_json(base)["layer_maps"]:
            self.assertEqual(set(lm), {"target_layer", "source_layers", "key_heads", "value_heads"})
        with tempfile.TemporaryDirectory() as tmp:
            save_mapper_artifact(base, Path(tmp) / "m.safetensors")
            art = load_mapper_artifact(Path(tmp) / "m.safetensors")
        self.assertEqual(art.digest(), LINEAR_DIGEST)
        self.assertTrue(all(lm.key_mlp is None and lm.value_mlp is None for lm in art.layer_maps))
        out = map_source_cache_to_target_cache(_src(), art, source_rope=None, target_rope=None)
        sha = hashlib.sha256(b"".join(t.numpy().tobytes() for l in out for t in (l.keys, l.values))).hexdigest()
        self.assertEqual(sha[:16], LINEAR_OUT_SHA)


def _with_mlp(base, hidden=5, seed=4, v_scale=0.3):
    """``base`` + random mlp residuals on every layer and kind."""
    from dataclasses import replace

    from kvt.mapper import MlpResidual

    g = torch.Generator().manual_seed(seed)
    maps = []
    for lm in base.layer_maps:
        in_f = int(lm.key_maps[0].weights.shape[0])
        out_f = len(lm.key_maps) * base.head_dim
        mk = lambda: MlpResidual(up=torch.randn(in_f, hidden, generator=g) / in_f ** 0.5,  # noqa: E731
                                 bias=0.1 * torch.randn(hidden, generator=g),
                                 down=v_scale * torch.randn(hidden, out_f, generator=g))
        maps.append(replace(lm, key_mlp=mk(), value_mlp=mk()))
    return replace(base, layer_maps=tuple(maps))


class MlpArtifactTest(unittest.TestCase):
    def test_apply_matches_reference_and_round_trips(self):
        from kvt.mapper import _concat_source_features, load_mapper_artifact, map_source_cache_to_target_cache, \
            save_mapper_artifact

        base = _h("test_distill_memory")._base(3, 4, k=2, seed=3)
        art = _with_mlp(base)
        self.assertTrue(art.has_mlp)
        self.assertNotEqual(art.digest(), base.digest())
        src = _src()
        lin = map_source_cache_to_target_cache(src, base, source_rope=None, target_rope=None)
        out = map_source_cache_to_target_cache(src, art, source_rope=None, target_rope=None)
        layers = [SimpleNamespace(keys=k, values=v) for k, v in src]
        for lm, lo, mo in zip(sorted(art.layer_maps, key=lambda m: m.target_layer), lin, out):
            for kind, mlp, maps, lt, mt in (("key", lm.key_mlp, lm.key_maps, lo.keys, mo.keys),
                                            ("value", lm.value_mlp, lm.value_maps, lo.values, mo.values)):
                x = _concat_source_features(layers, lm.source_layers, source_kv_heads=art.source_kv_heads,
                                            head_dim=art.head_dim, positions=None, source_rope=None, kind=kind)
                ref = torch.nn.functional.gelu((x - maps[0].x_mean) @ mlp.up + mlp.bias) @ mlp.down  # [1, s, n_kv*d]
                ref = ref.view(1, x.shape[1], len(maps), art.head_dim).permute(0, 2, 1, 3)
                torch.testing.assert_close(mt, lt + ref, rtol=1e-5, atol=1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            save_mapper_artifact(art, Path(tmp) / "m.safetensors")
            back = load_mapper_artifact(Path(tmp) / "m.safetensors")
            bf = load_mapper_artifact(Path(tmp) / "m.safetensors", dtype=torch.bfloat16)
        self.assertEqual(back.digest(), art.digest())
        again = map_source_cache_to_target_cache(src, back, source_rope=None, target_rope=None)
        for a, b in zip(out, again):
            self.assertTrue(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values))
        self.assertEqual(bf.layer_maps[0].key_mlp.up.dtype, torch.bfloat16)

    def test_packed_runtime_refuses_mlp(self):
        from kvt.mapper import pack_linear_mapper

        art = _with_mlp(_h("test_distill_memory")._base(3, 4, k=2, seed=3))
        with self.assertRaises(ValueError):
            pack_linear_mapper(art, device="cpu")

    def test_trace_fold_carries_mlp(self):
        from kvt.distill import DistillConfig, init_trainable
        from kvt.reason_distill import fold_lora

        base = _h("test_distill_memory")._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(adapter="mlp", distill_rank=3)
        torch.manual_seed(0)
        _p, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        art = fold_lora(base, coefs, lora, means, None, rank=3, alpha=None, adapter="mlp")
        self.assertTrue(all(lm.key_mlp is not None and lm.key_mlp.hidden == 3 for lm in art.layer_maps))
        for lm, bm in zip(art.layer_maps, base.layer_maps):  # W0 kept unfolded
            self.assertTrue(torch.equal(lm.key_maps[0].weights, bm.key_maps[0].weights))


class MlpFitTest(unittest.TestCase):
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
        return art, base, models, docs, cfg

    def test_starts_at_base_trains_and_round_trips(self):
        from kvt.distill import DocObjective, init_trainable
        from kvt.mapper import load_mapper_artifact, map_source_cache_to_target_cache, save_mapper_artifact
        from kvt.modeling import QwenRotaryAdapter

        lin, _b, _m, _d, _c = self._run()
        art, base, models, docs, cfg = self._run(adapter="mlp")
        c_lin, c_mlp = json.loads(lin.metadata["distill_es_curve"]), json.loads(art.metadata["distill_es_curve"])
        self.assertEqual(c_mlp["0"], c_lin["0"])  # V = 0: step 0 is exactly the ridge base (bitwise on CPU)
        self.assertLess(min(c_mlp.values()), c_mlp["0"])  # and it trains
        self.assertEqual(art.metadata["distill_adapter"], "mlp")
        self.assertEqual(art.metadata["distill_mlp_hidden"], "4")
        self.assertNotIn("distill_adapter", lin.metadata)
        self.assertEqual(float(art.metadata["distill_best_heldout_kl"]), min(c_mlp.values()))
        z0 = json.loads(art.metadata["distill_mlp_z_init"])
        self.assertEqual(set(z0), {"key", "value"})
        self.assertGreater(z0["key"]["z_std"], 0.0)
        json.loads(art.metadata["distill_mlp_z_best"])
        self.assertTrue(art.has_mlp)
        self.assertFalse(lin.has_mlp)
        for lm, bm in zip(art.layer_maps, base.layer_maps):  # W0 is frozen: head maps == the base's
            self.assertTrue(torch.equal(lm.value_maps[1].weights, bm.value_maps[1].weights))
            self.assertGreater(float(lm.key_mlp.down.abs().max()), 0.0)  # V trained away from 0

        # the in-training apply (DocObjective.map_layer with the trained U, b1, V) == load -> apply of the saved file
        with tempfile.TemporaryDirectory() as tmp:
            save_mapper_artifact(art, Path(tmp) / "m.safetensors")
            back = load_mapper_artifact(Path(tmp) / "m.safetensors")
        self.assertEqual(back.digest(), art.digest())
        _p, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        for lm in art.layer_maps:
            for kind, mlp in (("key", lm.key_mlp), ("value", lm.value_mlp)):
                for t, val in zip(lora[(lm.target_layer, kind)], (mlp.up, mlp.bias, mlp.down)):
                    t.data.copy_(val)
        obj = DocObjective(models["S"], models["T"], base, cfg, coefs=coefs, lora=lora, means=means, teacher=None,
                           plc=None, train_dev=torch.device("cpu"), rt_dtype=torch.float32)
        prefix = docs[0][:32]
        src_layers = obj.source_layers(prefix)
        pos = torch.arange(len(prefix))
        with torch.no_grad():
            train_out = obj.map_cache(src_layers, pos)
        ref = map_source_cache_to_target_cache([(l.keys, l.values) for l in src_layers], back, positions=pos,
                                               source_rope=None, target_rope=QwenRotaryAdapter(models["T"]))
        for (k, v), l in zip(train_out, ref):
            torch.testing.assert_close(l.keys, k, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(l.values, v, rtol=1e-5, atol=1e-5)

    def test_gradients_reach_u_b1_v(self):
        from kvt.distill import DistillConfig, DocObjective, init_trainable

        h, models = self._models()
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(adapter="mlp", distill_rank=4, continuation_len=8)
        torch.manual_seed(0)
        params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
        self.assertEqual(len(params), 4 * 2 * 3)  # (U, b1, V) per layer and kind
        u, b1, v = lora[(0, "key")]
        self.assertEqual((tuple(u.shape), tuple(b1.shape), tuple(v.shape)),
                         ((2 * h.N_KV * h.HEAD_DIM, 4), (4,), (4, h.N_KV * h.HEAD_DIM)))
        self.assertEqual(float(v.detach().abs().max()), 0.0)
        obj = DocObjective(models["S"], models["T"], base, cfg, coefs=coefs, lora=lora, means=means, teacher=None,
                           plc=None, train_dev=torch.device("cpu"), rt_dtype=torch.float32)
        doc = torch.randint(0, h.VOCAB, (40,), generator=torch.Generator().manual_seed(1)).tolist()
        obj.loss(doc, 0).backward()
        self.assertGreater(float(v.grad.abs().max()), 0.0)  # at init only V moves (gelu(z) V with V = 0)
        with torch.no_grad():
            for (_u, _b, vv) in lora.values():
                vv.normal_(0, 0.1)
        for p in params:
            p.grad = None
        obj.loss(doc, 0).backward()
        self.assertGreater(float(u.grad.abs().max()), 0.0)
        self.assertGreater(float(b1.grad.abs().max()), 0.0)
        self.assertGreater(float(v.grad.abs().max()), 0.0)


class TrainMeansBestTest(unittest.TestCase):
    """train_means=True (the output-bias control): the returned best checkpoint carries ITS means, not the last
    step's. lr so large that every step worsens the held-out KL -> best = the base -> means == the base's."""

    def test_best_checkpoint_means(self):
        t = MlpFitTest()
        art, base, _m, _d, _c = t._run(train_means=True, lr=3.0, steps=4)
        self.assertEqual(json.loads(art.metadata["distill_es_best_step"]), 0)
        for lm, bm in zip(art.layer_maps, base.layer_maps):
            for a, b in zip((*lm.key_maps, *lm.value_maps), (*bm.key_maps, *bm.value_maps)):
                self.assertTrue(torch.equal(a.y_mean, b.y_mean))
        moved, _b, _m, _d, _c = t._run(train_means=True, lr=1e-2, steps=4)  # trains: best > 0, means moved
        self.assertGreater(json.loads(moved.metadata["distill_es_best_step"]), 0)
        self.assertFalse(torch.equal(moved.layer_maps[0].key_maps[0].y_mean, base.layer_maps[0].key_maps[0].y_mean))


class MlpResumeTest(unittest.TestCase):
    """An mlp fit crashed after a held-out check resumes to exactly the uninterrupted result (incl. z metadata)."""

    def test_crash_resumes_bitwise(self):
        from kvt.resume import SimulatedCrash

        t = _h("test_resume").DistillResumeTest()
        t.setUp()
        try:
            kw = {"adapter": "mlp", "stopping": "early_stop", "lr_schedule": "constant", "es_patience": 100}
            ref, _ = t._run(**kw)
            with self.assertRaises(SimulatedCrash):
                t._run(crash="distill:step4", **kw)
            art, n = t._run(**kw)
            self.assertEqual(n["steps"], 9 - 4)
            self.assertEqual(art.digest(), ref.digest())
            self.assertEqual(art.metadata, ref.metadata)
            self.assertTrue(art.has_mlp)
        finally:
            t.tearDown()


if __name__ == "__main__":
    unittest.main()
