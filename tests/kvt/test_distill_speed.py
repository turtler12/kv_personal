"""The KVLingo speed knobs (kvt/distill.py DocObjective) change nothing: with every knob on, the distilled artifact
(and its held-out KL curve) is bitwise the default path's (CPU, float32, tiny models; tests/kvt/test_early_stop.py
fixtures). Knobs: KVT_TEACHER_MEMO_GPU_GB, KVT_HELDOUT_SRC_CACHE_GB, KVT_DISTILL_RECOMPUTE=0, the 1-pass memo policy,
token ids uploaded once."""

import importlib
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _helpers(name: str):
    return importlib.import_module(name)


SPEED = {"KVT_TEACHER_MEMO_GPU_GB": "4", "KVT_HELDOUT_SRC_CACHE_GB": "4", "KVT_DISTILL_RECOMPUTE": "0"}


class DistillSpeedKnobsTest(unittest.TestCase):
    def _run(self, env: dict, *, steps: int, **cfg_kw):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h = _helpers("test_distill_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (40,), generator=g).tolist() for _ in range(6)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=steps, eff_batch=2, eval_every=1, distill_docs=4, heldout_docs=2, distill_seq_len=40,
                            continuation_len=8, distill_rank=4, lr=1e-2, **cfg_kw)
        torch.manual_seed(0)
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name],
                                                                                        tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
                mock.patch.dict(os.environ, {"KVT_RESUME": "off", **env}):
            return distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                    config=cfg)

    def _same(self, **kw) -> None:
        ref = self._run({}, **kw)
        fast = self._run(SPEED, **kw)
        self.assertEqual(fast.digest(), ref.digest())
        self.assertEqual(fast.metadata, ref.metadata)  # incl. the held-out KL curve (early stop)

    def test_one_pass_run_bitwise(self) -> None:
        """steps x eff_batch <= n_train: training docs never memoised (1 pass)."""
        self._same(steps=2)

    def test_multi_pass_run_bitwise(self) -> None:
        """docs revisited: training teachers memoised (GPU budget first)."""
        self._same(steps=6)

    def test_early_stop_bitwise(self) -> None:
        self._same(steps=6, stopping="early_stop", lr_schedule="constant", es_patience=100)

    def test_caches_are_used(self) -> None:
        import kvt.distill as D

        seen = {}
        orig = D.DocObjective._source_layers

        def spy(self_, prefix, di):
            seen[di] = seen.get(di, 0) + 1
            return orig(self_, prefix, di)

        with mock.patch.object(D.DocObjective, "_source_layers", spy):
            self._run(SPEED, steps=4, stopping="early_stop", lr_schedule="constant", es_patience=100)
        self.assertEqual(seen.get(4), 1)  # held-out doc 0 (di = n_train = 4): computed once over 5 checks
        self.assertEqual(seen.get(5), 1)


if __name__ == "__main__":
    unittest.main()


class DistillBatchTest(unittest.TestCase):
    """KVT_DISTILL_BATCH / KVT_DISTILL_EVAL_BATCH: several equal-length docs per forward give the per-doc result up to
    float tolerance (map weights and the held-out KL curve), incl. with the cache knobs on."""

    def _pair(self, env: dict, **kw):
        t = DistillSpeedKnobsTest()
        ref = t._run({}, **kw)
        bat = t._run(env, **kw)
        return ref, bat

    def _close(self, a, b, tol: float) -> None:
        es = _helpers("test_early_stop")
        self.assertTrue(es._same(a, b, tol), "batched map differs beyond tolerance")
        ca, cb = json.loads(a.metadata.get("distill_es_curve", "{}")), json.loads(b.metadata.get("distill_es_curve", "{}"))
        self.assertEqual(sorted(ca), sorted(cb))
        for k in ca:
            self.assertAlmostEqual(ca[k], cb[k], delta=tol * max(1.0, abs(ca[k])))

    def test_batched_training_and_checks(self) -> None:
        ref, bat = self._pair({"KVT_DISTILL_BATCH": "2", "KVT_DISTILL_EVAL_BATCH": "2"}, steps=6,
                              stopping="early_stop", lr_schedule="constant", es_patience=100)
        self._close(ref, bat, 1e-4)

    def test_batched_with_cache_knobs(self) -> None:
        ref, bat = self._pair({**SPEED, "KVT_DISTILL_BATCH": "2", "KVT_DISTILL_EVAL_BATCH": "2"}, steps=6,
                              stopping="early_stop", lr_schedule="constant", es_patience=100)
        self._close(ref, bat, 1e-4)

    def test_batch_one_is_the_per_doc_path(self) -> None:
        ref, bat = self._pair({"KVT_DISTILL_BATCH": "1"}, steps=4)
        self.assertEqual(bat.digest(), ref.digest())
