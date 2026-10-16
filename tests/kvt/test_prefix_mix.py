"""DistillStage.prefix_mix / DistillConfig.prefix_mix: mixed mapped-prefix lengths in one KVLingo fit.
Unset = every existing hash unchanged; set = hashed, shown in the slug, round-trips; docs truncated per doc; the batched
path (length-grouped chunks) equals the per-doc path within float tolerance (CPU, tiny models)."""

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
ROOT = Path(__file__).resolve().parents[2]


def _h(name):
    return importlib.import_module(name)


class PrefixMixConfigTest(unittest.TestCase):
    def _generic(self):
        from kvt.runconfig import RunConfig

        return RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_kvlingo.json").read_text()))

    def test_unset_keeps_hash(self):
        rc = self._generic()
        self.assertEqual(rc.run_hash(), "a11b3dc31fd7")
        self.assertNotIn("prefix_mix", rc.to_dict()["learned"])
        self.assertEqual(rc.stage_configs()[1].prefix_mix, ())

    def test_set_is_hashed_and_round_trips(self):
        from kvt.runconfig import RunConfig
        from kvt.sweeps import vary

        rc = vary(vary(vary(self._generic(), "learned.draw_len", 16384), "learned.context_len", 9216),
                  "learned.continuation", 1024)
        mix = vary(rc, "learned.prefix_mix", (1024, 8192))
        self.assertNotEqual(mix.run_hash(), rc.run_hash())
        self.assertIn("prefixes1024+8192", mix.slug())
        d = json.loads(json.dumps(mix.to_dict()))
        self.assertEqual(d["learned"]["prefix_mix"], [1024, 8192])
        self.assertEqual(RunConfig.from_dict(d).run_hash(), mix.run_hash())
        self.assertEqual(mix.stage_configs()[1].prefix_mix, (1024, 8192))

    def test_too_long_mix_refused(self):
        from kvt.distill import DistillConfig

        with self.assertRaises(ValueError):
            DistillConfig(distill_seq_len=2048, continuation_len=1024, prefix_mix=(1024, 2048))


class PrefixMixFitTest(unittest.TestCase):
    def _run(self, env, **kw):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h = _h("test_distill_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(6)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=6, eff_batch=4, eval_every=1, distill_docs=4, heldout_docs=2, distill_seq_len=48,
                            continuation_len=8, distill_rank=4, lr=1e-2, prefix_mix=(16, 40), stopping="early_stop",
                            lr_schedule="constant", es_patience=100, **kw)
        seen = []
        D = importlib.import_module("kvt.distill")
        orig = D.DocObjective.loss

        def spy(self_, doc, di, pure_kl=False):
            seen.append(len(doc))
            return orig(self_, doc, di, pure_kl)

        torch.manual_seed(0)
        with mock.patch("kvt.registry.load_model", lambda name, **k: SimpleNamespace(model=models[name],
                                                                                       tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **k: (docs[2:], docs[:2])), \
                mock.patch.object(D.DocObjective, "loss", spy), \
                mock.patch.dict(os.environ, {"KVT_RESUME": "off", **env}):
            art = distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                   config=cfg)
        return art, seen

    def test_docs_truncated_per_doc(self):
        _art, seen = self._run({})
        self.assertEqual(set(seen), {24, 48})  # prefix 16 + cont 8, prefix 40 + cont 8

    def test_batched_matches_per_doc(self):
        es = _h("test_early_stop")
        ref, _ = self._run({})
        bat, _ = self._run({"KVT_DISTILL_BATCH": "4", "KVT_DISTILL_EVAL_BATCH": "2"})
        self.assertTrue(es._same(ref, bat, 1e-4))
        ca, cb = json.loads(ref.metadata["distill_es_curve"]), json.loads(bat.metadata["distill_es_curve"])
        for k in ca:
            self.assertAlmostEqual(ca[k], cb[k], delta=1e-4 * max(1.0, abs(ca[k])))


if __name__ == "__main__":
    unittest.main()


class RepeatContinuationTest(unittest.TestCase):
    def test_repeat_span(self):
        from kvt.distill import repeat_continuation

        doc = list(range(100))
        out = repeat_continuation(doc, 10, 3)
        self.assertEqual(len(out), 100)
        self.assertEqual(out[:90], doc[:90])
        r = (3 * 2654435761) % (90 - 10 + 1)
        self.assertEqual(out[90:], doc[r:r + 10])
        short = repeat_continuation(list(range(14)), 10, 0)  # prefix 4 <= span 10: cyclic
        self.assertEqual(short[4:], [0, 1, 2, 3, 0, 1, 2, 3, 0, 1])

    def test_config_hash_and_fit(self):
        from kvt.runconfig import RunConfig
        from kvt.sweeps import vary

        rc = RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_kvlingo.json").read_text()))
        self.assertEqual(rc.run_hash(), "a11b3dc31fd7")
        rep = vary(rc, "learned.continuation_source", "repeat")
        self.assertNotEqual(rep.run_hash(), rc.run_hash())
        self.assertIn("cont128:repeat", rep.slug())
        self.assertEqual(RunConfig.from_dict(json.loads(json.dumps(rep.to_dict()))).run_hash(), rep.run_hash())
        self.assertEqual(rep.stage_configs()[1].continuation_source, "repeat")

    def test_fit_uses_repeated_docs(self):
        t = PrefixMixFitTest()
        _art, seen = t._run({}, continuation_source="repeat")
        self.assertEqual(set(seen), {24, 48})


class PolicyContinuationTest(unittest.TestCase):
    def test_config(self):
        from kvt.distill import DistillConfig
        from kvt.runconfig import RunConfig
        from kvt.sweeps import vary

        rc = RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_kvlingo.json").read_text()))
        pol = vary(rc, "learned.continuation_source", "policy")
        self.assertNotEqual(pol.run_hash(), rc.run_hash())
        self.assertIn("cont128:policy", pol.slug())
        self.assertEqual(pol.stage_configs()[1].continuation_source, "policy")
        with self.assertRaises(ValueError):
            DistillConfig(continuation_source="sampled")

    def test_fit_supervises_sampled_span(self):
        calls = []

        def fake(model, decode, prefixes, cont_len, *, seed):
            calls.append([list(p) for p in prefixes])
            return [[(i + j) % 5 for j in range(cont_len)] for i in range(len(prefixes))]

        seen_docs = []
        D = importlib.import_module("kvt.distill")
        orig = D.DocObjective.loss

        def spy(self_, doc, di, pure_kl=False):
            seen_docs.append(list(doc))
            return orig(self_, doc, di, pure_kl)

        with mock.patch("kvt.distill.policy_continuations", fake), mock.patch.object(D.DocObjective, "loss", spy):
            PrefixMixFitTest()._run({}, continuation_source="policy")
        self.assertEqual(len(calls), 1)
        prefixes = calls[0]
        self.assertEqual(sorted({len(p) for p in prefixes}), [16, 40])  # prefix_mix applied first
        for d in seen_docs:  # every supervised doc = one of the prefixes + its sampled span
            i = next(i for i, p in enumerate(prefixes) if d[:-8] == p)
            self.assertEqual(d[-8:], [(i + j) % 5 for j in range(8)])

    def test_store_reused(self):
        import tempfile

        from kvt.distill import policy_continuations

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"KVT_POLICY_STORE": tmp}):
            prefixes = [[1, 2, 3], [4, 5]]
            calls = []

            def gen(model, jobs, *, on_done, **k):
                for j in jobs:
                    calls.append(j.key)
                    on_done(j, [7, 8, 9, 10], False)

            with mock.patch("kvt.reason.generate", gen), mock.patch("torch.cuda.empty_cache", lambda: None), \
                    mock.patch("kvt.reason.is_looping", lambda out: False):
                a = policy_continuations(None, "8B", prefixes, 4, seed=0)
                b = policy_continuations(None, "8B", prefixes, 4, seed=0)
            self.assertEqual(a, [[7, 8, 9, 10]] * 2)
            self.assertEqual(a, b)
            self.assertEqual(sorted(calls), [0, 1])  # sampled once; the second call read the store

    def test_row_runs_through_loops_when_asked(self):
        from kvt.reason import LOOP_CHECK_EVERY, GenJob, _Row

        job = GenJob(key=0, seed=0, length=1, budget=4 * LOOP_CHECK_EVERY, start=lambda: None)
        with mock.patch("kvt.reason.is_looping", lambda out: True):
            stop = _Row(job, None)
            keep = _Row(job, None, stop_loops=False)
            n_stop = next(i for i in range(1, 10 ** 6) if stop.push(5, set()))
            n_keep = next(i for i in range(1, 10 ** 6) if keep.push(5, set()))
        self.assertEqual(n_stop, LOOP_CHECK_EVERY)
        self.assertEqual(n_keep, 4 * LOOP_CHECK_EVERY)
