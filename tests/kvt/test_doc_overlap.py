"""1013 sweep §4.1: learned-stage docs MAY overlap the base docs (``doc_overlap="allow"``), HeteroFold lr warmup, and the
generic §3.1 run configs.

* ``disjoint_docs(overlap="allow")`` = the first n_heldout + n_train eligible docs of the corpus in key order (held-out
  block first), base docs included; ``"exclude"`` (default) unchanged: the same order minus the base docs.
* HeteroFold and KVLingo get IDENTICAL held-out / train lists from the generic configs (same corpus, length, order).
* New fields at their defaults keep every pinned campaign hash (legacy_fits_1006.tsv) and the pre-change records.
* HeteroFold ``warmup_frac``: lr = lr * min(1, (step+1)/warmup) per layer (== distill._cosine_lr "constant"); 0 = the
  historical constant lr (optimizer param groups untouched).
"""

from __future__ import annotations

import dataclasses
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

from kvt import calibration as cal  # noqa: E402
from kvt.runconfig import RunConfig, from_learn_args  # noqa: E402
from kvt.task_configs import generic_configs  # noqa: E402

# A toy corpus in selection-key order: doc i has length LENS[i] and distinct tokens (identity prefix = i).
LENS = [40_000 if i % 7 == 0 else (2_000 if i % 3 else 500) for i in range(400)]
CORPUS = [[i] * n for i, n in enumerate(LENS)]


def _fake_select(spec, tokenizer):
    """select_calibration_tokens on CORPUS: the first train+selection docs reaching max(L, draw), truncated to L."""
    elig = max(spec.sequence_length, spec.draw_length)
    docs = [d[: spec.sequence_length] for d in CORPUS if len(d) >= elig]
    req = spec.train_sequences + spec.selection_prompts
    if len(docs) < req:
        raise ValueError("corpus exhausted")
    return docs[: spec.train_sequences], docs[spec.train_sequences:req]


class TestDisjointDocsOverlap(unittest.TestCase):
    SPEC = cal.fineweb_at(32768, stride=16, train_sequences=20, selection_prompts=4, scan_limit=160_000)

    def _draw(self, overlap):
        with mock.patch.object(cal, "select_calibration_tokens", _fake_select):
            return cal.disjoint_docs(self.SPEC, None, length=1024, n_train=30, n_heldout=10, heldout_first=True,
                                     overlap=overlap)

    def test_allow_is_key_order_with_base_docs(self) -> None:
        tr, ho = self._draw("allow")
        first = [d[:1024] for d in CORPUS if len(d) >= 1024][:40]
        self.assertEqual(ho, first[:10])
        self.assertEqual(tr, first[10:40])
        base_ids = {d[0] for d in (*_fake_select(self.SPEC, None)[0], *_fake_select(self.SPEC, None)[1])}
        self.assertTrue(base_ids & {d[0] for d in (*tr, *ho)})  # overlap really happens in this corpus

    def test_exclude_unchanged(self) -> None:
        tr, ho = self._draw("exclude")
        base_ids = {d[0] for d in (*_fake_select(self.SPEC, None)[0], *_fake_select(self.SPEC, None)[1])}
        ref = [d[:1024] for d in CORPUS if len(d) >= 1024 and d[0] not in base_ids][:40]
        self.assertEqual((ho, tr), (ref[:10], ref[10:40]))
        with self.assertRaises(ValueError):
            self._draw("maybe")

    def test_heldout_last_split(self) -> None:
        with mock.patch.object(cal, "select_calibration_tokens", _fake_select):
            tr, ho = cal.disjoint_docs(self.SPEC, None, length=1024, n_train=30, n_heldout=10, overlap="allow")
        first = [d[:1024] for d in CORPUS if len(d) >= 1024][:40]
        self.assertEqual((tr, ho), (first[:30], first[30:]))


class TestGenericConfigs(unittest.TestCase):
    # Pinned (sweeps/1013_generic_*.json): a change here re-keys the sweep's mappers -- update deliberately.
    PINNED = {"ridge": "9e9550b4a812", "heterofold": "aba17df13c7f", "kvlingo": "a11b3dc31fd7"}

    def test_fields_and_hashes(self) -> None:
        rcs = generic_configs()
        for name, rc in rcs.items():
            self.assertEqual(rc.run_hash(), self.PINNED[name], name)
            d = json.loads(json.dumps(rc.to_dict()))
            again = RunConfig.from_dict(d)
            self.assertEqual((again.run_hash(), again.calib_key(), again.learned, again.base, again.seed),
                             (rc.run_hash(), rc.calib_key(), rc.learned, rc.base, rc.seed))
            disk = _HERE.parents[1] / "sweeps" / f"1013_generic_{name}.json"
            if disk.exists():
                self.assertEqual(json.loads(disk.read_text())["run_hash"], rc.run_hash(), disk)
        self.assertEqual({rc.base for rc in rcs.values()}.__len__(), 1)  # identical stage-1 docs for all three
        self.assertIsNone(rcs["ridge"].seed)
        self.assertEqual((rcs["heterofold"].seed, rcs["kvlingo"].seed), (0, 0))
        attn, _ = rcs["heterofold"].stage_configs()
        _, dist = rcs["kvlingo"].stage_configs()
        self.assertEqual((attn.doc_overlap, dist.doc_overlap), ("allow", "allow"))
        self.assertEqual((attn.cal_train, attn.cal_heldout, attn.cal_seq_len), (dist.distill_docs, dist.heldout_docs,
                                                                              dist.distill_seq_len))
        self.assertEqual(attn.es_eval_every * 1, dist.eval_every * dist.eff_batch)  # 40 docs per check
        self.assertEqual(attn.cal_train * attn.epochs, dist.steps * dist.eff_batch)  # 1,280 docs cap, one pass
        self.assertEqual((attn.warmup_frac, dist.warmup_frac, dist.lr_schedule), (0.05, 0.05, "constant"))

    def test_heterofold_and_kvlingo_draw_identical_lists(self) -> None:
        """The two learned stages call disjoint_docs with the same arguments (spec docs, length, counts, corpus)."""
        from kvt.registry import FINEWEB

        rcs = generic_configs()
        calls = []

        def rec(spec, tok, **kw):
            calls.append((spec.dataset, spec.namespace, spec.extra_pool, spec.train_sequences, spec.selection_prompts,
                          spec.sequence_length, spec.capture_stride, spec.draw_length,
                          kw.get("dataset") or spec.dataset, kw["length"], kw["n_train"], kw["n_heldout"],
                          kw.get("draw_length", 0), kw["heldout_first"], kw["overlap"]))
            return [], []

        from kvt import tokcache

        for name in ("heterofold", "kvlingo"):
            with mock.patch.object(cal, "disjoint_docs", rec), \
                    mock.patch.object(cal, "select_calibration_tokens", lambda s, t: ([], [])), \
                    mock.patch.object(tokcache, "_tokenizer_for", lambda m: None):
                p = Path(self._tmp()) / f"{name}.json"
                p.write_text(json.dumps(rcs[name].to_dict()))
                tokcache.warm_learn(["learn", "--prefill", "A", "--decode", "B", "--run-config", str(p)])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[0][8], FINEWEB)

    def _tmp(self) -> str:
        import tempfile

        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        return d

    def test_new_fields_hash_only_when_set(self) -> None:
        rc = from_learn_args("heterofold", "fineweb-16k-s16-n200", ["--attn-cal-train", "200"])
        base_hash, base_key = rc.run_hash(), rc.calib_key()
        for kw in ({"doc_overlap": "allow"}, {"warmup_frac": 0.05}):
            v = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, **kw), _preset="")
            self.assertNotEqual(v.run_hash(), base_hash)
            self.assertEqual(RunConfig.from_dict(json.loads(json.dumps(v.to_dict()))).run_hash(), v.run_hash())
        same = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, doc_overlap="exclude", warmup_frac=0.0))
        self.assertEqual((same.run_hash(), same.calib_key()), (base_hash, base_key))
        self.assertNotIn("doc_overlap", rc.to_dict()["learned"])
        self.assertNotIn("warmup_frac", rc.to_dict()["learned"])
        kv = from_learn_args("ridge_distill", "fineweb-1k", [])
        self.assertIn("warmup_frac", kv.to_dict()["learned"])  # DistillStage's warmup_frac was always hashed
        self.assertNotIn("doc_overlap", kv.to_dict()["learned"])


try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestCalibWarmup(unittest.TestCase):
    def _run(self, lrs, **kw):
        import importlib.util
        from types import SimpleNamespace

        import torch

        import kvt.attn_calib as ac

        spec = importlib.util.spec_from_file_location("_wu_h", _HERE / "test_attn_calib_memory.py")
        h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h)
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(6)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = ac.AttnCalibConfig(rank=4, epochs=2, tail_window=8, cal_train=4, cal_heldout=2, lr=0.01, **kw)
        real = torch.optim.AdamW

        class Rec(real):
            def step(self, *a, **k):
                lrs.append(self.param_groups[0]["lr"])
                return super().step(*a, **k)

        torch.manual_seed(1)
        with mock.patch("kvt.registry.load_model", lambda n, **k: SimpleNamespace(model=models[n], tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **k: (docs[2:], docs[:2])), \
                mock.patch.object(torch.optim, "AdamW", Rec), \
                mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": "1000"}):
            return ac.calibrate_artifact("S", "T", base, k=0, calibration=cal.FINEWEB_1K, device="cpu",
                                         dtype="float32", config=cfg)

    def test_warmup_schedule(self) -> None:
        lrs: list[float] = []
        self._run(lrs, warmup_frac=0.5)  # budget 4 docs x 2 epochs = 8 per-layer steps -> warmup 4
        per_layer = [0.01 * min(1.0, (n + 1) / 4) for n in range(8)]
        self.assertEqual(len(lrs), 8 * 4)  # 4 target layers
        for i, v in enumerate(lrs):
            self.assertAlmostEqual(v, per_layer[i % 8], places=12)
        from kvt.distill import DistillConfig, _cosine_lr

        dc = DistillConfig(steps=8, lr=0.01, warmup_frac=0.5, lr_schedule="constant", stopping="early_stop")
        self.assertEqual([_cosine_lr(s, dc) for s in range(8)], per_layer)

    def test_no_warmup_is_constant(self) -> None:
        lrs: list[float] = []
        self._run(lrs)
        self.assertEqual(set(lrs), {0.01})
        with self.assertRaises(ValueError):
            __import__("kvt.attn_calib", fromlist=["x"]).AttnCalibConfig(doc_overlap="sometimes")


if __name__ == "__main__":
    unittest.main()
