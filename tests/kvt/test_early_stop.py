"""CPU tests for stage-2 EARLY STOPPING (kvt/early_stop.py; KVLingo kvt.distill.distill_artifact and HeteroFold
kvt.attn_calib.calibrate_artifact with ``stopping="early_stop"``) and for the hash stability of the new config fields.

* KVLingo: stops when the held-out KL stops improving (patience rule re-derived from the recorded curve), returns
  the best checkpoint (== the trajectory snapshot at that step), constant lr enforced; with a patience that never runs
  out, early_stop returns bitwise the same map as fixed_best (same checks, same selection).
* HeteroFold: the returned map is exactly the whole-map snapshot with the minimum END-TO-END held-out KL among the
  evaluated steps (each snapshot's KL recomputed independently here); step 0 wins when training only hurts; layer
  groups do not change the result; patience truncates the scored sequence.
* Hashes: with every new field at its default, run_hash / calib_key / store tag / to_dict equal the pre-change code
  (kvt/runconfig.py at REF_COMMIT, loaded verbatim from git), and old records rebuild.
Tiny random Qwen3 models (fp32, CPU); models and docs are patched in, nothing is downloaded.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[1]
sys.path.insert(0, str(REPO))
REF_COMMIT = "629b4445"  # last commit before the early-stopping fields (kvt/runconfig.py reference)


def _helpers(name: str):
    spec = importlib.util.spec_from_file_location(f"_es_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _weights(art):
    return [torch.as_tensor(x).float() for lm in art.layer_maps for hm in (*lm.key_maps, *lm.value_maps)
            for x in (hm.weights, hm.y_mean)]


def _same(a, b, tol: float = 0.0) -> bool:
    wa, wb = _weights(a), _weights(b)
    return len(wa) == len(wb) and all(torch.allclose(x, y, atol=tol, rtol=tol) for x, y in zip(wa, wb, strict=True))


def _patience_stop(curve: list[float], patience: int, min_delta: float) -> tuple[int, int]:
    """(index of the best check, index of the check where the patience ran out or the last one) -- the rule,
    re-derived independently of kvt.early_stop."""
    best, best_i, bad = float("inf"), None, 0
    for i, v in enumerate(curve):
        if v == v and v < best * (1 - min_delta):
            best, best_i, bad = v, i, 0
        else:
            bad += 1
            if bad >= patience:
                return best_i, i
    return best_i, len(curve) - 1


# ----------------------------------------------------------------------------------------------- KVLingo
@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestDistillEarlyStop(unittest.TestCase):
    def _run(self, *, steps: int = 12, lr: float = 1e-2, snapshot=None, **cfg_kw):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h = _helpers("test_distill_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (40,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=steps, eff_batch=2, eval_every=1, distill_docs=3, heldout_docs=2,
                            distill_seq_len=40, continuation_len=8, distill_rank=4, lr=lr, **cfg_kw)
        torch.manual_seed(0)
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])):
            return distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                    config=cfg, snapshot=snapshot, snapshot_every=1 if snapshot else 0), base

    def test_stops_when_heldout_kl_stops_improving(self) -> None:
        """lr so large that the held-out KL gets worse: stops after `patience` bad checks, returns the best."""
        for patience in (1, 2):
            snaps = []
            art, base = self._run(lr=3.0, lr_schedule="constant", stopping="early_stop", es_patience=patience,
                                  snapshot=lambda step, hl, a: snaps.append((step, hl, a)))
            m = art.metadata
            curve = json.loads(m["distill_es_curve"])
            steps = sorted(int(k) for k in curve)
            vals = [curve[str(s)] for s in steps]
            self.assertEqual(steps, list(range(len(steps))))  # step 0 (base) and every eval_every (=1) step
            best_i, stop_i = _patience_stop(vals, patience, 0.0)
            self.assertEqual(m["distill_stopping"], "early_stop")
            self.assertEqual(int(m["distill_es_stop_step"]), steps[stop_i])
            self.assertLess(int(m["distill_es_stop_step"]), 12)  # stopped before the cap
            self.assertEqual(m["distill_es_stopped_early"], "true")
            self.assertEqual(int(m["distill_es_best_step"]), steps[best_i])
            self.assertEqual(int(m["distill_best_step"]), steps[best_i] - 1)  # historical index convention
            self.assertEqual((m["distill_es_patience"], m["distill_es_eval_every"], m["distill_lr_schedule"]),
                             (str(patience), "1", "constant"))
            self.assertEqual(len(snaps), stop_i + 1)  # training (and its snapshots) really stopped
            for (s, hl, _), v in zip(snaps, vals, strict=True):  # snapshots and checks are the same held-out KLs
                self.assertEqual(hl, v)
            self.assertTrue(_same(art, snaps[best_i][2], 1e-6))  # the best checkpoint is returned
            if best_i == 0:
                self.assertTrue(_same(art, base, 1e-6))

    def test_stop_file_stops_at_a_check_and_keeps_best(self) -> None:
        """1018 KVT_DISTILL_STOP_FILE: an existing stop file ends training at the next held-out check (not converged),
        returns the best checkpoint so far and records the stop step; absent file = the unchanged run."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            stop = os.path.join(d, "STOP")
            open(stop, "w").close()
            snaps = []
            with mock.patch.dict(os.environ, {"KVT_DISTILL_STOP_FILE": stop}):
                art, _ = self._run(lr=1e-2, lr_schedule="constant", stopping="early_stop", es_patience=50,
                                   snapshot=lambda step, hl, a: snaps.append((step, hl, a)))
            self.assertEqual(art.metadata.get("distill_stopped_by_file"), "1")  # eval_every 1: the first check
            self.assertEqual([s for s, _, _ in snaps], [0, 1])  # step 0 (base) + the one trained check
            with mock.patch.dict(os.environ, {"KVT_DISTILL_STOP_FILE": os.path.join(d, "absent")}):
                art2, _ = self._run(steps=3, lr=1e-2, lr_schedule="constant", stopping="early_stop", es_patience=50)
            self.assertNotIn("distill_stopped_by_file", art2.metadata)

    def test_never_exhausted_equals_fixed_best(self) -> None:
        """Same checks, same rule at es_min_delta = 0: a patience that never runs out selects what fixed_best does
        (bitwise), on the same constant schedule."""
        ref, _ = self._run(steps=5, lr_schedule="constant")
        art, _ = self._run(steps=5, lr_schedule="constant", stopping="early_stop", es_patience=100)
        self.assertTrue(_same(art, ref))
        self.assertEqual(art.metadata["distill_es_stop_step"], "5")
        self.assertEqual(art.metadata["distill_es_stopped_early"], "false")
        self.assertEqual(art.metadata["distill_best_step"], ref.metadata["distill_best_step"])
        self.assertNotIn("distill_stopping", ref.metadata)  # fixed_best metadata unchanged (digest covers it)

    def test_min_delta(self) -> None:
        from kvt.early_stop import PatienceTracker

        t = PatienceTracker(patience=2, min_delta=0.1)
        self.assertTrue(t.update(0, 1.0))
        self.assertFalse(t.update(1, 0.95))  # 5% better: not a new best at min_delta 0.1
        self.assertTrue(t.update(2, 0.85))
        self.assertFalse(t.update(3, float("nan")))
        self.assertFalse(t.exhausted)
        self.assertFalse(t.update(4, 0.9))
        self.assertTrue(t.exhausted)
        self.assertEqual((t.best, t.best_step), (0.85, 2))

    def test_constant_lr_enforced(self) -> None:
        from kvt.distill import DistillConfig, _cosine_lr

        with self.assertRaises(ValueError):
            DistillConfig(stopping="early_stop")  # default cosine schedule is refused
        with self.assertRaises(ValueError):
            DistillConfig(stopping="early_stop", lr_schedule="cosine")
        with self.assertRaises(ValueError):
            DistillConfig(stopping="early")
        with self.assertRaises(ValueError):
            DistillConfig(es_patience=5)  # an early-stop knob under fixed_best would only change the hash
        cfg = DistillConfig(stopping="early_stop", lr_schedule="constant", steps=100, lr=1e-3, warmup_frac=0.05)
        self.assertEqual([_cosine_lr(s, cfg) for s in (5, 50, 99)], [1e-3] * 3)
        self.assertAlmostEqual(_cosine_lr(0, cfg), 1e-3 / 5)  # the existing warmup is kept


# ----------------------------------------------------------------------------------------------- HeteroFold
def _independent_e2e_kl(src, tgt, art, docs, cont: int) -> float:
    """Mean over docs of KL(B native || B on the mapped prefix) over the last `cont` tokens -- written out here
    (map_source_cache_to_target_cache + a DynamicCache + explicit KL), not via kvt.attn_calib's helpers."""
    from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
    from kvt.mapper import map_source_cache_to_target_cache
    from kvt.modeling import QwenRotaryAdapter

    vals = []
    with torch.no_grad():
        for doc in docs:
            split = len(doc) - cont
            teacher = tgt(input_ids=torch.tensor([doc]), use_cache=False).logits[0, split:]
            legacy = to_legacy_cache(src(input_ids=torch.tensor([doc[:split]]), use_cache=True).past_key_values)
            mapped = map_source_cache_to_target_cache(
                tuple(legacy), art, positions=torch.arange(split), source_rope=QwenRotaryAdapter(src),
                target_rope=QwenRotaryAdapter(tgt))
            cache = create_dynamic_cache([(m.keys, m.values) for m in mapped])
            pos = torch.arange(split, len(doc))
            student = tgt(input_ids=torch.tensor([doc[split:]]), past_key_values=cache, cache_position=pos,
                          position_ids=pos.unsqueeze(0), use_cache=True).logits[0]
            tp, sp = torch.log_softmax(teacher.float(), -1), torch.log_softmax(student.float(), -1)
            vals.append(float((tp.exp() * (tp - sp)).sum(-1).mean()))
    return sum(vals) / len(vals)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestCalibEarlyStop(unittest.TestCase):
    CONT = 8
    LR = 0.05  # the end-to-end KL curve improves to an interior minimum (step 3 of 6), then gets worse

    def _run(self, *, lr: float = 1e-2, snapshot=None, host_gb: str = "1000", **cfg_kw):
        import kvt.attn_calib as ac
        from kvt.calibration import FINEWEB_1K

        h = _helpers("test_attn_calib_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = ac.AttnCalibConfig(rank=4, epochs=2, tail_window=8, cal_train=3, cal_heldout=2, lr=lr, **cfg_kw)
        torch.manual_seed(123)
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
                mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": host_gb}):
            art = ac.calibrate_artifact("S", "T", base, k=0, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                        config=cfg, snapshot=snapshot, snapshot_every=1 if snapshot else 0)
        return art, base, models, docs[:2]

    def _es(self, **kw):
        return {"stopping": "early_stop", "es_eval_every": 1, "es_continuation": self.CONT, **kw}

    def test_returns_min_e2e_kl_snapshot(self) -> None:
        snaps = []
        art, base, models, heldout = self._run(lr=self.LR, snapshot=lambda s, hl, a: snaps.append((s, a)),
                                               **self._es(es_patience=100))
        m = art.metadata
        curve = {int(k): v for k, v in json.loads(m["calib_es_curve"]).items()}
        self.assertEqual(sorted(curve), list(range(7)))  # 3 docs x 2 epochs = 6 per-layer steps + step 0
        self.assertEqual([s for s, _ in snaps], list(range(7)))
        indep = {s: _independent_e2e_kl(models["S"], models["T"], a, heldout, self.CONT) for s, a in snaps}
        for s, v in curve.items():  # each snapshot's KL, recomputed independently
            self.assertAlmostEqual(v, indep[s], delta=1e-5 * max(1.0, abs(indep[s])), msg=s)
        best = min(indep, key=indep.get)
        self.assertEqual(int(m["calib_es_best_step"]), best)
        self.assertTrue(_same(art, snaps[best][1], 1e-6))  # exactly the whole-map snapshot at the best step
        self.assertEqual((m["calib_stopping"], m["calib_es_stop_step"], m["calib_es_budget_steps"]),
                         ("early_stop", "6", "6"))
        self.assertEqual((m["calib_es_patience"], m["calib_es_eval_every"], m["calib_es_continuation"]),
                         ("100", "1", str(self.CONT)))
        self.assertTrue(0 < best < 6, best)  # an interior minimum: training helps, then hurts
        self.__class__._full = (curve, art)

    def test_patience_truncates_and_layer_groups_identical(self) -> None:
        if not hasattr(self.__class__, "_full"):
            self.test_returns_min_e2e_kl_snapshot()
        full_curve, _ = self.__class__._full
        vals = [full_curve[s] for s in sorted(full_curve)]
        for patience in (1, 2):
            art, *_ = self._run(lr=self.LR, **self._es(es_patience=patience))
            curve = {int(k): v for k, v in json.loads(art.metadata["calib_es_curve"]).items()}
            best_i, stop_i = _patience_stop(vals, patience, 0.0)
            self.assertLess(stop_i, 6)
            self.assertEqual(sorted(curve), list(range(stop_i + 1)))  # scoring stopped where the patience ran out
            for s, v in curve.items():
                self.assertEqual(v, full_curve[s])
            self.assertEqual(int(art.metadata["calib_es_best_step"]), best_i)
        # layer groups (one layer per group: per-group re-capture) give the identical early-stopped map
        one, *_ = self._run(lr=self.LR, **self._es(es_patience=100))
        per_layer = 5 * 4 * 48 * 2 * 16 * 4
        grouped, *_ = self._run(lr=self.LR, host_gb=repr((per_layer + 1) / 2**30), **self._es(es_patience=100))
        self.assertTrue(_same(one, grouped))
        self.assertEqual(one.metadata["calib_es_curve"], grouped.metadata["calib_es_curve"])

    def test_step0_wins_when_training_only_hurts(self) -> None:
        art, base, *_ = self._run(lr=10.0, **self._es(es_patience=2))
        curve = {int(k): v for k, v in json.loads(art.metadata["calib_es_curve"]).items()}
        self.assertEqual(art.metadata["calib_es_best_step"], "0")
        self.assertEqual(sorted(curve), [0, 1, 2])  # two bad checks -> stop scoring
        self.assertTrue(all(curve[s] > curve[0] for s in (1, 2)))
        self.assertTrue(_same(art, base, 1e-6))  # zero correction: the Recolor base map

    def test_capture_models_released_before_selection_reload(self) -> None:
        """The models loaded for the captures must be unreferenced when _early_stop_select reloads A and B (8B->32B
        on one H200 OOMed: QwenRotaryAdapter kept both capture-phase models alive). Fresh copies per load_model
        call; the returned map is bitwise the shared-model run's."""
        import copy
        import gc
        import weakref

        import kvt.attn_calib as ac
        from kvt.calibration import FINEWEB_1K

        h = _helpers("test_attn_calib_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = ac.AttnCalibConfig(rank=4, epochs=2, tail_window=8, cal_train=3, cal_heldout=2, lr=self.LR,
                                 **self._es(es_patience=100))
        per_layer = 5 * 4 * 48 * 2 * 16 * 4
        for host_gb in ("1000", repr((per_layer + 1) / 2**30)):  # one group / one layer per group
            loaded: list = []
            alive_at_select: list = []
            orig = ac._early_stop_select

            def load(name, **kw):
                m = copy.deepcopy(models[name])
                loaded.append(weakref.ref(m))
                return SimpleNamespace(model=m, tokenizer=None)

            def select(*a, **kw):
                gc.collect()
                alive_at_select.append(sum(r() is not None for r in loaded))
                return orig(*a, **kw)

            torch.manual_seed(123)
            with mock.patch("kvt.registry.load_model", load), mock.patch.object(ac, "_early_stop_select", select), \
                    mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
                    mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": host_gb}):
                art = ac.calibrate_artifact("S", "T", base, k=0, calibration=FINEWEB_1K, device="cpu",
                                            dtype="float32", config=cfg)
            self.assertEqual(alive_at_select, [0], host_gb)  # every capture-phase model already collectable
            ref, *_ = self._run(lr=self.LR, host_gb=host_gb, **self._es(es_patience=100))
            self.assertTrue(_same(art, ref))
            self.assertEqual(art.metadata, ref.metadata)

    def test_fixed_best_unchanged_and_config_validation(self) -> None:
        import kvt.attn_calib as ac

        ref, *_ = self._run()
        self.assertNotIn("calib_stopping", ref.metadata)
        with self.assertRaises(ValueError):
            ac.AttnCalibConfig(stopping="early")
        with self.assertRaises(ValueError):
            ac.AttnCalibConfig(es_eval_every=10)  # early-stop knob under fixed_best
        with self.assertRaises(ValueError):
            self._run(**self._es(es_patience=1, es_continuation=48))  # continuation >= doc length


# ----------------------------------------------------------------------------------------------- hashes
def _reference_runconfig():
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{REF_COMMIT}:kvt/runconfig.py"],
                             check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    import kvt  # noqa: F401

    spec = importlib.util.spec_from_loader("kvt._runconfig_reference", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "kvt"
    sys.modules[spec.name] = mod
    exec(compile(src, "runconfig_reference.py", "exec"), mod.__dict__)
    return mod


class TestHashStability(unittest.TestCase):
    NEW = ("lr_schedule", "stopping", "es_patience", "es_min_delta", "es_eval_every", "es_continuation")

    @classmethod
    def setUpClass(cls) -> None:
        cls.ref = _reference_runconfig()
        if cls.ref is None:
            raise unittest.SkipTest(f"git history ({REF_COMMIT}) unavailable for the reference runconfig")

    def _pairs(self):
        """(new RunConfig, reference RunConfig) built from the same field values (new fields at their defaults)."""
        from kvt import runconfig as new

        r = self.ref
        base_kw = dict(corpus="fineweb", n_train=200, n_select=6, context_len=16384, stride=16, draw_len=0,
                       scan_limit=160_000)
        cal_kw = dict(n_train=200, n_heldout=25, context_len=1024, epochs=4, rank=16, tail_window=64, lr=3e-4,
                      weight_decay=1e-4, grad_clip=1.0, init_std=0.02, key_kl_weight=1.0, key_out_weight=1.0,
                      value_eps=1e-6)
        dis_kw = dict(n_train=500, n_heldout=25, context_len=8192, draw_len=0, steps=625, rank=16, continuation=128,
                      eff_batch=8, lr=3e-4, weight_decay=0.0, warmup_frac=0.05, grad_clip=1.0, init_std=0.02,
                      eval_every=50, train_means=False, teacher_topk=None, loss_kl=1.0, loss_attn_out=0.0,
                      loss_attn_map=0.0, loss_hidden=0.0, loss_every=1)
        for seed in (None, 3):
            for tag in (None, "legacy-text"):
                yield (new.RunConfig(method="heterofold", base=new.BaseFit(**base_kw), learned=new.CalibStage(**cal_kw),
                                     seed=seed, store_tag=tag),
                       r.RunConfig(method="heterofold", base=r.BaseFit(**base_kw), learned=r.CalibStage(**cal_kw),
                                   seed=seed, store_tag=tag))
                yield (new.RunConfig(method="ridge_distill", base=new.BaseFit(**base_kw),
                                     learned=new.DistillStage(**dis_kw), kv_nu=2, kv_center_ridge=False, seed=seed,
                                     store_tag=tag),
                       r.RunConfig(method="ridge_distill", base=r.BaseFit(**base_kw), learned=r.DistillStage(**dis_kw),
                                   kv_nu=2, kv_center_ridge=False, seed=seed, store_tag=tag))

    def test_default_fields_hash_as_before(self) -> None:
        n = 0
        for new_rc, ref_rc in self._pairs():
            self.assertEqual(new_rc.run_hash(), ref_rc.run_hash())
            self.assertEqual(new_rc.calib_key(), ref_rc.calib_key())
            self.assertEqual(new_rc.canonical_tag(), ref_rc.canonical_tag())
            self.assertEqual(new_rc.slug(), ref_rc.slug())
            self.assertEqual(new_rc.to_dict(), ref_rc.to_dict())  # the serialised record is unchanged
            # an OLD record (reference to_dict) rebuilds with the new code
            self.assertEqual(type(new_rc).from_dict(ref_rc.to_dict()).run_hash(), ref_rc.run_hash())
            n += 1
        self.assertEqual(n, 8)

    def test_legacy_fits_records_unchanged(self) -> None:
        """Every pinned campaign fit: the new code's full record == the reference code's record."""
        from kvt import runconfig as new

        rows = [line.split("\t") for line in (_HERE / "data" / "legacy_fits_1006.tsv").read_text().splitlines()
                if not line.startswith(("#", "legacy_id\t"))]
        for lid, method, calib, flags, key, rh in rows:
            fl = flags.split() if flags else []
            a, b = new.from_learn_args(method, calib, fl), self.ref.from_learn_args(method, calib, fl)
            self.assertEqual(a.to_dict(), b.to_dict(), lid)
            self.assertEqual((a.calib_key(), a.run_hash()), (key, rh), lid)
        self.assertGreater(len(rows), 150)

    def test_new_fields_change_hash_only_when_set(self) -> None:
        from kvt.runconfig import RunConfig

        for rc, _ in self._pairs():
            ls = rc.learned
            es = (dict(stopping="early_stop", lr_schedule="constant") if rc.method == "ridge_distill"
                  else dict(stopping="early_stop"))
            for kw in (es, {**es, "es_patience": 5}, {**es, "es_min_delta": 0.01}):
                v = dataclasses.replace(rc, learned=dataclasses.replace(ls, **kw))
                self.assertNotEqual(v.run_hash(), rc.run_hash())
                if rc.store_tag is None:
                    self.assertNotEqual(v.calib_key(), rc.calib_key())  # its own store slot
                again = RunConfig.from_dict(json.loads(json.dumps(v.to_dict())))
                self.assertEqual((again.run_hash(), again.calib_key()), (v.run_hash(), v.calib_key()))
                self.assertEqual(again.learned, v.learned)
                for k in kw:
                    self.assertEqual(v.to_dict()["learned"][k], kw[k])

    def test_slug_and_stage_configs(self) -> None:
        pairs = list(self._pairs())
        hf = pairs[0][0]
        kv = pairs[1][0]
        hf_es = dataclasses.replace(hf, learned=dataclasses.replace(hf.learned, stopping="early_stop"))
        self.assertTrue(hf_es.slug().endswith(" · stop:early(p3,every80,cont128)"), hf_es.slug())
        attn, _ = hf_es.stage_configs()
        self.assertEqual((attn.stopping, attn.es_patience, attn.es_min_delta, attn.es_eval_every,
                          attn.es_continuation), ("early_stop", 3, 0.0, 80, 128))
        kv_es = dataclasses.replace(kv, learned=dataclasses.replace(kv.learned, stopping="early_stop", eval_every=10,
                                                                     lr_schedule="constant"))
        self.assertIn(" lr:constant", kv_es.slug())
        self.assertTrue(kv_es.slug().endswith(" · stop:early(p3,every10)"), kv_es.slug())
        _, dis = kv_es.stage_configs()
        self.assertEqual((dis.stopping, dis.lr_schedule, dis.eval_every, dis.es_patience, dis.es_min_delta),
                         ("early_stop", "constant", 10, 3, 0.0))
        bad = dataclasses.replace(kv, learned=dataclasses.replace(kv.learned, stopping="early_stop"))
        with self.assertRaises(ValueError):  # early_stop with the (default) cosine schedule is refused
            bad.stage_configs()
        _, dis_default = kv.stage_configs()
        self.assertEqual((dis_default.stopping, dis_default.lr_schedule), ("fixed_best", "cosine"))


if __name__ == "__main__":
    unittest.main()
