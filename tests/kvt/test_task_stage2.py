"""CPU tests of the 1013 task-specific code paths (sweep §4.3), tiny random Qwen3 models (fp32, CPU; nothing downloaded):

1. Task stage-1 corpus (kvt/task_corpus.py): natural-length documents in doc_id order, never truncated, token cap,
   val docs as selection docs, explicit counts enforced; ``kvt learn`` on variable-length docs at stride 1 through the
   capture store and the moment path (KVT_STAGE1_MOMENTS=force) equals the full-tensor fit (ridge: every k + the
   selected k; KVLingo base) / the streamed Recolor (HeteroFold base).
2. HeteroFold trace calibration (kvt/task_stage2.py) REDUCES EXACTLY to kvt.attn_calib's calibration: with the mapped
   span = the whole doc and the queries at its tail, every per-layer step's (B, G) equals the generic snapshot.
3. Early stopping on the val-item trace KL (HeteroFold calibrate_traces, KVLingo reason_distill.distill_traces): every
   check's KL equals an independent brute-force recompute (explicit mapped DynamicCache + explicit KL), the selected
   step = the patience rule over the curve (= the brute-force argmin while the patience never runs out), the returned
   map is the checked map at that step, step 0 = the stage-1 map; the KVLingo training-path KL at step 0 equals the
   evaluation-path value (float tolerance).
4. Task run configs: hash-stable new fields, round trip, the trace-stage invariants.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
import tempfile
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
sys.path.insert(0, str(_HERE.parents[1]))


def _helpers(name: str):
    spec = importlib.util.spec_from_file_location(f"_ts2_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTok:
    """Token ids written out as text: encode("3 5 7") = [3, 5, 7]."""

    def encode(self, text, add_special_tokens=False):
        return [int(x) for x in text.split()]


def _txt(ids):
    return " ".join(map(str, ids))


# ----------------------------------------------------------------------------------------------- 1. stage-1 corpus
@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTaskCorpus(unittest.TestCase):
    VOCAB = 97

    def setUp(self) -> None:
        g = torch.Generator().manual_seed(5)
        lens_tr = [40, 96, 57, 120, 33, 75]
        lens_va = [50, 81, 29]
        self.train = [torch.randint(0, self.VOCAB, (n,), generator=g).tolist() for n in lens_tr]
        self.val = [torch.randint(0, self.VOCAB, (n,), generator=g).tolist() for n in lens_va]
        docs = {"train": [(f"d{i:02d}", _txt(d)) for i, d in enumerate(self.train)],
                "val": [(f"v{i:02d}", _txt(d)) for i, d in enumerate(self.val)]}
        self.patches = [mock.patch("kvt.taskdata.task_documents", lambda b, s: docs[s]),
                        mock.patch("kvt.taskdata.task_digest", lambda b: "f" * 64)]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()

    def rc(self, **kw):
        from kvt.runconfig import BaseFit, RunConfig

        base = dict(corpus="task:bamboo", n_train=6, n_select=3, context_len=128, stride=1, draw_len=0, scan_limit=0,
                    token_cap=10_000)
        base.update(kw)
        return RunConfig(method="ridge", base=BaseFit(**base))

    def test_natural_length_docs_and_val_selection(self) -> None:
        from kvt.calibration import select_calibration_tokens

        rc = self.rc()
        tr, sel = select_calibration_tokens(rc.calibration_spec(), FakeTok())
        self.assertEqual((tr, sel), (self.train, self.val))  # natural length, doc_id order, never truncated
        self.assertEqual(rc.calibration_spec().dataset.dataset_id, "kvt-task/bamboo-v1")
        self.assertEqual(rc.calibration_spec().dataset.revision, "f" * 64)  # task-file digest enters the key
        self.assertIn("task:bamboo n6+3val natural<=L128 s1 cap10000tok", rc.slug())
        again = RunConfig_from(rc)
        self.assertEqual((again.run_hash(), again.calib_key()), (rc.run_hash(), rc.calib_key()))

    def test_cap_too_long_and_counts(self) -> None:
        from kvt.calibration import select_calibration_tokens

        cap = sum(len(d) for d in self.train[:3])  # the cap admits exactly the first 3 docs
        tr, _ = select_calibration_tokens(self.rc(n_train=3, token_cap=cap).calibration_spec(), FakeTok())
        self.assertEqual(tr, self.train[:3])
        with self.assertRaises(ValueError):  # the config's count disagrees with the task file
            select_calibration_tokens(self.rc(n_train=5).calibration_spec(), FakeTok())
        with self.assertRaises(ValueError):  # a document longer than context_len is refused, never truncated
            select_calibration_tokens(self.rc(context_len=100).calibration_spec(), FakeTok())

    def test_learn_variable_length_moments_vs_full(self) -> None:
        """kvt learn on the task corpus (variable-length docs, stride 1) through the capture store: moment path ==
        full-tensor path (tolerances of tests/kvt/test_stage1_stream.py)."""
        import kvt.learn  # noqa: F401
        import kvt.select_k  # noqa: F401
        from kvt import store
        from kvt.learn import learn
        from kvt.mapper import load_mapper_artifact

        h = _helpers("test_stage1_stream")
        L, S = sys.modules["kvt.learn"], sys.modules["kvt.select_k"]
        def fake_load(name, **kw):  # the stage-1 / select_k model loads, with the task test's tokenizer
            return SimpleNamespace(model=h._fake_load(name, **kw).model, tokenizer=FakeTok())

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patches = [mock.patch.object(store, "MAPPER_ROOT", root / "mappers"),
                   mock.patch.dict(os.environ, {"KVT_CAPTURE_STORE": str(root / "cap"),
                                                "KVT_CAPTURE_STORE_MIN_FREE_GB": "0", "KVT_BASE_CACHE": "off"}),
                   mock.patch.object(L, "_tokenizer", return_value=FakeTok()),
                   mock.patch.object(S, "load_tokenizer", return_value=FakeTok(), create=True),
                   mock.patch.object(L, "load_model", side_effect=fake_load),
                   mock.patch.object(S, "load_model", side_effect=fake_load),
                   mock.patch("kvt.registry.load_model", side_effect=fake_load),
                   mock.patch("kvt.registry.load_tokenizer", return_value=FakeTok()),
                   mock.patch("torch.cuda.synchronize", lambda *a, **k: None)]
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        spec_full = dataclasses.replace(self.rc().calibration_spec(), tag="full")
        spec_mom = dataclasses.replace(self.rc().calibration_spec(), tag="mom")

        def run(mode, spec, method, **kw):
            with mock.patch.dict(os.environ, {"KVT_STAGE1_MOMENTS": mode}):
                return learn("1.7B", "8B", calibration=spec, device="cpu", fit_device="cpu", dtype="float32",
                             map_method=method, **kw)

        full = run("off", spec_full, "ridge", k_candidates=(1, 2, 3))
        mom = run("force", spec_mom, "ridge", k_candidates=(1, 2, 3))
        self.assertEqual(full.selected_k, mom.selected_k)
        for k in (1, 2, 3):
            kw = dict(k=k, lam=0.01, stride=1, standardize=False, method="ridge")
            a = store.find("1.7B", "8B", calib_key=spec_full.key(), **kw)
            b = store.find("1.7B", "8B", calib_key=spec_mom.key(), **kw)
            self.assertLess(h._worst(load_mapper_artifact(b.path), load_mapper_artifact(a.path)), 2e-4, k)
            self.assertAlmostEqual(a.nrmse, b.nrmse, delta=1e-4 * a.nrmse)
        # KVLingo relative-depth base and HeteroFold Recolor base on the same variable-length docs
        from kvt.calibration import capture_content_cache
        from kvt.distill import DistillConfig
        from kvt.mapper import fit_heterofold_map
        from kvt.registry import resolve

        kw = dict(spec=spec_mom, cfg=DistillConfig.resolve(None), nu=2, ridge_lambda=0.01, standardize=False,
                  device="cpu", dtype="float32", fit_device="cpu", source_pin=resolve("1.7B"),
                  target_pin=resolve("8B"), train_tokens=self.train, selection_tokens=self.val)
        kfull, n_full = L._fit_relative_depth_stage("1.7B", "8B", use_moments=False, **kw)
        kmom, n_mom = L._fit_relative_depth_stage("1.7B", "8B", use_moments=True, **kw)
        self.assertLess(h._worst(kmom, kfull), 2e-4)
        self.assertAlmostEqual(n_full, n_mom, delta=1e-4 * n_full)
        hmom = run("force", spec_mom, "heterofold", calibrate=False)
        sk, sv = capture_content_cache(h._models()["1.7B"], self.train, stride=1, dtype="float32")
        tk, tv = capture_content_cache(h._models()["8B"], self.train, stride=1, dtype="float32")
        self.assertEqual(sk.shape[3], sum(len(d) for d in self.train))  # every position of every doc (stride 1)
        streamed = fit_heterofold_map(sk, sv, tk, tv, radius=4, solve_dtype="float32", stats_device="cpu",
                                      source_model_id=hmom.artifact.source_model_id,
                                      source_revision=hmom.artifact.source_revision,
                                      target_model_id=hmom.artifact.target_model_id,
                                      target_revision=hmom.artifact.target_revision)
        self.assertLess(h._worst(hmom.artifact, streamed), 1e-5)


def RunConfig_from(rc):
    from kvt.runconfig import RunConfig

    return RunConfig.from_dict(json.loads(json.dumps(rc.to_dict())))


# ----------------------------------------------------------------------------------------------- 2. reduction
if HAVE_TORCH:
    from kvt.task_stage2 import TraceItem

    @dataclasses.dataclass(frozen=True)
    class TailItem(TraceItem):
        """Reference geometry: the whole doc is mapped and the queries are its last ``t_len`` positions."""

        @property
        def q_positions(self) -> range:
            return range(len(self.ids) - self.t_len, len(self.ids))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTraceCalibReduces(unittest.TestCase):
    TAIL = 8

    def test_per_step_params_equal_generic(self) -> None:
        import kvt.attn_calib as ac
        from kvt.calibration import FINEWEB_1K
        from kvt.decode import runtime_dtype
        from kvt.task_stage2 import train_layers

        h = _helpers("test_attn_calib_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        for warm in (0.0, 0.5):
            cfg = ac.AttnCalibConfig(rank=4, epochs=1, tail_window=self.TAIL, cal_train=3, cal_heldout=2, lr=0.05,
                                     warmup_frac=warm)
            gen = {}
            torch.manual_seed(123)
            with mock.patch("kvt.registry.load_model",
                            lambda n, **kw: SimpleNamespace(model=models[n], tokenizer=None)), \
                    mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
                    mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": "1000"}):
                ac.calibrate_artifact("S", "T", base, k=0, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                      config=cfg, snapshot=lambda s, hl, a: gen.__setitem__(s, a), snapshot_every=1)
            # the trace path, same docs / init draws / order, geometry = generic (whole doc mapped, tail queries)
            items = [TailItem(id=str(i), doc_id=str(i), ids=tuple(d), split=48, q_len=0, t_len=self.TAIL)
                     for i, d in enumerate(docs[2:])]
            tcfg = dataclasses.replace(cfg, data="traces", trace_tokens=self.TAIL, item_views=3,
                                       stopping="early_stop", es_eval_every=1, es_continuation=self.TAIL)
            torch.manual_seed(123)
            ordered = sorted(base.layer_maps, key=lambda m: m.target_layer)
            inits = []
            for li in range(4):
                d = int(torch.as_tensor(ordered[li].key_maps[0].weights).shape[-1]) * len(ordered[li].key_maps)
                inits.append((torch.randn(d, 4) * cfg.init_std, torch.randn(d, 4) * cfg.init_std))
            steps: dict = {}
            train_layers(base=base, group=list(range(4)), docs={it.doc_id: list(it.ids) for it in items}, items=items,
                         cfg=tcfg, source=models["S"], target=models["T"], train_dev=torch.device("cpu"),
                         rt_dtype=runtime_dtype("float32"), inits=inits, es_snaps={},
                         snap_all=lambda s, li, p: steps.setdefault(s, {}).__setitem__(
                             li, tuple(x.detach().clone() for x in p)))
            self.assertEqual(sorted(steps), sorted(gen))
            for s, art in gen.items():
                maps = [ac._fold_layer_map(base.layer_maps[li], *steps[s][li], base.head_dim, torch.device("cpu"))
                        for li in range(4)]
                for lm, ref in zip(maps, art.layer_maps, strict=True):
                    for x, y in zip(lm.key_maps + lm.value_maps, ref.key_maps + ref.value_maps, strict=True):
                        self.assertTrue(torch.equal(torch.as_tensor(x.weights), torch.as_tensor(y.weights)),
                                        (warm, s))
                        self.assertTrue(torch.equal(torch.as_tensor(x.y_mean), torch.as_tensor(y.y_mean)))


# ----------------------------------------------------------------------------------------------- 3. early stopping
def _independent_trace_kl(src, tgt, art, items) -> float:
    """Mean over items of KL(B native || B on the mapped prefix) over the rows predicting the kept trace tokens --
    written out here (map_source_cache_to_target_cache + a DynamicCache + explicit KL)."""
    from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
    from kvt.mapper import map_source_cache_to_target_cache
    from kvt.modeling import QwenRotaryAdapter

    vals = []
    with torch.no_grad():
        for it in items:
            ids, s = list(it.ids), it.split
            r0 = s + it.q_len - 1  # absolute position of the row predicting the first trace token
            teacher = tgt(input_ids=torch.tensor([ids]), use_cache=False).logits[0, r0:r0 + it.t_len]
            legacy = to_legacy_cache(src(input_ids=torch.tensor([ids[:s]]), use_cache=True).past_key_values)
            mapped = map_source_cache_to_target_cache(tuple(legacy), art, positions=torch.arange(s),
                                                      source_rope=QwenRotaryAdapter(src),
                                                      target_rope=QwenRotaryAdapter(tgt))
            cache = create_dynamic_cache([(m.keys, m.values) for m in mapped])
            pos = torch.arange(s, len(ids))
            student = tgt(input_ids=torch.tensor([ids[s:]]), past_key_values=cache, cache_position=pos,
                          position_ids=pos.unsqueeze(0), use_cache=True).logits[0, r0 - s:r0 - s + it.t_len]
            tp, sp = torch.log_softmax(teacher.float(), -1), torch.log_softmax(student.float(), -1)
            vals.append(float((tp.exp() * (tp - sp)).sum(-1).mean()))
    return sum(vals) / len(vals)


def _items(vocab: int, n: int, seed: int, *, shared_docs: int = 2) -> list:
    """Trace items: ``shared_docs`` documents (lengths differ), questions of 3-5 tokens, traces of 6-10 tokens."""
    g = torch.Generator().manual_seed(seed)
    docs = [torch.randint(0, vocab, (int(n_),), generator=g).tolist() for n_ in (30, 41, 36)[:shared_docs]]
    out = []
    for i in range(n):
        d = docs[i % shared_docs]
        q = torch.randint(0, vocab, (3 + i % 3,), generator=g).tolist()
        t = torch.randint(0, vocab, (6 + i % 5,), generator=g).tolist()
        out.append(TraceItem(id=f"it{seed}-{i}", doc_id=f"doc{seed}-{i % shared_docs}", ids=tuple(d + q + t),
                             split=len(d), q_len=len(q), t_len=len(t)))
    return out


def _patience(curve, patience):
    best, bi, bad = float("inf"), None, 0
    keys = sorted(curve)
    for i, k in enumerate(keys):
        if curve[k] < best:
            best, bi, bad = curve[k], k, 0
        else:
            bad += 1
            if bad >= patience:
                return bi, k
    return bi, keys[-1]


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTraceEarlyStop(unittest.TestCase):
    def setUp(self) -> None:
        h = _helpers("test_attn_calib_memory")
        self.h = h
        self.models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        self.base = h._base(3, 4, k=2, seed=3)
        self.train = _items(h.VOCAB, 5, 1, shared_docs=2)
        self.val = _items(h.VOCAB, 3, 2, shared_docs=3)
        info = {"used": 0, "looped": [], "mean_trace_tokens": 0.0, "path": "stub", "sha256": "0" * 64}
        self.items = (self.train, self.val, {**info, "used": 5}, {**info, "used": 3})
        self.patch = mock.patch("kvt.registry.load_model",
                                lambda n, **kw: SimpleNamespace(model=self.models[n], tokenizer=None))
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()

    def _check_run(self, art, checks, patience, prefix):
        m = art.metadata
        curve = {int(k): v for k, v in json.loads(m[f"{prefix}_es_curve"]).items()}
        self.assertEqual(sorted(curve), [s for s, _, _ in checks])
        for s, kl, a in checks:  # each check's KL, recomputed independently
            indep = _independent_trace_kl(self.models["S"], self.models["T"], a, self.val)
            self.assertAlmostEqual(kl, indep, delta=1e-5 * max(1.0, abs(indep)), msg=s)
            self.assertEqual(curve[s], kl)
        best, stop = _patience(curve, patience)
        self.assertEqual(int(m[f"{prefix}_es_best_step"]), best)
        best_art = dict((s, a) for s, _, a in checks)[best]
        es = _helpers("test_early_stop")
        self.assertTrue(es._same(art, best_art, 1e-6))
        if best == 0:
            self.assertTrue(es._same(art, self.base, 1e-6))
        return curve, best, stop

    def test_heterofold_trace_early_stop(self) -> None:
        import kvt.attn_calib as ac
        from kvt.task_stage2 import calibrate_traces

        for lr, patience in ((0.05, 100), (0.05, 1), (10.0, 2)):
            cfg = ac.AttnCalibConfig(rank=4, epochs=1, lr=lr, cal_train=5, cal_heldout=3, data="traces",
                                     trace_tokens=10, item_views=7, stopping="early_stop", es_eval_every=2,
                                     es_patience=patience, es_continuation=10, warmup_frac=0.2)
            checks = []
            torch.manual_seed(0)
            with mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": "1000"}):
                art = calibrate_traces("S", "T", self.base, spec=None, cfg=cfg, device="cpu", dtype="float32",
                                       items=self.items, on_check=lambda s, kl, a: checks.append((s, kl, a)))
            curve, best, stop = self._check_run(art, checks, patience, "calib")
            if patience == 100:
                self.assertEqual(sorted(curve), [0, 2, 4, 6, 7])  # every es_eval_every views + the cap (7 views)
                self.assertEqual(best, min(curve, key=curve.get))  # = brute-force argmin
                self.assertNotEqual(best, 0)
            if lr == 10.0:
                self.assertEqual(best, 0)  # training only hurts -> the Recolor base itself
            self.assertEqual(art.metadata["calib_data"], "traces")
            self.assertEqual(art.metadata["calib_passes_per_item_cap"], "1.400")

    def test_heterofold_layer_groups_identical(self) -> None:
        import kvt.attn_calib as ac
        from kvt.task_stage2 import calibrate_traces

        cfg = ac.AttnCalibConfig(rank=4, epochs=1, lr=0.05, cal_train=5, cal_heldout=3, data="traces",
                                 trace_tokens=10, item_views=4, stopping="early_stop", es_eval_every=2,
                                 es_patience=100, es_continuation=10)
        outs = []
        for gb in ("1000", "1e-9"):  # one group / one layer per group (re-capture per group)
            torch.manual_seed(0)
            with mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": gb}):
                outs.append(calibrate_traces("S", "T", self.base, spec=None, cfg=cfg, device="cpu", dtype="float32",
                                             items=self.items))
        es = _helpers("test_early_stop")
        self.assertTrue(es._same(outs[0], outs[1]))
        self.assertEqual(outs[0].metadata["calib_es_curve"], outs[1].metadata["calib_es_curve"])

    def test_kvlingo_trace_early_stop(self) -> None:
        from kvt.distill import DistillConfig, full_forward_kl, init_trainable
        from kvt.reason_distill import TraceObjective, distill_traces

        for lr, patience in ((0.02, 100), (0.02, 1), (5.0, 2)):
            cfg = DistillConfig(distill_rank=4, steps=4, eff_batch=2, lr=lr, eval_every=1, warmup_frac=0.25,
                                lr_schedule="constant", stopping="early_stop", es_patience=patience, distill_docs=5,
                                heldout_docs=3, data="traces", trace_tokens=10, continuation_len=10)
            checks = []
            torch.manual_seed(0)
            art = distill_traces("S", "T", self.base, spec=None, cfg=cfg, device="cpu", dtype="float32",
                                 items=self.items, on_check=lambda s, kl, a: checks.append((s, kl, a)))
            curve, best, stop = self._check_run(art, checks, patience, "distill")
            if patience == 100:
                self.assertEqual(sorted(curve), [0, 1, 2, 3, 4])
                self.assertEqual(best, min(curve, key=curve.get))
            if lr == 5.0:
                self.assertEqual(best, 0)
                self.assertEqual(art.metadata["distill_improved"], "false")
            self.assertEqual(art.metadata["distill_passes_per_item_cap"], "1.600")
        # the training objective's KL at step 0 (no grad) == the evaluation-path value, per val item
        params, coefs, lora, means = init_trainable(self.base, cfg, torch.device("cpu"))
        obj = TraceObjective(self.models["S"], self.models["T"], self.base, cfg, coefs=coefs, lora=lora, means=means,
                             teacher=None, plc=None, train_dev=torch.device("cpu"), rt_dtype=torch.float32)
        obj.masks = {}
        for j, it in enumerate(self.val):
            with torch.no_grad():
                train_path = float(obj.loss((list(it.ids), it.split, it.rows), 100 + j, pure_kl=True))
            indep = _independent_trace_kl(self.models["S"], self.models["T"], self.base, [it])
            self.assertAlmostEqual(train_path, indep, delta=1e-4 * max(1.0, indep))
        del full_forward_kl


# ----------------------------------------------------------------------------------------------- 4. configs
class TestTaskConfigs(unittest.TestCase):
    COUNTS = {"train_docs": 20, "train_docs_all": 20, "train_tokens": 90_000, "val_docs": 3, "val_tokens": 9000,
              "train_items": 74, "val_items": 8}

    def test_task_configs(self) -> None:
        from kvt.runconfig import RunConfig
        from kvt.task_configs import generic_configs, task_configs

        with mock.patch("kvt.taskdata.task_digest", lambda b: "e" * 64):
            rcs = task_configs("bamboo", self.COUNTS)
            g = generic_configs()
            for name, rc in rcs.items():
                again = RunConfig.from_dict(json.loads(json.dumps(rc.to_dict())))
                self.assertEqual((again.run_hash(), again.calib_key(), again.learned, again.base),
                                 (rc.run_hash(), rc.calib_key(), rc.learned, rc.base))
                self.assertEqual(rc.base.stride, 1)
                self.assertEqual(rc.base.token_cap, 200 * 32768)
                self.assertEqual(rc.seed, g[name].seed)
                self.assertNotEqual(rc.run_hash(), g[name].run_hash())
            hf, kv = rcs["heterofold"].learned, rcs["kvlingo"].learned
            # the declared differences only (+ the counts): everything else is the generic recipe
            gh = dataclasses.asdict(generic_configs()["heterofold"].learned)
            diff = {k for k, v in dataclasses.asdict(hf).items() if gh[k] != v}
            self.assertEqual(diff, {"n_train", "n_heldout", "context_len", "doc_overlap", "data", "trace_tokens",
                                    "item_views", "es_continuation"})
            gk = dataclasses.asdict(generic_configs()["kvlingo"].learned)
            diff = {k for k, v in dataclasses.asdict(kv).items() if gk[k] != v}
            self.assertEqual(diff, {"n_train", "n_heldout", "context_len", "continuation", "doc_overlap", "data",
                                    "trace_tokens"})
            self.assertEqual((hf.item_views, kv.steps * kv.eff_batch, hf.es_eval_every, kv.eval_every * kv.eff_batch),
                             (1280, 1280, 40, 40))
            self.assertIn("calib traces n74+8val T1024 views1280 rank16", rcs["heterofold"].slug())
            self.assertIn("distill traces n74+8val T1024 steps160x8 (17.30 passes/item)", rcs["kvlingo"].slug())
            a, d = rcs["heterofold"].stage_configs()[0], rcs["kvlingo"].stage_configs()[1]
            self.assertEqual((a.data, a.trace_tokens, a.item_views, d.data, d.trace_tokens),
                             ("traces", 1024, 1280, "traces", 1024))
            with self.assertRaises(ValueError):  # traces need a task corpus
                dataclasses.replace(rcs["heterofold"], base=generic_configs()["heterofold"].base)

    def test_old_hashes_unchanged(self) -> None:
        """BaseFit.token_cap / stage data fields at their defaults leave every pinned campaign hash unchanged."""
        from kvt.runconfig import from_learn_args

        rows = [ln.split("\t") for ln in (_HERE / "data" / "legacy_fits_1006.tsv").read_text().splitlines()
                if not ln.startswith(("#", "legacy_id\t"))]
        for lid, method, calib, flags, key, rh in rows[:40]:
            rc = from_learn_args(method, calib, flags.split() if flags else [])
            self.assertEqual((rc.calib_key(), rc.run_hash()), (key, rh), lid)
            self.assertNotIn("token_cap", rc.to_dict()["base"])


if __name__ == "__main__":
    unittest.main()
