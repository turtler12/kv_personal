"""CPU tests for crash-resume of the long fits (kvt/resume.py) and the robust (no-mmap, retrying) reads.

For each resumable stage a crash is simulated late (``KVT_TEST_CRASH_AT``), the same call is re-run, and the result
must equal an uninterrupted run (selection JSON / artifact digest), with the expensive early work NOT redone (call
counts):

* ridge stage 1 (sufficient-statistics path): crash inside select_k after doc j, inside the held-out NRMSE after doc
  j, and after fitting only some k -> re-run reuses the saved mappers (no statistics, no refit), the per-doc NRMSE sums
  and select_k's per-(k, doc) results (incl. the measured mapping time used by the tie-break);
* HeteroFold Recolor base (sufficient statistics): crash in the held-out NRMSE -> no refit;
* HeteroFold early stopping (corpus and traces): crash after check i -> no capture / training, recorded checks not
  re-scored, bitwise the uninterrupted artifact; the resume state is deleted afterwards;
* kvt.artifacts.load_safetensors_robust == safetensors.load_file (bitwise, all dtypes), transient ENOMEM retried.
"""

from __future__ import annotations

import errno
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
    spec = importlib.util.spec_from_file_location(f"_rs_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip_selection(sel: dict) -> dict:
    """The selection JSON without the fields that name the slot (path / calibration key)."""
    out = {k: v for k, v in sel.items() if k not in ("selected_path", "calibration")}
    out["candidates"] = [{k: v for k, v in c.items() if k != "path"} for c in sel["candidates"]]
    return out


class _Clock:
    """Deterministic time.perf_counter: every call advances by ``step`` seconds (each mapping 'takes' step s; whole
    seconds keep the differences exact in float)."""

    def __init__(self, step: float) -> None:
        self.t, self.step = 0.0, step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


@unittest.skipUnless(HAVE_TORCH, "torch required")
class RobustReadTest(unittest.TestCase):
    def test_safetensors_bitwise_and_mapper(self) -> None:
        from safetensors.torch import load_file, save_file

        from kvt.artifacts import load_safetensors_robust

        g = torch.Generator().manual_seed(0)
        tensors = {"f32": torch.randn(3, 5, generator=g), "bf16": torch.randn(7, generator=g).bfloat16(),
                   "f64": torch.randn(2, 2, generator=g).double(), "i64": torch.arange(9).reshape(3, 3),
                   "f16": torch.randn(4, generator=g).half(), "empty": torch.zeros(0, 4), "u8": torch.arange(5).byte(),
                   "scalar": torch.tensor(1.5)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.safetensors"
            save_file(tensors, str(path), metadata={"a": "b"})
            ref = load_file(str(path))
            got, meta = load_safetensors_robust(path)
            self.assertEqual(meta, {"a": "b"})
            self.assertEqual(sorted(got), sorted(ref))
            for k in ref:
                self.assertEqual((got[k].dtype, tuple(got[k].shape)), (ref[k].dtype, tuple(ref[k].shape)), k)
                self.assertTrue(torch.equal(got[k], ref[k]), k)
            # a mapper artifact round trip: same digest as the in-memory artifact
            from kvt.mapper import load_mapper_artifact, save_mapper_artifact

            art = _helpers("test_attn_calib_memory")._base(3, 4, k=2, seed=3)
            save_mapper_artifact(art, Path(d) / "m.safetensors")
            self.assertEqual(load_mapper_artifact(Path(d) / "m.safetensors").digest(), art.digest())

    def test_transient_enomem_retried_and_fatal_raised(self) -> None:
        import builtins

        import kvt.artifacts as A

        real_open = builtins.open
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.bin"
            data = os.urandom(3 * 1024 + 7)
            path.write_bytes(data)
            fails = {"n": 2}

            class Flaky:
                def __init__(self, f):
                    self.f = f

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    self.f.close()

                def seek(self, off):
                    return self.f.seek(off)

                def readinto(self, mv):
                    if fails["n"] and self.f.tell() >= 1024:  # fail mid-file, after the first chunk
                        fails["n"] -= 1
                        raise OSError(errno.ENOMEM, "Cannot allocate memory")
                    return self.f.readinto(mv)

                def read(self, n):
                    if fails["n"] and self.f.tell() >= 1024:
                        fails["n"] -= 1
                        raise OSError(errno.ENOMEM, "Cannot allocate memory")
                    return self.f.read(n)

            def flaky_open(p, *a, **kw):
                return Flaky(real_open(p, *a, **kw))

            with mock.patch.dict(os.environ, {"KVT_READ_BACKOFF_S": "0"}), mock.patch.object(builtins, "open",
                                                                                             flaky_open):
                self.assertEqual(bytes(A.read_bytes_robust(path, chunk_size=1024)), data)
                self.assertEqual(fails["n"], 0)
                fails["n"] = 2
                self.assertEqual(b"".join(A.iter_file_chunks(path, chunk_size=1024)), data)
                fails["n"] = 100  # persistent -> raised after KVT_READ_RETRIES
                with mock.patch.dict(os.environ, {"KVT_READ_RETRIES": "2"}), self.assertRaises(OSError):
                    A.read_bytes_robust(path, chunk_size=1024)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class RidgeResumeTest(unittest.TestCase):
    """kvt learn (ridge, KVT_STAGE1_MOMENTS=force on CPU), tiny models (tests/kvt/test_stage1_stream.py fixtures)."""

    def setUp(self) -> None:
        self.S1 = _helpers("test_stage1_stream")
        self.pipe = self.S1._Pipeline("setUp")
        self.pipe.setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"KVT_STAGE1_MOMENTS": "force", "KVT_RESUME_ROOT": self.tmp.name})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()
        self.pipe.tearDown()

    def _learn(self, tag: str, *, crash: str = "", clock: float = 1.0):
        import kvt.learn
        import kvt.mapper as M
        import kvt.select_k  # noqa: F401

        L, S = sys.modules["kvt.learn"], sys.modules["kvt.select_k"]

        calls = {"stats": 0, "fit": 0, "nrmse_docs": 0, "selk_docs": 0}
        stats, fit = L._stage1_moments, M.fit_transfer_map_from_moments
        cap = S.capture_content_cache

        def count(name, fn):
            def wrapped(*a, **kw):
                calls[name] += 1
                return fn(*a, **kw)
            return wrapped

        def cap_counted(model, docs, **kw):  # select_k / heldout_nrmse capture A once per doc they score
            calls["capA"] = calls.get("capA", 0) + (model is self.S1._models()["1.7B"])
            return cap(model, docs, **kw)

        env = {"KVT_TEST_CRASH_AT": crash} if crash else {}
        with mock.patch.object(L, "_stage1_moments", count("stats", stats)), \
                mock.patch.object(M, "fit_transfer_map_from_moments", count("fit", fit)), \
                mock.patch.object(S, "capture_content_cache", cap_counted), \
                mock.patch.object(S.time, "perf_counter", _Clock(clock)), \
                mock.patch.dict(os.environ, env):
            lm = L.learn("1.7B", "8B", calibration=self.pipe.spec(tag), device="cpu", fit_device="cpu",
                         dtype="float32", map_method="ridge", k_candidates=(1, 2, 3))
        return lm, calls

    def _selection(self, tag: str) -> dict:
        from kvt import store

        sel = store.selection_path("1.7B", "8B", lam=0.01, stride=1, standardize=False,
                                   calib_key=self.pipe.spec(tag).key(), method="ridge")
        return json.loads(sel.read_text())

    def _records(self, tag: str) -> dict:
        from kvt import store

        return {k: store.find("1.7B", "8B", k=k, lam=0.01, stride=1, standardize=False,
                              calib_key=self.pipe.spec(tag).key(), method="ridge") for k in (1, 2, 3)}

    def _crash_and_resume(self, tag: str, crash: str):
        from kvt.resume import SimulatedCrash

        with self.assertRaises(SimulatedCrash):
            self._learn(tag, crash=crash)
        return self._learn(tag)

    def test_crash_in_select_k_resumes_without_refit(self) -> None:
        from kvt import store
        from kvt.select_k import progress_path

        ref, ref_calls = self._learn("ref")
        self.assertEqual((ref_calls["stats"], ref_calls["fit"]), (1, 3))
        lm, calls = self._crash_and_resume("a", "select_k:doc1")  # 3 selection docs; docs 0, 1 finished
        self.assertEqual((calls["stats"], calls["fit"]), (0, 0))  # no statistics, no fit: the k's were saved
        self.assertEqual(calls["capA"], 1)  # select_k scored only the unfinished doc 2 (no NRMSE pass either)
        self.assertEqual(_strip_selection(self._selection("a")), _strip_selection(self._selection("ref")))
        self.assertEqual(lm.selected_k, ref.selected_k)
        self.assertEqual({k: (r.digest, r.nrmse) for k, r in self._records("a").items()},
                         {k: (r.digest, r.nrmse) for k, r in self._records("ref").items()})
        sel = store.selection_path("1.7B", "8B", lam=0.01, stride=1, standardize=False,
                                   calib_key=self.pipe.spec("a").key(), method="ridge")
        self.assertTrue(progress_path(sel).exists())  # the per-(k, doc) record stays next to the selection
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])  # resume state deleted once decided

    def test_resumed_mapping_time_is_the_stored_one(self) -> None:
        from kvt.resume import SimulatedCrash

        with self.assertRaises(SimulatedCrash):
            self._learn("t", crash="select_k:doc0", clock=1.0)  # doc 0 "takes" 1 s per k
        self._learn("t", clock=5.0)  # docs 1, 2 take 5 s
        for c in self._selection("t")["candidates"]:
            self.assertEqual(c["mean_mapping_ms"], (1000.0 + 5000.0 + 5000.0) / 3)

    def test_crash_in_heldout_nrmse_resumes_without_refit(self) -> None:
        self._learn("ref")
        lm, calls = self._crash_and_resume("b", "nrmse:doc1")
        self.assertEqual((calls["stats"], calls["fit"]), (0, 0))
        self.assertEqual(calls["capA"], 1 + 3)  # NRMSE: doc 2 only; select_k: 3 docs
        self.assertEqual(_strip_selection(self._selection("b")), _strip_selection(self._selection("ref")))
        self.assertEqual({k: (r.digest, r.nrmse) for k, r in self._records("b").items()},
                         {k: (r.digest, r.nrmse) for k, r in self._records("ref").items()})  # NRMSE bitwise

    def test_crash_after_some_fits_refits_only_the_rest(self) -> None:
        self._learn("ref")
        lm, calls = self._crash_and_resume("c", "ridge:fit2")  # k=1, 2 saved; k=3 not
        self.assertEqual((calls["stats"], calls["fit"]), (1, 1))
        self.assertEqual(_strip_selection(self._selection("c")), _strip_selection(self._selection("ref")))

    def test_changed_candidate_is_rescored(self) -> None:
        """select_k's checkpoint is per candidate digest: a refit k is scored afresh, the others are reused."""
        from kvt.resume import SimulatedCrash
        from kvt.select_k import _Progress

        with self.assertRaises(SimulatedCrash):
            self._learn("d", crash="select_k:doc1")
        from kvt import store

        sp = store.selection_path("1.7B", "8B", lam=0.01, stride=1, standardize=False,
                                  calib_key=self.pipe.spec("d").key(), method="ridge")
        recs = self._records("d")
        digests = {k: r.digest for k, r in recs.items()}
        p = _Progress(sp, selection=self.pipe.sel, dtype="float32", device="cpu", digests=digests, fresh=False)
        self.assertTrue(all(p.result(k, 1) is not None for k in (1, 2, 3)))
        p2 = _Progress(sp, selection=self.pipe.sel, dtype="float32", device="cpu",
                       digests={**digests, 2: "0" * 64}, fresh=False)
        self.assertIsNone(p2.result(2, 0))
        self.assertIsNotNone(p2.result(1, 0))
        p3 = _Progress(sp, selection=self.pipe.sel[:2], dtype="float32", device="cpu", digests=digests, fresh=False)
        self.assertIsNone(p3.result(1, 0))  # other selection docs -> nothing reused


@unittest.skipUnless(HAVE_TORCH, "torch required")
class RecolorBaseResumeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.S1 = _helpers("test_stage1_stream")
        self.pipe = self.S1._Pipeline("setUp")
        self.pipe.setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"KVT_STAGE1_MOMENTS": "force", "KVT_RESUME_ROOT": self.tmp.name})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()
        self.pipe.tearDown()

    def test_crash_in_heldout_nrmse(self) -> None:
        import kvt.learn

        L = sys.modules["kvt.learn"]
        from kvt.resume import SimulatedCrash

        def run(tag, crash=""):
            n = {"stats": 0}
            real = L._stage1_moments

            def counted(*a, **kw):
                n["stats"] += 1
                return real(*a, **kw)

            env = {"KVT_TEST_CRASH_AT": crash} if crash else {}
            with mock.patch.object(L, "_stage1_moments", counted), mock.patch.dict(os.environ, env):
                lm = L.learn("1.7B", "8B", calibration=self.pipe.spec(tag), device="cpu", fit_device="cpu",
                             dtype="float32", map_method="heterofold", calibrate=False)
            return lm, n["stats"]

        ref, n_ref = run("ref")
        self.assertEqual(n_ref, 1)
        with self.assertRaises(SimulatedCrash):
            run("x", crash="nrmse:doc0")
        lm, n = run("x")
        self.assertEqual(n, 0)  # the base was saved before the NRMSE
        self.assertEqual(lm.artifact.digest(), ref.artifact.digest())
        from kvt import store

        kw = dict(k=0, lam=0.01, stride=1, standardize=False, method="heterofold")
        self.assertEqual(store.find("1.7B", "8B", calib_key=self.pipe.spec("x").key(), **kw).nrmse,
                         store.find("1.7B", "8B", calib_key=self.pipe.spec("ref").key(), **kw).nrmse)
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])


@unittest.skipUnless(HAVE_TORCH, "torch required")
class EarlyStopResumeTest(unittest.TestCase):
    """HeteroFold early stopping (tests/kvt/test_early_stop.py fixtures): crash after check i, re-run."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"KVT_RESUME_ROOT": self.tmp.name})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def _corpus(self, crash: str = "", keep: list | None = None, budget: str | None = None):
        import kvt.attn_calib as ac
        from kvt.calibration import FINEWEB_1K

        h = _helpers("test_attn_calib_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = ac.AttnCalibConfig(rank=4, epochs=2, tail_window=8, cal_train=3, cal_heldout=2, lr=0.05,
                                 stopping="early_stop", es_eval_every=1, es_continuation=8, es_patience=100)
        n = {"capture": 0, "adamw": 0, "kl": 0}
        cap, adamw, kl = ac._native_attention_capture, torch.optim.AdamW, ac.e2e_heldout_kl

        def c_cap(*a, **kw):
            n["capture"] += 1
            return cap(*a, **kw)

        def c_adamw(*a, **kw):
            n["adamw"] += 1
            return adamw(*a, **kw)

        def c_kl(*a, **kw):
            n["kl"] += 1
            return kl(*a, **kw)

        torch.manual_seed(123)
        env = {"KVT_CALIB_HOST_GB": budget or "1000", **({"KVT_TEST_CRASH_AT": crash} if crash else {})}
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name],
                                                                                        tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
                mock.patch.object(ac, "_native_attention_capture", c_cap), \
                mock.patch.object(torch.optim, "AdamW", c_adamw), mock.patch.object(ac, "e2e_heldout_kl", c_kl), \
                mock.patch.dict("os.environ", env):
            art = ac.calibrate_artifact("S", "T", base, k=0, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                        config=cfg, keep_resume=keep)
        return art, n

    def test_corpus_crash_after_check(self) -> None:
        from kvt.resume import SimulatedCrash

        ref, n_ref = self._corpus()
        self.assertGreater(n_ref["capture"], 0)
        self.assertEqual(n_ref["kl"], 7 * 2)  # 7 checks x 2 held-out docs
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])  # cleared (no keep_resume)
        with self.assertRaises(SimulatedCrash):
            self._corpus(crash="early_stop:check2")  # checks 0, 1, 2 scored
        keep: list = []
        art, n = self._corpus(keep=keep)
        self.assertEqual((n["capture"], n["adamw"]), (0, 0))  # no capture, no training
        self.assertEqual(n["kl"], (7 - 3) * 2)  # only the unscored checks
        self.assertEqual(art.digest(), ref.digest())
        self.assertEqual(art.metadata, ref.metadata)
        self.assertEqual(len(keep), 1)
        self.assertTrue(keep[0].dir.exists())  # kept for the caller until the artifact is saved
        keep[0].clear()
        # a crash after the LAST check (e.g. while saving) resumes with nothing left to score
        with self.assertRaises(SimulatedCrash):
            self._corpus(crash="early_stop:check6")
        art2, n2 = self._corpus()
        self.assertEqual((n2["capture"], n2["adamw"], n2["kl"]), (0, 0, 0))
        self.assertEqual(art2.digest(), ref.digest())
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])

    def test_corpus_crash_after_layer_group(self) -> None:
        """Layer groups (tiny host budget -> one layer per group): a crash after group 1 resumes with the trained
        layers loaded, captures + trains only the missing layers, and returns the uninterrupted result bitwise."""
        from kvt.resume import SimulatedCrash

        tiny = "0.0000001"
        ref, n_ref = self._corpus(budget=tiny)
        with self.assertRaises(SimulatedCrash):
            self._corpus(crash="calibrate:group1", budget=tiny)  # layers of groups 0 and 1 saved
        art, n = self._corpus(budget=tiny)
        self.assertEqual(n_ref["adamw"], 4)  # 4 target layers, one optimizer each
        self.assertEqual(n["adamw"], 2)  # only the 2 layers the crashed run had not saved
        self.assertLess(n["capture"], n_ref["capture"])
        self.assertEqual(art.digest(), ref.digest())
        self.assertEqual(art.metadata, ref.metadata)
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])

    def test_traces_crash_after_check(self) -> None:
        import kvt.attn_calib as ac
        import kvt.task_stage2 as T
        from kvt.resume import SimulatedCrash

        h = _helpers("test_attn_calib_memory")
        ts = _helpers("test_task_stage2")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        base = h._base(3, 4, k=2, seed=3)
        train, val = ts._items(h.VOCAB, 5, 1, shared_docs=2), ts._items(h.VOCAB, 3, 2, shared_docs=3)
        info = {"used": 0, "looped": [], "mean_trace_tokens": 0.0, "path": "stub", "sha256": "0" * 64}
        items = (train, val, {**info, "used": 5}, {**info, "used": 3})
        cfg = ac.AttnCalibConfig(rank=4, epochs=1, lr=0.05, cal_train=5, cal_heldout=3, data="traces",
                                 trace_tokens=10, item_views=7, stopping="early_stop", es_eval_every=2,
                                 es_patience=100, es_continuation=10, warmup_frac=0.2)

        def run(crash=""):
            n = {"train": 0, "score": 0}
            tl, call = T.train_layers, T.TraceKL.__call__

            def c_train(*a, **kw):
                n["train"] += 1
                return tl(*a, **kw)

            def c_call(self_, art):
                n["score"] += 1
                return call(self_, art)

            torch.manual_seed(0)
            env = {"KVT_CALIB_HOST_GB": "1000", **({"KVT_TEST_CRASH_AT": crash} if crash else {})}
            with mock.patch("kvt.registry.load_model", lambda nm, **kw: SimpleNamespace(model=models[nm],
                                                                                          tokenizer=None)), \
                    mock.patch.object(T, "train_layers", c_train), mock.patch.object(T.TraceKL, "__call__", c_call), \
                    mock.patch.dict("os.environ", env):
                art = T.calibrate_traces("S", "T", base, spec=None, cfg=cfg, device="cpu", dtype="float32",
                                         items=items)
            return art, n

        ref, n_ref = run()
        self.assertEqual(n_ref["score"], 5)  # checks 0, 2, 4, 6, 7
        with self.assertRaises(SimulatedCrash):
            run(crash="early_stop:check1")
        art, n = run()
        self.assertEqual(n, {"train": 0, "score": 3})
        self.assertEqual(art.digest(), ref.digest())
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])


if __name__ == "__main__":
    unittest.main()



class DistillResumeTest(unittest.TestCase):
    """KVLingo distillation (tests/kvt/test_early_stop.py fixtures): crash after a held-out check, re-run resumes from
    the saved step and returns exactly the uninterrupted result (CPU, float32)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"KVT_RESUME_ROOT": self.tmp.name})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def _run(self, crash: str = "", keep: list | None = None, lr: float = 1e-2, **cfg_kw):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h = _helpers("test_distill_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (40,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=9, eff_batch=2, eval_every=2, distill_docs=3, heldout_docs=2, distill_seq_len=40,
                            continuation_len=8, distill_rank=4, lr=lr, **cfg_kw)
        n = {"steps": 0}
        step = torch.optim.AdamW.step

        def c_step(self_, *a, **kw):
            n["steps"] += 1
            return step(self_, *a, **kw)

        torch.manual_seed(0)
        env = {"KVT_TEST_CRASH_AT": crash} if crash else {}
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name],
                                                                                        tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
                mock.patch.object(torch.optim.AdamW, "step", c_step), mock.patch.dict("os.environ", env):
            art = distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                   config=cfg, keep_resume=keep)
        return art, n

    def _check(self, **cfg_kw) -> None:
        from kvt.resume import SimulatedCrash

        ref, n_ref = self._run(**cfg_kw)
        self.assertEqual(n_ref["steps"], 9)
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])  # cleared (no keep_resume)
        with self.assertRaises(SimulatedCrash):
            self._run(crash="distill:step4", **cfg_kw)  # checks after steps 2 and 4 saved
        keep: list = []
        art, n = self._run(keep=keep, **cfg_kw)
        self.assertEqual(n["steps"], 9 - 4)  # only the steps after the last saved check
        self.assertEqual(art.digest(), ref.digest())  # bitwise the uninterrupted result
        self.assertEqual(art.metadata, ref.metadata)
        self.assertEqual(len(keep), 1)
        self.assertTrue(keep[0].dir.exists())  # kept for the caller until the artifact is saved
        keep[0].clear()
        self.assertEqual(list(Path(self.tmp.name).glob("*/*")), [])

    def test_fixed_best_crash_resumes_bitwise(self) -> None:
        self._check()

    def test_early_stop_crash_resumes_bitwise(self) -> None:
        self._check(stopping="early_stop", lr_schedule="constant", es_patience=100)

    def test_early_stop_crash_at_the_stopping_check(self) -> None:
        """lr so large the held-out KL worsens: patience 1 stops early; a crash right at that check resumes to the
        same stopped result without another optimizer step."""
        from kvt.resume import SimulatedCrash

        kw = {"stopping": "early_stop", "lr_schedule": "constant", "es_patience": 1, "lr": 3.0}
        ref, _ = self._run(**kw)
        stop = int(ref.metadata["distill_es_stop_step"])
        self.assertLess(stop, 9)
        with self.assertRaises(SimulatedCrash):
            self._run(crash=f"distill:step{stop}", **kw)
        art, n = self._run(**kw)
        self.assertEqual(n["steps"], 0)
        self.assertEqual(art.digest(), ref.digest())
        self.assertEqual(art.metadata, ref.metadata)
