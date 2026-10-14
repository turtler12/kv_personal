"""CPU tests for the stage-1 streaming work (instructions/1013_code.md items 1, 6, 8), tiny random Qwen3 models (fp32,
CPU; nothing is downloaded):

* capture store (kvt/capstore.py): a stored capture is ``torch.equal`` to a fresh ``capture_content_cache``; a hit
  never loads the model; store off / store full fall back to the plain capture;
* select_k one selection doc at a time: the SAME NLL / attention cosine per candidate (exact float equality) and the
  same decision as the pre-change select_k (loaded verbatim from git);
* held-out NRMSE one doc at a time == the former concatenated-capture NRMSE (float64 summation order, 1e-6 rel);
* ``kvt learn`` end to end with the moment path (``KVT_STAGE1_MOMENTS=force`` on CPU) vs the full-tensor path
  (``off``): ridge (scores, every k, NRMSE, selected k), the HeteroFold Recolor base and the KVLingo base agree to
  the tolerances of tests/kvt/test_suffstats.py (2e-4 / 5e-4 relative on weights, NRMSE 1e-4 relative).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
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

REPO = Path(__file__).resolve().parents[2]
REF_COMMIT = "a0ef3942"  # pre-change select_k (all selection docs captured up front)
N_KV, HEAD_DIM, VOCAB = 2, 16, 97


def _model(layers: int, seed: int, hidden: int):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=N_KV, head_dim=HEAD_DIM,
                      max_position_embeddings=256, tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).eval()


_MODELS: dict[str, object] = {}


def _models():
    if not _MODELS:
        _MODELS["1.7B"] = _model(3, 1, 32)
        _MODELS["8B"] = _model(5, 2, 48)
    return _MODELS


def _fake_load(name, device="cpu", dtype="float32", **_kw):
    return SimpleNamespace(model=_models()[name], tokenizer=None)


def _docs(n: int, length: int, seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (length,), generator=g).tolist() for _ in range(n)]


def _reference(path: str, name: str):
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{REF_COMMIT}:{path}"],
                             check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    import kvt  # noqa: F401

    spec = importlib.util.spec_from_loader(f"kvt.{name}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "kvt"
    sys.modules[spec.name] = mod
    exec(compile(src, f"{name}.py", "exec"), mod.__dict__)
    return mod


def _rel(a, b) -> float:
    return float((a.double() - b.double()).norm() / max(float(b.double().norm()), 1e-12))


def _worst(a, b) -> float:
    worst = 0.0
    for la, lb in zip(a.layer_maps, b.layer_maps, strict=True):
        assert la.source_layers == lb.source_layers, (la.source_layers, lb.source_layers)
        for ha, hb in zip(la.key_maps + la.value_maps, lb.key_maps + lb.value_maps, strict=True):
            for x, y in ((ha.weights, hb.weights), (ha.x_mean, hb.x_mean), (ha.y_mean, hb.y_mean)):
                if float(torch.as_tensor(y).double().norm()) == 0.0:
                    continue
                worst = max(worst, _rel(torch.as_tensor(x), torch.as_tensor(y)))
    return worst


@unittest.skipUnless(HAVE_TORCH, "torch required")
class CaptureStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"KVT_CAPTURE_STORE": self.tmp.name,
                                                "KVT_CAPTURE_STORE_MIN_FREE_GB": "0"})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_store_equals_fresh_capture_and_hit_skips_model(self) -> None:
        from kvt.calibration import capture_content_cache
        from kvt.capstore import cached_capture

        docs = _docs(3, 40, 0) + _docs(1, 23, 1)  # variable-length docs
        ref_k, ref_v = capture_content_cache(_models()["8B"], docs, stride=3, dtype="float32")
        loader = mock.Mock(side_effect=_fake_load)
        k1, v1 = cached_capture("8B", docs, stride=3, dtype="float32", device="cpu", load_model_fn=loader)
        self.assertEqual(loader.call_count, 1)
        self.assertTrue(torch.equal(k1, ref_k) and torch.equal(v1, ref_v))
        k2, v2 = cached_capture("8B", docs, stride=3, dtype="float32", device="cpu", load_model_fn=loader)
        self.assertEqual(loader.call_count, 1)  # hit: no model load
        self.assertTrue(torch.equal(k2, ref_k) and torch.equal(v2, ref_v))
        # different stride / docs / model -> different entries
        cached_capture("8B", docs, stride=2, dtype="float32", device="cpu", load_model_fn=loader)
        cached_capture("1.7B", docs, stride=3, dtype="float32", device="cpu", load_model_fn=loader)
        self.assertEqual(loader.call_count, 3)
        self.assertEqual(len([d for d in Path(self.tmp.name).iterdir() if d.is_dir()]), 3)

    def test_store_off_and_full_fall_back(self) -> None:
        from kvt.calibration import capture_content_cache
        from kvt.capstore import cached_capture

        docs = _docs(2, 30, 3)
        ref_k, _ = capture_content_cache(_models()["1.7B"], docs, stride=2, dtype="float32")
        with mock.patch.dict(os.environ, {"KVT_CAPTURE_STORE": "off"}):
            k, _ = cached_capture("1.7B", docs, stride=2, dtype="float32", device="cpu", load_model_fn=_fake_load)
        self.assertTrue(torch.equal(k, ref_k))
        with mock.patch.dict(os.environ, {"KVT_CAPTURE_STORE_MIN_FREE_GB": "1e9"}):
            k, _ = cached_capture("1.7B", docs, stride=2, dtype="float32", device="cpu", load_model_fn=_fake_load)
        self.assertTrue(torch.equal(k, ref_k))
        self.assertEqual([d for d in Path(self.tmp.name).iterdir() if d.is_dir()], [])


class _Pipeline(unittest.TestCase):
    """Temp mapper store + capture store, tiny models and fixed docs patched into learn / select_k."""

    def setUp(self) -> None:
        import kvt.learn
        import kvt.select_k
        from kvt import store

        L, S = sys.modules["kvt.learn"], sys.modules["kvt.select_k"]

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.train, self.sel = _docs(6, 96, 10), _docs(3, 40, 11)  # 576 rows >> 96 features
        self.patches = [
            mock.patch.object(store, "MAPPER_ROOT", root / "mappers"),
            mock.patch.dict(os.environ, {"KVT_CAPTURE_STORE": str(root / "cap"),
                                         "KVT_CAPTURE_STORE_MIN_FREE_GB": "0", "KVT_BASE_CACHE": "off"}),
            mock.patch.object(L, "select_calibration_tokens", return_value=(self.train, self.sel)),
            mock.patch.object(S, "select_calibration_tokens", return_value=(self.train, self.sel)),
            mock.patch.object(L, "_tokenizer", return_value=None),
            mock.patch.object(L, "load_model", side_effect=_fake_load),
            mock.patch.object(S, "load_model", side_effect=_fake_load),
            mock.patch("kvt.registry.load_model", side_effect=_fake_load),
            mock.patch("torch.cuda.synchronize", lambda *a, **k: None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def spec(self, tag: str = ""):
        from kvt.calibration import fineweb_at

        import dataclasses

        return dataclasses.replace(fineweb_at(96, stride=1, train_sequences=6, selection_prompts=3, scan_limit=100),
                                   tag=tag)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class SelectKPerDocTest(_Pipeline):
    def test_same_metrics_and_decision_as_before(self) -> None:
        ref = _reference("kvt/select_k.py", "_select_k_reference")
        if ref is None:
            self.skipTest("git history unavailable")
        from kvt.learn import learn

        S = sys.modules["kvt.select_k"]
        spec = self.spec()
        with mock.patch.dict(os.environ, {"KVT_STAGE1_MOMENTS": "off"}):
            learn("1.7B", "8B", calibration=spec, device="cpu", fit_device="cpu", dtype="float32",
                  map_method="ridge", k_candidates=(1, 2))
        with mock.patch.object(ref, "load_model", side_effect=_fake_load), \
                mock.patch.object(ref, "select_calibration_tokens", return_value=(self.train, self.sel)):
            old = ref.select_k("1.7B", "8B", candidates=(1, 2), calibration=spec, device="cpu", dtype="float32",
                               force=True)
        new = S.select_k("1.7B", "8B", candidates=(1, 2), calibration=spec, device="cpu", dtype="float32",
                         force=True)
        for a, b in zip(old["candidates"], new["candidates"], strict=True):
            self.assertEqual(a["k"], b["k"])
            self.assertEqual(a["mean_selection_nll"], b["mean_selection_nll"])
            self.assertEqual(a["mean_attention_output_cosine"], b["mean_attention_output_cosine"])
            self.assertEqual(a["digest"], b["digest"])
        self.assertEqual(old["selected_k"], new["selected_k"])

    def test_heldout_nrmse_per_doc_equals_concatenated(self) -> None:
        from kvt import store
        from kvt.calibration import capture_content_cache
        from kvt.learn import _heldout_nrmse, learn
        from kvt.mapper import load_mapper_artifact
        from kvt.select_k import heldout_nrmse, load_pair

        spec = self.spec()
        with mock.patch.dict(os.environ, {"KVT_STAGE1_MOMENTS": "off"}):
            learn("1.7B", "8B", calibration=spec, device="cpu", fit_device="cpu", dtype="float32",
                  map_method="ridge", k_candidates=(1, 2))
        recs = {k: store.find("1.7B", "8B", k=k, lam=0.01, stride=1, standardize=False, calib_key=spec.key(),
                              method="ridge") for k in (1, 2)}
        arts = {k: load_mapper_artifact(r.path) for k, r in recs.items()}
        sk, sv = capture_content_cache(_models()["1.7B"], self.sel, stride=1, dtype="float32")
        tk, tv = capture_content_cache(_models()["8B"], self.sel, stride=1, dtype="float32")
        per_doc = heldout_nrmse(load_pair("1.7B", "8B", device="cpu", dtype="float32"), self.sel, arts,
                                device="cpu", dtype="float32")
        for k, art in arts.items():
            whole = _heldout_nrmse(art, sk, sv, tk, tv)
            self.assertAlmostEqual(per_doc[k], whole, delta=1e-6 * whole)
            self.assertAlmostEqual(per_doc[k], recs[k].nrmse, delta=1e-6 * whole)  # = the recorded value


@unittest.skipUnless(HAVE_TORCH, "torch required")
class LearnMomentsTest(_Pipeline):
    def _learn(self, mode: str, method: str, tag: str, **kw):
        from kvt.learn import learn

        with mock.patch.dict(os.environ, {"KVT_STAGE1_MOMENTS": mode}):
            return learn("1.7B", "8B", calibration=self.spec(tag), device="cpu", fit_device="cpu", dtype="float32",
                         map_method=method, **kw)

    def test_ridge_end_to_end(self) -> None:
        from kvt import store

        full = self._learn("off", "ridge", "full", k_candidates=(1, 2, 3))
        mom = self._learn("force", "ridge", "mom", k_candidates=(1, 2, 3))
        self.assertEqual(full.selected_k, mom.selected_k)
        for k in (1, 2, 3):
            kw = dict(k=k, lam=0.01, stride=1, standardize=False, method="ridge")
            a = store.find("1.7B", "8B", calib_key=self.spec("full").key(), **kw)
            b = store.find("1.7B", "8B", calib_key=self.spec("mom").key(), **kw)
            from kvt.mapper import load_mapper_artifact

            self.assertLess(_worst(load_mapper_artifact(b.path), load_mapper_artifact(a.path)), 2e-4, k)
            self.assertAlmostEqual(a.nrmse, b.nrmse, delta=1e-4 * a.nrmse)
        sel = store.selection_path("1.7B", "8B", lam=0.01, stride=1, standardize=False,
                                   calib_key=self.spec("mom").key(), method="ridge")
        import json

        self.assertEqual(json.loads(sel.read_text())["ridge_scorer"], "r2-float-sst-v2")

    def test_heterofold_base(self) -> None:
        # The GPU path before this change was the streamed Recolor (fit_heterofold_map(stats_device=...)); the moment
        # path reads the same float64 moments. (Vs the CPU full-tensor fit, Recolor's Procrustes SVD is too
        # ill-conditioned on random tiny models for a tight relative bound; see test_suffstats for real-ish data.)
        from kvt.calibration import capture_content_cache
        from kvt.mapper import fit_heterofold_map

        mom = self._learn("force", "heterofold", "mom", calibrate=False)
        sk, sv = capture_content_cache(_models()["1.7B"], self.train, stride=1, dtype="float32")
        tk, tv = capture_content_cache(_models()["8B"], self.train, stride=1, dtype="float32")
        streamed = fit_heterofold_map(sk, sv, tk, tv, radius=4, solve_dtype="float32", stats_device="cpu",
                                      source_model_id=mom.artifact.source_model_id,
                                      source_revision=mom.artifact.source_revision,
                                      target_model_id=mom.artifact.target_model_id,
                                      target_revision=mom.artifact.target_revision)
        self.assertLess(_worst(mom.artifact, streamed), 1e-5)

    def test_kvlingo_base(self) -> None:
        import kvt.learn
        from kvt.distill import DistillConfig

        L = sys.modules["kvt.learn"]
        from kvt.registry import resolve

        cfg = DistillConfig.resolve(None)
        kw = dict(spec=self.spec(), cfg=cfg, nu=2, ridge_lambda=0.01, standardize=False, device="cpu",
                  dtype="float32", fit_device="cpu", source_pin=resolve("1.7B"), target_pin=resolve("8B"),
                  train_tokens=self.train, selection_tokens=self.sel)
        full, n_full = L._fit_relative_depth_stage("1.7B", "8B", use_moments=False, **kw)
        mom, n_mom = L._fit_relative_depth_stage("1.7B", "8B", use_moments=True, **kw)
        self.assertLess(_worst(mom, full), 2e-4)
        self.assertAlmostEqual(n_full, n_mom, delta=1e-4 * n_full)


if __name__ == "__main__":
    unittest.main()
