"""CPU tests of tools/heldout_kl.py (the stage-2 held-out KL of saved KVLingo mappers).

Tiny models (tests/kvt/test_distill_memory.py helpers) and patched-in docs; a short fit records, via the trajectory
``snapshot`` hook, the CURRENT map and the held-out KL the fit computed in-fit for it at every check. The tool, scoring
those maps (saved to safetensors and reloaded, as on the pod), must reproduce the in-fit numbers:

* EXACTLY (CPU fp32) for an ``adapter="full"`` fit (the fit's map is the saved W itself), on the chat natural path
  (per-doc held-out KLs) and on the FineWeb fixed path with batched held-out forwards (``KVT_DISTILL_EVAL_BATCH``),
  and the returned best artifact reproduces the fit's recorded best held-out KL exactly;
* exactly for the untrained base of a linear low-rank fit, and to fp32 rounding for its trained checkpoints (the file
  holds W0 + A @ B folded; the fit computed x W0 + (x A) B);
* several mappers in one call == one call each (shared rows / teacher memo, the teacher memo filled once), a kv_nu-only
  difference is accepted, a held-out-data difference refused.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import os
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

_ROOT = Path(__file__).resolve().parents[2]
LENS = [(30, 8), (30, 5), (40, 3), (24, 8), (30, 5), (30, 8)]  # (doc tokens, supervised): train 4, held-out 2


def _tool():
    spec = importlib.util.spec_from_file_location("_heldout_kl_tool", _ROOT / "tools" / "heldout_kl.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # (dataclasses resolve annotations through sys.modules)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestHeldoutKL(unittest.TestCase):
    def setUp(self) -> None:
        self.h = importlib.import_module("test_distill_memory")
        self.tool = _tool()
        self.S, self.T = self.h._model(3, seed=1, hidden=48), self.h._model(4, seed=2, hidden=64)
        g = torch.Generator().manual_seed(7)
        self.docs = {chat: [torch.randint(0, self.h.VOCAB, (n if chat else 40,), generator=g).tolist() for n, _ in LENS]
                     for chat in (True, False)}
        self.conts = [c for _, c in LENS]
        self.base = self.h._base(3, 4, k=2, seed=3)

    def _cfg(self, chat: bool, **kw):
        from kvt.distill import DistillConfig

        extra = dict(data="reasoning:am-qwen3", continuation_mode="natural") if chat else {}
        return DistillConfig(steps=4, eff_batch=2, eval_every=1, distill_docs=4, heldout_docs=2, distill_seq_len=48,
                             continuation_len=8, distill_rank=4, lr=1e-2, stopping="early_stop",
                             lr_schedule="constant", es_patience=100, **{**extra, **kw})

    def _patches(self, chat: bool, env: dict):
        docs, conts = self.docs[chat], self.conts
        models = {"S": self.S, "T": self.T}
        return [mock.patch("kvt.registry.load_model",
                           lambda name, **k: SimpleNamespace(model=models[name], tokenizer=None)),
                mock.patch("kvt.reasoning_corpus.distill_docs",
                           lambda data, tok, **k: (docs[:4], docs[4:], conts[:4], conts[4:])),
                mock.patch("kvt.reasoning_corpus.row_thinking", lambda *a, **k: None),
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **k: (docs[2:], docs[:2])),
                mock.patch.dict(os.environ, {"KVT_RESUME": "off", "KVT_TEACHER_STORE": "off", **env})]

    def _fit(self, cfg, chat: bool, env: dict | None = None):
        """(best artifact, [(steps done, in-fit held-out KL, current map artifact)] at every check)."""
        from contextlib import ExitStack

        from kvt.calibration import FINEWEB_1K
        from kvt.distill import distill_artifact

        snaps: list = []
        torch.manual_seed(0)
        with ExitStack() as st:
            for p in self._patches(chat, env or {}):
                st.enter_context(p)
            art = distill_artifact("S", "T", self.base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                   config=cfg, snapshot=lambda s, hl, a: snaps.append((s, hl, a)), snapshot_every=1)
        return art, snaps

    def _roundtrip(self, art, name: str):
        """Save + reload the artifact (the tool scores mapper FILES)."""
        import tempfile

        from kvt.mapper import load_mapper_artifact, save_mapper_artifact

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / f"{name}.safetensors"
            save_mapper_artifact(art, p)
            return load_mapper_artifact(p, device="cpu")

    def _score(self, evals, chat: bool, env: dict | None = None):
        from contextlib import ExitStack

        from kvt.calibration import FINEWEB_1K

        objs = [self.tool.Eval(name=n, cfg=c, spec=FINEWEB_1K, artifact=self._roundtrip(a, n),
                               info={"kv_nu": c.nu, "fit_logged": self.tool.fit_logged(dict(a.metadata))})
                for n, c, a in evals]
        sn, tn = SimpleNamespace(model=self.S, tokenizer=None), SimpleNamespace(model=self.T, tokenizer=None)
        with ExitStack() as st:
            for p in self._patches(chat, env or {}):
                st.enter_context(p)
            return self.tool.score("S", "T", objs, device="cpu", dtype="float32", models=(sn, tn, tn),
                                   log=lambda *_: None)

    def _check_exact(self, chat: bool, env: dict | None = None) -> None:
        cfg = self._cfg(chat, adapter="full")
        art, snaps = self._fit(cfg, chat, env)
        self.assertEqual([s for s, _, _ in snaps], [0, 1, 2, 3, 4])
        rec = self._score([(f"s{s}", cfg, a) for s, _, a in snaps] + [("best", cfg, art)], chat, env)
        got = {r["name"]: r for r in rec["evals"]}
        for s, hl, _a in snaps:  # the tool's KL of each map == the fit's in-fit held-out KL of that map, bit for bit
            self.assertEqual(got[f"s{s}"]["heldout_kl"], hl, s)
            self.assertEqual(len(got[f"s{s}"]["per_row_kl"]), 2)
        best = float(art.metadata["distill_best_heldout_kl"])  # recorded for adapter="full"
        self.assertEqual(got["best"]["heldout_kl"], best)
        self.assertEqual(got["best"]["fit_logged"]["best_kl"], best)
        self.assertEqual(got["best"]["minus_fit_logged_best"], 0.0)
        self.assertEqual(min(hl for _, hl, _ in snaps), best)
        self.assertEqual(rec["heldout"]["conts"], self.conts[4:] if chat else [8, 8])

    def test_full_adapter_exact_chat_natural(self) -> None:
        self._check_exact(chat=True)

    def test_full_adapter_exact_fineweb_batched(self) -> None:
        self._check_exact(chat=False, env={"KVT_DISTILL_BATCH": "2", "KVT_DISTILL_EVAL_BATCH": "2"})

    def test_linear_adapter_base_exact_trained_close(self) -> None:
        cfg = self._cfg(True)  # the default linear rank-4 adapter (the Mistral fits: rank 16)
        art, snaps = self._fit(cfg, True)
        rec = self._score([(f"s{s}", cfg, a) for s, _, a in snaps] + [("best", cfg, art)], True)
        got = {r["name"]: r["heldout_kl"] for r in rec["evals"]}
        self.assertEqual(got["s0"], snaps[0][1])  # untrained base: x W0 + (x A) 0 == x W0 exactly
        for s, hl, _a in snaps[1:]:
            self.assertAlmostEqual(got[f"s{s}"], hl, delta=1e-5 * abs(hl))
            self.assertNotEqual(hl, snaps[0][1])  # (trained: the maps did move)
        fl = rec["evals"][-1]["fit_logged"]  # early stop: the curve at its best check
        self.assertEqual(fl["best_kl"], min(hl for _, hl, _ in snaps))
        self.assertEqual(fl["base_kl"], snaps[0][1])
        self.assertAlmostEqual(got["best"], fl["best_kl"], delta=1e-5 * fl["best_kl"])

    def test_many_mappers_one_call_and_identity_guard(self) -> None:
        import kvt.distill as D

        cfg = self._cfg(True, adapter="full")
        _art, snaps = self._fit(cfg, True)
        cfg_nu = dataclasses.replace(cfg, nu=3)  # a kv_nu contrast: same learned stage, same held-out rows
        alone = [self._score([(f"s{s}", c, a)], True)["evals"][0]["heldout_kl"]
                 for (s, _, a), c in zip(snaps[1:3], (cfg, cfg_nu))]
        calls = []
        orig = D.prefill_heldout_teachers
        with mock.patch.object(D, "prefill_heldout_teachers", lambda *a, **k: (calls.append(1), orig(*a, **k))[1]):
            rec = self._score([("a", cfg, snaps[1][2]), ("b", cfg_nu, snaps[2][2])], True)
        self.assertEqual([r["heldout_kl"] for r in rec["evals"]], alone)
        self.assertEqual(len(calls), 1)  # one teacher pass for both mappers
        with self.assertRaises(SystemExit) as e:  # different held-out data -> refused
            self._score([("a", cfg, snaps[1][2]), ("c", dataclasses.replace(cfg, continuation_len=6), snaps[2][2])],
                        True)
        self.assertIn("continuation_len", str(e.exception))


class TestCli(unittest.TestCase):
    def test_parse_evals(self) -> None:
        tool = _tool()
        ap = SimpleNamespace(eval=["nu8=/r/a.json:m8.safetensors", "nu16=/r/b.json:/x/m16.safetensors"], mapper=None,
                             run_config=None)
        self.assertEqual(tool.parse_evals(ap), [("nu8", "/r/a.json", "m8.safetensors"),
                                                ("nu16", "/r/b.json", "/x/m16.safetensors")])
        ap = SimpleNamespace(eval=None, mapper=["/x/m1.safetensors", "m2.safetensors"], run_config="/r/a.json")
        self.assertEqual(tool.parse_evals(ap), [("m1", "/r/a.json", "/x/m1.safetensors"),
                                                ("m2", "/r/a.json", "m2.safetensors")])
        for bad in (SimpleNamespace(eval=None, mapper=["m"], run_config=None),
                    SimpleNamespace(eval=["nu8=/r/a.json"], mapper=None, run_config=None),
                    SimpleNamespace(eval=["a=r:m", "a=r:n"], mapper=None, run_config=None),
                    SimpleNamespace(eval=None, mapper=None, run_config=None)):
            with self.assertRaises(SystemExit):
                tool.parse_evals(bad)

    def test_policy_store_miss_never_samples(self) -> None:
        tool = _tool()
        with tool.no_policy_generation():  # (kvt.distill.policy_continuations imports kvt.reason.generate per call)
            from kvt.reason import generate

            with self.assertRaises(SystemExit):
                generate(None, [])

    def test_fit_logged(self) -> None:
        tool = _tool()
        meta = {"distill_best_step": "199", "distill_es_best_step": "200",
                "distill_es_curve": '{"0": 5.55, "195": 0.18, "200": 0.1706, "215": 0.172}'}
        self.assertEqual(tool.fit_logged(meta)["best_kl"], 0.1706)
        self.assertEqual(tool.fit_logged(meta)["best_step"], 199)
        self.assertEqual(tool.fit_logged(meta)["base_kl"], 5.55)
        self.assertIsNone(tool.fit_logged({})["best_kl"])
        self.assertEqual(tool.fit_logged({"distill_best_heldout_kl": "0.25", "distill_best_step": "3"})["best_kl"], 0.25)


if __name__ == "__main__":
    unittest.main()
