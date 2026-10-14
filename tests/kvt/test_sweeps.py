"""kvt/sweeps.py: one-knob sweeps are validated and couplings are explicit."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.runconfig import from_legacy_id  # noqa: E402
from kvt.sweeps import Sweep, diff, vary  # noqa: E402


class TestSweeps(unittest.TestCase):
    def test_docs_sweep_keeps_passes_per_doc(self) -> None:
        base = from_legacy_id("kv_r16_d500_v2@fineweb-16k-s16")
        sw = Sweep("kv-docs", base, "learned.n_train", [200, 500, 1000], couplings=("fixed_passes_per_doc",))
        sw.check()
        self.assertEqual([rc.learned.steps for rc in sw.points()], [160, 400, 800])
        self.assertEqual({round(rc.learned.passes_per_doc, 3) for rc in sw.points()}, {6.4})
        self.assertIs(sw.points()[1], base)  # the base value reuses the base run (and its legacy store slot)
        self.assertEqual(len({rc.calib_key() for rc in sw.points()}), 3)

    def test_uncoupled_docs_sweep_is_detected_as_two_knobs(self) -> None:
        base = from_legacy_id("kv_r16_d500_v2@fineweb-16k-s16")
        pt = vary(vary(base, "learned.n_train", 1000), "learned.steps", 800)
        self.assertEqual(set(diff(base, pt)), {"learned.n_train", "learned.steps"})
        sw = Sweep("bad", base, "learned.n_train", [1000])
        sw._points = [pt]  # a hand-made point that also moved steps
        with self.assertRaises(ValueError):
            sw.check()

    def test_equal_sample_context_sweep(self) -> None:
        base = from_legacy_id("hf_d50_nocal@fineweb-16k-s16")  # 50 docs x 16k @ s16 = 51.2k samples
        sw = Sweep("matched", base, "base.context_len", [4096, 8192, 16384, 32768], couplings=("fixed_base_samples",))
        sw.check()
        self.assertEqual([rc.base.n_train for rc in sw.points()], [200, 100, 50, 25])
        self.assertEqual({rc.base.samples for rc in sw.points()}, {51200})
        self.assertEqual({rc.base.stride for rc in sw.points()}, {16})  # stride never moves

    def test_corpus_swap_changes_only_the_corpus(self) -> None:
        base = from_legacy_id("hf_d200_cs1k_v2@fineweb-16k-s16-n200")
        sw = Sweep("domain", base, "base.corpus", ["fineweb", "domain:gutenberg-fiction"])
        sw.check()
        self.assertEqual(set(diff(base, sw.points()[1])), {"base.corpus"})

    def test_jobs_use_registered_run_configs(self) -> None:
        import os
        import tempfile
        from unittest import mock

        base = from_legacy_id("hf_d50_nocal@fineweb-16k-s16")
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KVT_RUNCONFIG_ROOT": d}):
            jobs = Sweep("s", base, "base.stride", [16, 8]).jobs(["1.7B-8B"], ["n2", "long_longhealth"], examples=500,
                                                                   fit_device="cuda:0")
        self.assertEqual(len(jobs), 2 * 3)
        legacy, new = jobs[:3], jobs[3:]
        self.assertTrue(all("--calibration fineweb-16k-s16-hf-d50-nocal" in j for j in legacy))  # base keeps its slot
        self.assertTrue(all("--run-config" in j for j in new))
        self.assertTrue(jobs[0].split("\t")[0].endswith("__fit__1.7B-8B"))
        self.assertTrue(all("--fit-device cuda:0" in j for j in jobs if "__fit__" in j))

    def test_points_identical_to_stored_runs_reuse_them(self) -> None:
        """A non-base point that equals a live stored run (same run_hash) replays that run's legacy command."""
        import json
        import os
        import tempfile
        from unittest import mock

        from kvt import store

        base = from_legacy_id("kv_r16_d500_v2@fineweb-16k-s16")
        twin = from_legacy_id("kv_r16_d200_s160@fineweb-16k-s16")  # = base with 200 docs at the same passes/doc
        sw = Sweep("kv-docs", base, "learned.n_train", [200, 500], couplings=("fixed_passes_per_doc",))
        self.assertEqual(sw.points()[0].run_hash(), twin.run_hash())
        with tempfile.TemporaryDirectory() as d, mock.patch.object(store, "MAPPER_ROOT", Path(d)), \
                mock.patch.dict(os.environ, {"KVT_RUNCONFIG_ROOT": d}):
            rec_path = store.config_path("1.7B", "8B", lam=0.01, stride=16, standardize=False,
                                         calib_key=twin.calib_key(), method=twin.method)
            rec_path.parent.mkdir(parents=True)
            rec_path.write_text(json.dumps({**twin.to_dict(), "calibration_preset": twin._preset,
                                            "flags": list(twin._flags), "legacy_ids": [twin.legacy_id]}))
            jobs = sw.jobs(["1.7B-8B"], ["n2"], examples=500, fit_device="cuda:0")
        self.assertTrue(jobs[0].startswith("kv_r16_d200_s160@fineweb-16k-s16__fit__"))
        self.assertIn(f"--calibration {twin._preset}", jobs[0])

    def test_fixed_learned_tokens_distill_context_grid(self) -> None:
        """Equal distillation tokens: docs x context constant, passes/doc constant, docs drawn at the context; the
        base point keeps its slot and the 4k point IS the campaign's 500 x 4k run."""
        base = from_legacy_id("kv_r16_d2000_s1600@fineweb-16k-s16")
        sw = Sweep("kv-matched", base, "learned.context_len", [1024, 4096, 8192, 16384],
                   couplings=("fixed_learned_tokens", "fixed_passes_per_doc", "draw_equals_context"))
        sw.check()
        pts = sw.points()
        self.assertIs(pts[0], base)
        self.assertEqual([(p.learned.n_train, p.learned.steps, p.learned.draw_len) for p in pts],
                         [(2000, 1600, 0), (500, 400, 4096), (250, 200, 8192), (125, 100, 16384)])
        self.assertEqual(pts[1].run_hash(), from_legacy_id("kv_r16_d500_L4k_D4k_v2@fineweb-16k-s16").run_hash())
        with self.assertRaises(ValueError):  # 1000 x 1024 tokens is 62.5 docs of 16k
            Sweep("x", from_legacy_id("kv_r16_d1000_s800@fineweb-16k-s16"), "learned.context_len", [16384],
                  couplings=("fixed_learned_tokens", "fixed_passes_per_doc", "draw_equals_context")).points()

    def test_legacy_v1_base_slot_is_refitted_not_replayed(self) -> None:
        """A legacy base whose slot holds an old-doc-order fit gets a fresh rc- slot (current order), never the
        historical preset (which would reuse the v1 mapper while the other points use the current order)."""
        import json
        import os
        import tempfile
        from unittest import mock

        from kvt import store

        import dataclasses

        base = from_legacy_id("hf_d50_cs2k@fineweb-2k-s2-sel6")
        sw = Sweep("s", base, "base.corpus", ["fineweb", "domain:atticus-contracts"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(store, "MAPPER_ROOT", Path(d)), \
                mock.patch.dict(os.environ, {"KVT_RUNCONFIG_ROOT": d}):
            rec_path = store.config_path("1.7B", "8B", lam=0.01, stride=2, standardize=False,
                                         calib_key=base.calib_key(), method=base.method)
            rec_path.parent.mkdir(parents=True)
            v1 = dataclasses.replace(base, legacy_v1_doc_order=True)
            rec_path.write_text(json.dumps({**v1.to_dict(), "calibration_preset": base._preset,
                                            "flags": list(base._flags), "legacy_ids": [base.legacy_id]}))
            jobs = sw.jobs(["1.7B-8B"], ["long_contractnli"], examples=500, fit_device="cuda:0")
        self.assertTrue(all("--run-config" in j for j in jobs), jobs)
        self.assertEqual(len({j.split("__")[0] for j in jobs}), 2)  # two distinct rc- slots


if __name__ == "__main__":
    unittest.main()


class TestExampleSpecs(unittest.TestCase):
    def test_every_example_spec_validates(self) -> None:
        import contextlib
        import io

        from kvt.sweeps import main

        import json

        # sweeps/1013_*.json are single RunConfig records (kvt/task_configs.py), not sweep specs
        specs = [p for p in sorted((Path(__file__).resolve().parents[2] / "sweeps").glob("*.json"))
                 if "run_hash" not in json.loads(p.read_text())]
        self.assertGreaterEqual(len(specs), 3)
        for spec in specs:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["show", str(spec)]), 0)
            self.assertIn("held fixed:", buf.getvalue())
