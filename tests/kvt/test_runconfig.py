"""kvt/runconfig.py: typed run configs reproduce every historical store key exactly, and new configs are explicit."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.runconfig import (BaseFit, CalibStage, RunConfig, from_learn_args,  # noqa: E402
                           from_legacy_id)

FIXTURE = Path(__file__).with_name("data") / "legacy_fits_1006.tsv"


def _rows():
    for line in FIXTURE.read_text().splitlines():
        if line.startswith("#") or line.startswith("legacy_id\t"):
            continue
        lid, method, calib, flags, key, rh = line.split("\t")
        yield lid, method, calib, flags.split() if flags else [], key, rh


class TestLegacyKeysPinned(unittest.TestCase):
    def test_every_campaign_fit_resolves_to_its_pinned_key(self) -> None:
        n = 0
        for lid, method, calib, flags, key, rh in _rows():
            rc = from_learn_args(method, calib, flags)
            self.assertEqual(rc.calib_key(), key, lid)
            self.assertEqual(rc.run_hash(), rh, lid)
            try:
                legacy = from_legacy_id(lid)
            except ValueError:  # one-off job names that are not grammar ids (e.g. selfxfer_ridge)
                continue
            self.assertEqual(legacy.calib_key(), key, lid)  # the id grammar agrees with the queued command
            n += 1
        self.assertGreater(n, 150)

    def test_explicit_fields_alone_rebuild_the_key(self) -> None:
        """Dropping the preset name and rebuilding the CalibrationSpec from the typed fields gives the same key:
        every run-defining base field is captured explicitly."""
        for lid, method, calib, flags, key, _ in _rows():
            rc = from_learn_args(method, calib, flags)
            again = RunConfig.from_dict(rc.to_dict())  # from_dict never sees the preset name
            self.assertEqual(again.calib_key(), key, lid)
            self.assertEqual(again.run_hash(), rc.run_hash(), lid)

    def test_every_preset_and_structural_token_round_trips(self) -> None:
        """from_dict(to_dict()) rebuilds the exact key for every registered preset and -t/-x/-ns/-sel/-n/-s combos
        (incl. -t<N> with N*1024 >= the base length, where draw_length > 0 but <= sequence_length)."""
        from kvt.calibration import CALIBRATIONS

        names = [n for n in list(CALIBRATIONS) if not n.startswith(("chat-", "identity"))]
        names += ["fineweb-16k-s16-t16", "fineweb-8k-t16", "fineweb-16k-s16-t4", "fineweb-16k-s16-n200-x",
                  "fineweb-32k-s16-x", "fineweb-16k-s16-ns2", "fineweb-1k-sel6", "fineweb-4k-s8-n50"]
        for name in names:
            for method, flags in (("ridge", []), ("heterofold", ["--no-calibrate"])):
                rc = from_learn_args(method, name, flags)
                self.assertEqual(RunConfig.from_dict(rc.to_dict()).calib_key(), rc.calib_key(), name)

    def test_old_doc_order_record_rebuilds_with_its_own_hash(self) -> None:
        from kvt.index import _rebuilt_record

        cfg = {**from_learn_args("ridge_distill", "fineweb-16k-s16-kv-r16-d500", ["--distill-rank", "16",
                                                                                 "--distill-docs", "500"]).to_dict(),
               "doc_order": "v1"}
        rec = _rebuilt_record(cfg, {"pair": "1.7B->8B", "selected_k": 2, "digest": "d", "status": "x"})
        rc = RunConfig.from_dict(rec)  # round-trips
        self.assertTrue(rc.legacy_v1_doc_order)
        self.assertNotEqual(rec["run_hash"], cfg["run_hash"])  # old-order run != current-order run

    def test_from_dict_refuses_a_record_that_does_not_rebuild(self) -> None:
        d = from_learn_args("ridge", "fineweb-16k-s16", []).to_dict()
        d["base"]["scan_limit"] += 1  # e.g. a record edited by hand / from a different code version
        with self.assertRaises(ValueError):
            RunConfig.from_dict(d)

    def test_stage_configs_equal_what_kvt_learn_builds(self) -> None:
        from kvt.attn_calib import AttnCalibConfig
        from kvt.cli import build_parser, learn_stage_configs

        for lid, method, calib, flags, _, _ in _rows():
            rc = from_learn_args(method, calib, flags)
            args = build_parser().parse_args(["learn", "--prefill", "A", "--decode", "B", "--map-method", method,
                                              "--calibration", calib, *flags])
            attn, distill = learn_stage_configs(args)
            mine_attn, mine_distill = rc.stage_configs()
            if method == "heterofold" and args.calibrate:
                want = AttnCalibConfig.resolve(attn)
                if want.cal_seq_len is None:  # None means "the base preset's length"; typed config is explicit
                    want = dataclasses.replace(want, cal_seq_len=rc.base.context_len)
                self.assertEqual(mine_attn, want, lid)
            if method == "ridge_distill":
                want = distill if args.calibrate else dataclasses.replace(
                    type(distill)(), nu=distill.nu, center_ridge=distill.center_ridge)
                norm = lambda c: dataclasses.replace(  # noqa: E731  draw_len == seq_len is the same as 0 ("seq_len")
                    c, distill_draw_len=0 if c.distill_draw_len in (0, c.distill_seq_len) else c.distill_draw_len)
                self.assertEqual(norm(mine_distill), norm(want), lid)


class TestNewConfigs(unittest.TestCase):
    BASE = BaseFit(corpus="fineweb", n_train=200, n_select=6, context_len=16384, stride=16, draw_len=0,
                   scan_limit=160_000)
    CAL = CalibStage(n_train=200, n_heldout=25, context_len=1024, epochs=4, rank=16, tail_window=64, lr=3e-4,
                     weight_decay=1e-4, grad_clip=1.0, init_std=0.02, key_kl_weight=1.0, key_out_weight=1.0,
                     value_eps=1e-6)

    def test_closed_form_matches_legacy_key(self) -> None:
        rc = RunConfig(method="ridge", base=self.BASE)
        self.assertEqual(rc.calib_key(), from_legacy_id("ridge@fineweb-16k-s16-n200").calib_key())
        self.assertEqual(rc.base.samples, 200 * 1024)

    def test_canonical_tag_tracks_every_learned_field(self) -> None:
        rc = RunConfig(method="heterofold", base=self.BASE, learned=self.CAL)
        seen = {rc.calib_key()}
        for f in dataclasses.fields(CalibStage):
            v = getattr(self.CAL, f.name)
            if isinstance(v, bool) or v is None:
                continue
            bumped = dataclasses.replace(self.CAL, **{f.name: type(v)(v * 2 if v else 1)})
            seen.add(RunConfig(method="heterofold", base=self.BASE, learned=bumped).calib_key())
        n = sum(1 for f in dataclasses.fields(CalibStage)
                if not isinstance(getattr(self.CAL, f.name), bool) and getattr(self.CAL, f.name) is not None)
        self.assertEqual(len(seen), n + 1)  # every hyperparameter change -> its own store key

    def test_slug_is_explicit(self) -> None:
        s = RunConfig(method="heterofold", base=self.BASE, learned=self.CAL).slug()
        for part in ("n200+6", "L16384", "s16", "scan160000", "calib n200+25", "L1024", "ep4"):
            self.assertIn(part, s)

    def test_registry_name_resolves_like_a_preset(self) -> None:
        import os
        import tempfile
        from unittest import mock

        from kvt import runconfig
        from kvt.calibration import CALIBRATIONS

        rc = RunConfig(method="heterofold", base=self.BASE, learned=self.CAL)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KVT_RUNCONFIG_ROOT": d}):
            name = runconfig.register(rc)
            self.assertEqual(name, f"rc-{rc.run_hash()}")
            self.assertEqual(runconfig.register(rc), name)  # idempotent
            self.assertEqual(CALIBRATIONS[name].key(), rc.calib_key())
            self.assertEqual(runconfig.load_registered(name).run_hash(), rc.run_hash())

    def test_cli_requires_explicit_calibration(self) -> None:
        from kvt.cli import main

        with self.assertRaises(SystemExit):
            main(["learn", "--prefill", "1.7B", "--decode", "8B"])
        with self.assertRaises(SystemExit):
            main(["evaluate-benchmark", "--prefill", "1.7B", "--decode", "8B", "--benchmarks", "piqa"])

    def test_method_stage_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RunConfig(method="ridge_distill", base=self.BASE, kv_nu=2, kv_center_ridge=False, learned=self.CAL)
        with self.assertRaises(ValueError):
            RunConfig(method="ridge_distill", base=self.BASE)  # nu / centering must be explicit


if __name__ == "__main__":
    unittest.main()
