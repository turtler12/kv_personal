"""1016 warped-window arm: explicit per-target-layer source-layer override for the ridge_distill stage-1 base.

CPU-only. Covers: override_layer_scores selection semantics; resolve_layer_override (inline / JSON string /
file / env / "layers" wrapper); fit_relative_depth_base honouring the override and the artifact save->load
round-trip keeping TargetLayerMap.source_layers == the JSON; RunConfig hashing (set vs unset) and
stage_configs threading; and the full-tensor vs sufficient-statistics fit agreeing under an override.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from kvt.distill import DistillConfig, fit_relative_depth_base, resolve_layer_override  # noqa: E402
from kvt.layer_selection import override_layer_scores, select_top_k_source_layers  # noqa: E402
from kvt.mapper import load_mapper_artifact, save_mapper_artifact  # noqa: E402

N_SRC, N_TGT, HEADS, DIM, ROWS = 6, 8, 2, 4, 64


def _mapping() -> dict[str, list[int]]:
    """A deliberately non-proportional (warped) assignment with 4 layers per target."""
    out = {}
    for t in range(N_TGT):
        first = (t * 3 + 1) % N_SRC
        layers = [(first + j) % N_SRC for j in range(4)]
        out[str(t)] = layers
    return out


def _caches() -> tuple:
    g = torch.Generator().manual_seed(0)
    mk = lambda layers: torch.randn(layers, 1, HEADS, ROWS, DIM, generator=g)
    return mk(N_SRC), mk(N_SRC), mk(N_TGT), mk(N_TGT)


class TestOverrideScores(unittest.TestCase):
    def test_selects_listed_layers_in_listed_order(self) -> None:
        m = _mapping()
        scores = override_layer_scores(m, N_SRC, N_TGT, k=4)
        for t in range(N_TGT):
            self.assertEqual(select_top_k_source_layers(scores, target_layer=t, k=4), tuple(m[str(t)]))
            # k < len(list): the FIRST k listed layers (greedy ranking preserved)
            self.assertEqual(select_top_k_source_layers(scores, target_layer=t, k=2), tuple(m[str(t)][:2]))

    def test_rejects_short_out_of_range_duplicate(self) -> None:
        m = _mapping()
        with self.assertRaises(ValueError):  # missing a target layer
            override_layer_scores({k: v for k, v in m.items() if k != "3"}, N_SRC, N_TGT, k=4)
        with self.assertRaises(ValueError):  # short list
            override_layer_scores({**m, "3": m["3"][:2]}, N_SRC, N_TGT, k=4)
        with self.assertRaises(ValueError):  # out of range
            override_layer_scores({**m, "3": [0, 1, 2, N_SRC]}, N_SRC, N_TGT, k=4)
        with self.assertRaises(ValueError):  # duplicates
            override_layer_scores({**m, "3": [0, 0, 1, 2]}, N_SRC, N_TGT, k=4)


class TestResolveOverride(unittest.TestCase):
    def test_inline_json_string_file_and_env(self) -> None:
        m = _mapping()
        want = {int(t): tuple(v) for t, v in m.items()}
        self.assertEqual(resolve_layer_override(DistillConfig(layer_override=m)), want)
        self.assertEqual(resolve_layer_override(DistillConfig(layer_override=json.dumps(m))), want)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ov.json"
            p.write_text(json.dumps({"pair": "x", "layers": m}))  # documented export format
            self.assertEqual(resolve_layer_override(DistillConfig(layer_override=str(p))), want)
            with mock.patch.dict(os.environ, {"KVT_LAYER_OVERRIDE": str(p)}):
                self.assertEqual(resolve_layer_override(DistillConfig()), want)  # env fallback
                self.assertEqual(resolve_layer_override(None), want)
        self.assertIsNone(resolve_layer_override(DistillConfig()))
        with self.assertRaises(ValueError):
            resolve_layer_override(DistillConfig(layer_override="/nonexistent/ov.json"))


class TestFitSaveLoadRoundTrip(unittest.TestCase):
    def _fit(self, center: bool) -> tuple:
        sk, sv, tk, tv = _caches()
        m = _mapping()
        scores = override_layer_scores(m, N_SRC, N_TGT, k=4)
        art = fit_relative_depth_base(
            sk, sv, tk, tv, layer_scores=scores, k=4, ridge_lambda=0.01, standardize=False,
            center=center, source_model_id="src", source_revision="r0",
            target_model_id="tgt", target_revision="r0")
        return art, m

    def test_source_layers_match_json_and_roundtrip(self) -> None:
        for center in (False, True):  # uncentered = the champion recipe; centered = fit_transfer_map path
            art, m = self._fit(center)
            by_target = {lm.target_layer: lm.source_layers for lm in art.layer_maps}
            self.assertEqual(by_target, {int(t): tuple(v) for t, v in m.items()})
            for lm in art.layer_maps:  # per-head maps carry the same selection
                for hm in (*lm.key_maps, *lm.value_maps):
                    self.assertEqual(hm.source_layers, lm.source_layers)
                    self.assertEqual(hm.weights.shape[0], 4 * HEADS * DIM)  # capacity = 4 source layers
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "mapper.safetensors"
                save_mapper_artifact(art, p)
                back = load_mapper_artifact(p)
            self.assertEqual({lm.target_layer: lm.source_layers for lm in back.layer_maps}, by_target)
            self.assertEqual(back.digest(), art.digest())

    def test_override_changes_the_fit(self) -> None:
        sk, sv, tk, tv = _caches()
        from kvt.layer_selection import relative_depth_scores

        kw = dict(k=4, ridge_lambda=0.01, standardize=False, center=False, source_model_id="s",
                  source_revision="r", target_model_id="t", target_revision="r")
        a = fit_relative_depth_base(sk, sv, tk, tv, layer_scores=relative_depth_scores(N_SRC, N_TGT), **kw)
        b = fit_relative_depth_base(sk, sv, tk, tv,
                                    layer_scores=override_layer_scores(_mapping(), N_SRC, N_TGT, k=4), **kw)
        self.assertNotEqual(a.digest(), b.digest())

    def test_moments_fit_matches_full_tensor(self) -> None:
        from kvt.suffstats import accumulate_kv_moments

        sk, sv, tk, tv = _caches()
        scores = override_layer_scores(_mapping(), N_SRC, N_TGT, k=4)
        kw = dict(layer_scores=scores, k=4, ridge_lambda=0.01, standardize=False, center=False,
                  source_model_id="s", source_revision="r", target_model_id="t", target_revision="r")
        full = fit_relative_depth_base(sk, sv, tk, tv, **kw)
        acc_k, acc_v = accumulate_kv_moments(sk, sv, tk, tv, device=torch.device("cpu"))
        mom = fit_relative_depth_base(None, None, None, None, moments=(acc_k, acc_v), **kw)
        for lf, lm in zip(full.layer_maps, mom.layer_maps):
            self.assertEqual(lf.source_layers, lm.source_layers)
            for hf, hm in zip((*lf.key_maps, *lf.value_maps), (*lm.key_maps, *lm.value_maps)):
                torch.testing.assert_close(torch.as_tensor(hf.weights), torch.as_tensor(hm.weights),
                                           rtol=2e-4, atol=2e-5)


class TestRunConfigOverride(unittest.TestCase):
    BASE_SWEEP = Path(__file__).resolve().parents[2] / "sweeps" / "1015v_nu4.json"
    WARP_SWEEP = Path(__file__).resolve().parents[2] / "sweeps" / "1016_warp_7b.json"

    def test_hash_only_when_set_and_distinct(self) -> None:
        import dataclasses

        from kvt.runconfig import RunConfig

        base = RunConfig.from_dict(json.loads(self.BASE_SWEEP.read_text()))  # champion rebuilds unchanged
        ov = {str(t): [t % 3, (t + 1) % 3, (t + 2) % 3, 0] for t in range(4)}
        # distinct hash + tag when set; stable across key types / order
        warped = dataclasses.replace(base, kv_layer_override=ov, store_tag=None)
        self.assertNotEqual(warped.run_hash(), base.run_hash())
        self.assertNotEqual(warped.calib_key(), base.calib_key())
        as_int = dataclasses.replace(base, kv_layer_override={int(t): v for t, v in reversed(ov.items())},
                                     store_tag=None)
        self.assertEqual(as_int.run_hash(), warped.run_hash())

    def test_sweep_json_rebuilds_and_threads_to_distill_config(self) -> None:
        from kvt.runconfig import RunConfig

        if not self.WARP_SWEEP.exists():
            self.skipTest("sweeps/1016_warp_7b.json not present")
        rc = RunConfig.from_dict(json.loads(self.WARP_SWEEP.read_text()))  # raises if hashes don't rebuild
        _attn, distill = rc.stage_configs()
        resolved = resolve_layer_override(distill)
        self.assertEqual(len(resolved), 80)
        self.assertEqual({len(v) for v in resolved.values()}, {4})
        probe = json.loads((Path(__file__).resolve().parents[2] / "sweeps" / "overrides"
                            / "warp_q25-7B-to-q25-72B_ckaK.json").read_text())["layers"]
        self.assertEqual(resolved, {int(t): tuple(v) for t, v in probe.items()})
        base_rc = RunConfig.from_dict(json.loads(self.BASE_SWEEP.read_text()))
        # single knob: identical except the override (same learned stage, nu, seed, base docs)
        self.assertEqual(rc.learned, base_rc.learned)
        self.assertEqual((rc.kv_nu, rc.kv_center_ridge, rc.seed), (base_rc.kv_nu, base_rc.kv_center_ridge,
                                                                   base_rc.seed))
        self.assertEqual(rc.base, base_rc.base)


if __name__ == "__main__":
    unittest.main()
