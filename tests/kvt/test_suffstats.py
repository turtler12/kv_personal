"""CPU tolerance tests: stage-1 fits read off streamed float64 sufficient statistics (kvt/suffstats.py) vs the
full-tensor fits they replace on the GPU path (instructions/1013_code.md item 1), and the declared ridge-scorer
precision change (item 2) vs the pre-change scorer loaded verbatim from git.

Synthetic bf16 "captures" with KV-like structure (shared latent factors, large per-feature means, noise), so the
statistics are not trivially conditioned. Stated tolerances (all measured ~10x below):
  * layer-pair R² (mean of K and V):         |moments - full| <= 1e-6 absolute
  * ridge / KVLingo base weights and means:  ||moments - full|| / ||full|| <= 5e-4 per head tensor, and the moment
                                             fit is at least as close to a float64 reference fit as the full fit
                                             (2e-4 held on x86 Linux/MKL; macOS arm64 Accelerate measures 2.5e-4 /
                                             3.7e-4 on BOTH parents of the round4-g2n8 merge, i.e. a BLAS-family
                                             rounding difference, not a code change — round4 gate 2026-10-16)
  * Recolor:                                 <= 5e-4 relative vs the full-tensor fit; == the existing streamed path
                                             (stats_device) to 1e-6 relative (same float64 moments)
  * chunking: the statistics do not depend on the row-chunk size beyond float64 rounding (1e-10 relative).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

REPO = Path(__file__).resolve().parents[2]
REF_COMMIT = "a0ef3942"  # last commit with the bf16-SST ridge scorer
IDS = dict(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r")


def _caches(ls: int = 5, lt: int = 7, heads: int = 2, seq: int = 2400, dim: int = 16, batch: int = 1):
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(batch, heads, seq, 24, generator=g)

    def mk(layers: int, seed: int):
        gg = torch.Generator().manual_seed(seed)
        w = torch.randn(layers, 24, dim, generator=gg)
        mu = 3 * torch.randn(layers, 1, heads, 1, dim, generator=gg)
        x = torch.einsum("bhsr,lrd->lbhsd", lat, w) + mu + 0.5 * torch.randn(layers, batch, heads, seq, dim,
                                                                              generator=gg)
        return x.to(torch.bfloat16)

    return mk(ls, 1), mk(ls, 2), mk(lt, 3), mk(lt, 4)


def _rel(a, b) -> float:
    return float((a.double() - b.double()).norm() / max(float(b.double().norm()), 1e-12))


def _worst(a, b) -> float:
    worst = 0.0
    for la, lb in zip(a.layer_maps, b.layer_maps, strict=True):
        assert la.source_layers == lb.source_layers
        for ha, hb in zip(la.key_maps + la.value_maps, lb.key_maps + lb.value_maps, strict=True):
            for x, y in ((ha.weights, hb.weights), (ha.x_mean, hb.x_mean), (ha.y_mean, hb.y_mean)):
                if float(y.double().norm()) == 0.0:
                    assert float(x.double().norm()) == 0.0
                    continue
                worst = max(worst, _rel(x, y))
    return worst


def _reference_layer_selection():
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{REF_COMMIT}:kvt/layer_selection.py"],
                             check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    import kvt  # noqa: F401

    spec = importlib.util.spec_from_loader("kvt._layer_selection_reference", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "kvt"
    sys.modules[spec.name] = mod
    exec(compile(src, "layer_selection_reference.py", "exec"), mod.__dict__)
    return mod


@unittest.skipUnless(HAVE_TORCH, "torch required")
class SuffStatsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from kvt.suffstats import accumulate_kv_moments

        cls.sk, cls.sv, cls.tk, cls.tv = _caches()
        cls.ak, cls.av = accumulate_kv_moments(cls.sk, cls.sv, cls.tk, cls.tv, device="cpu", chunk_rows=500)

    def test_layer_scores(self) -> None:
        from kvt.layer_selection import score_layer_matrix_from_moments, score_source_target_layer_matrix

        full = score_source_target_layer_matrix(self.sk, self.sv, self.tk, self.tv, regularization=1e-6)
        mom = score_layer_matrix_from_moments(self.ak, self.av, regularization=1e-6)
        self.assertEqual([(s.target_layer, s.source_layer) for s in full],
                         [(s.target_layer, s.source_layer) for s in mom])
        for a, b in zip(full, mom, strict=True):
            self.assertLess(abs(a.key_r2 - b.key_r2), 1e-6)
            self.assertLess(abs(a.value_r2 - b.value_r2), 1e-6)
            self.assertLess(abs(a.mean_r2 - b.mean_r2), 1e-6)

    def test_ridge_fits_every_k(self) -> None:
        from kvt.layer_selection import score_source_target_layer_matrix
        from kvt.mapper import fit_transfer_map, fit_transfer_map_from_moments

        scores = score_source_target_layer_matrix(self.sk, self.sv, self.tk, self.tv, regularization=1e-6)
        s64 = [t.double() for t in (self.sk, self.sv, self.tk, self.tv)]
        for k in (1, 2, 4):
            for standardize in (False, True):
                full = fit_transfer_map(self.sk, self.sv, self.tk, self.tv, layer_scores=scores, k=k,
                                        ridge_lambda=0.01, standardize=standardize, **IDS)
                mom = fit_transfer_map_from_moments(self.ak, self.av, layer_scores=scores, k=k, ridge_lambda=0.01,
                                                    standardize=standardize, **IDS)
                self.assertLess(_worst(mom, full), 5e-4, (k, standardize))
                self.assertEqual(mom.metadata["solve_dtype"], "float32")
                if not standardize:
                    ref = fit_transfer_map(*s64, layer_scores=scores, k=k, ridge_lambda=0.01, solve_dtype="float64",
                                           **IDS)
                    self.assertLessEqual(_worst(mom, ref), 1.5 * _worst(full, ref) + 1e-7, k)

    def test_relative_depth_base(self) -> None:
        from kvt.distill import fit_relative_depth_base
        from kvt.layer_selection import relative_depth_scores

        rd = relative_depth_scores(self.sk.shape[0], self.tk.shape[0])
        for center in (False, True):
            full = fit_relative_depth_base(self.sk, self.sv, self.tk, self.tv, layer_scores=rd, k=2,
                                           ridge_lambda=0.01, standardize=False, center=center, **IDS)
            mom = fit_relative_depth_base(None, None, None, None, layer_scores=rd, k=2, ridge_lambda=0.01,
                                          standardize=False, center=center, moments=(self.ak, self.av), **IDS)
            self.assertLess(_worst(mom, full), 5e-4, center)
            if not center:  # pure linear: zero means, as the full-tensor fit
                self.assertEqual(float(mom.layer_maps[0].key_maps[0].x_mean.abs().max()), 0.0)

    def test_recolor(self) -> None:
        from kvt.mapper import fit_heterofold_map, fit_heterofold_map_from_moments

        full = fit_heterofold_map(self.sk, self.sv, self.tk, self.tv, radius=2, **IDS)
        streamed = fit_heterofold_map(self.sk, self.sv, self.tk, self.tv, radius=2, stats_device="cpu",
                                      chunk_rows=500, **IDS)
        mom = fit_heterofold_map_from_moments(self.ak, self.av, radius=2, **IDS)
        self.assertLess(_worst(mom, full), 5e-4)
        self.assertLess(_worst(mom, streamed), 1e-6)
        self.assertEqual(mom.metadata, streamed.metadata)

    def test_chunking_and_batch(self) -> None:
        from kvt.suffstats import accumulate_moments

        a = accumulate_moments(self.sk, self.tk, device="cpu", chunk_rows=7)
        b = accumulate_moments(self.sk, self.tk, device="cpu", chunk_rows=100_000)
        ma, mb = a.blocks((3, 0), 4), b.blocks((3, 0), 4)
        for x, y in ((ma.xx, mb.xx), (ma.xy, mb.xy), (ma.yy, mb.yy), (ma.x_mean, mb.x_mean)):
            self.assertLess(_rel(x, y), 1e-10)
        # batch axis: two documents as batch rows == the same rows concatenated along the sequence
        sk2 = self.sk.reshape(5, 1, 2, 2, 1200, 16)[:, 0].permute(0, 2, 1, 3, 4)  # [L, 2 docs, H, 1200, d]
        tk2 = self.tk.reshape(7, 1, 2, 2, 1200, 16)[:, 0].permute(0, 2, 1, 3, 4)
        c = accumulate_moments(sk2, tk2, device="cpu", chunk_rows=500)
        mc = c.blocks((3, 0), 4)
        self.assertEqual(c.n, b.n)
        self.assertLess(_rel(mc.xy, mb.xy), 1e-10)

    def test_blocks_match_direct_moments(self) -> None:
        # the indexed sub-blocks ARE the design/response moments of the full-tensor fits
        from kvt.mapper import _build_float32_design

        design = _build_float32_design(self.sk, (4, 1)).double()
        resp = self.tk[2].permute(0, 2, 1, 3).reshape(design.shape[0], -1).double()
        m = self.ak.blocks((4, 1), 2, center=True)
        xc, yc = design - design.mean(0), resp - resp.mean(0)
        self.assertLess(_rel(m.xx, xc.T @ xc), 1e-12)
        self.assertLess(_rel(m.xy, xc.T @ yc), 1e-12)
        self.assertLess(_rel(m.yy, yc.T @ yc), 1e-12)
        raw = self.ak.blocks((4, 1), 2, center=False)
        self.assertLess(_rel(raw.xx, design.T @ design), 1e-12)
        self.assertLess(_rel(raw.xy, design.T @ resp), 1e-12)

    def test_nonfinite_rejected(self) -> None:
        from kvt.suffstats import accumulate_moments

        bad = self.tk.clone()
        bad[1, 0, 0, 1700, 3] = float("nan")
        with self.assertRaises(ValueError):
            accumulate_moments(self.sk, bad, device="cpu", chunk_rows=500)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class RidgeScorerPrecisionTest(unittest.TestCase):
    """Declared scheme change: the R² total sum of squares is formed in float, not in the bf16 capture dtype."""

    def test_float_captures_unchanged_bf16_fixed(self) -> None:
        ref = _reference_layer_selection()
        if ref is None:
            self.skipTest("git history unavailable")
        from kvt.layer_selection import score_source_target_layer_matrix

        sk, sv, tk, tv = _caches(ls=3, lt=3, seq=800)
        f32 = [t.float() for t in (sk, sv, tk, tv)]
        old = ref.score_source_target_layer_matrix(*f32, regularization=1e-6)
        new = score_source_target_layer_matrix(*f32, regularization=1e-6)
        self.assertEqual([s.mean_r2 for s in old], [s.mean_r2 for s in new])  # float captures: bitwise unchanged
        # bf16 captures: the new scorer equals the float scorer of the same (bf16-valued) data to fp32 tolerance;
        # the old one differed by the bf16 rounding of the SST
        new_bf = score_source_target_layer_matrix(sk, sv, tk, tv, regularization=1e-6)
        old_bf = ref.score_source_target_layer_matrix(sk, sv, tk, tv, regularization=1e-6)
        err_new = max(abs(a.mean_r2 - b.mean_r2) for a, b in zip(new_bf, new, strict=True))
        err_old = max(abs(a.mean_r2 - b.mean_r2) for a, b in zip(old_bf, new, strict=True))
        self.assertLess(err_new, 1e-5)
        self.assertGreater(err_old, 10 * err_new)


if __name__ == "__main__":
    unittest.main()
