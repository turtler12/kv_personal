"""CPU exactness tests for the Recolor moment-matching map (kvt.moment_match).

Recolor claims to match the target's first two moments exactly. These tests check the
covariance identity ``coefᵀ Sx coef == Sy`` and the mean identity directly in float64, and
confirm a Recolor map round-trips through the on-disk mapper artifact and applies via the
same centered-affine path the ridge uses.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - torch always present in the kvt env
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRecolorMoments(unittest.TestCase):
    def _sample(self, n: int, p: int, d: int, seed: int = 0):
        # A correlated source/target pair: y is a random linear image of x plus noise, so the
        # cross-covariance is non-trivial and both covariances are full rank.
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, p, generator=g, dtype=torch.float64)
        mix = torch.randn(p, d, generator=g, dtype=torch.float64)
        x = z + 0.3 * torch.randn(n, p, generator=g, dtype=torch.float64)
        y = z @ mix + 0.5 * torch.randn(n, d, generator=g, dtype=torch.float64)
        # Give the two spaces distinct means so the mean identity is a real check.
        x = x + 2.0
        y = y - 1.0
        return x, y

    def test_covariance_and_mean_identities(self) -> None:
        from kvt.moment_match import fit_recolor_map

        n, p, d = 4000, 48, 16
        x, y = self._sample(n, p, d)
        m = fit_recolor_map(x, y, solve_dtype="float64", jitter=1e-10)

        xc = x - x.mean(0)
        yc = y - y.mean(0)
        cov_x = (xc.T @ xc) / n
        cov_y = (yc.T @ yc) / n

        # Covariance identity: coefᵀ Σx coef == Σy.
        matched = m.coef.T @ cov_x @ m.coef
        self.assertTrue(
            torch.allclose(matched, cov_y, atol=1e-6, rtol=1e-5),
            msg=f"max abs cov error {float((matched - cov_y).abs().max()):.2e}",
        )

        # Mean identity: predicting the source mean returns the target mean exactly.
        pred_mean = (x.mean(0) - m.x_mean) @ m.coef + m.y_mean
        self.assertTrue(torch.allclose(pred_mean, y.mean(0), atol=1e-8))

    def test_square_case_recovers_rotation(self) -> None:
        # When p == d and y is an orthogonal rotation of a whitened x, Recolor should recover a
        # map whose covariance identity still holds exactly.
        from kvt.moment_match import fit_recolor_map

        n, d = 3000, 12
        x, y = self._sample(n, d, d, seed=1)
        m = fit_recolor_map(x, y, solve_dtype="float64", jitter=1e-10)
        xc = x - x.mean(0)
        yc = y - y.mean(0)
        cov_x = (xc.T @ xc) / n
        cov_y = (yc.T @ yc) / n
        matched = m.coef.T @ cov_x @ m.coef
        self.assertTrue(torch.allclose(matched, cov_y, atol=1e-6, rtol=1e-5))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRecolorArtifactRoundtrip(unittest.TestCase):
    def test_recolor_fits_linear_head_map_and_roundtrips(self) -> None:
        import tempfile

        from kvt.mapper import (
            LinearHeadMap,
            TargetLayerMap,
            TransferMapArtifact,
            _apply_head_maps,
            load_mapper_artifact,
            save_mapper_artifact,
        )
        from kvt.moment_match import fit_recolor_map

        # One target layer, 2 heads x 4 dims (d=8); source is k=2 layers of the same geometry
        # flattened (p=16) -> exactly the _fit_kind shape, just solved by Recolor.
        n, heads, dim = 2000, 2, 4
        d = heads * dim
        p = 2 * d
        g = torch.Generator().manual_seed(7)
        x = torch.randn(n, p, generator=g, dtype=torch.float32)
        y = x[:, :d] * 0.5 + 0.2 * torch.randn(n, d, generator=g, dtype=torch.float32) + 3.0
        fitted = fit_recolor_map(x, y, solve_dtype="float32")

        head_maps = [
            LinearHeadMap(
                weights=fitted.coef[:, h * dim : (h + 1) * dim].contiguous(),
                x_mean=fitted.x_mean.contiguous(),
                y_mean=fitted.y_mean[h * dim : (h + 1) * dim].contiguous(),
                source_layers=(0, 1),
                target_layer=0,
                target_head=h,
                kind="key",
                ridge_lambda=0.0,
            )
            for h in range(heads)
        ]
        value_maps = [
            LinearHeadMap(
                weights=torch.zeros(p, dim),
                x_mean=torch.zeros(p),
                y_mean=torch.zeros(dim),
                source_layers=(0, 1),
                target_layer=0,
                target_head=h,
                kind="value",
                ridge_lambda=0.0,
            )
            for h in range(heads)
        ]
        artifact = TransferMapArtifact(
            source_model_id="src",
            source_revision="r",
            target_model_id="tgt",
            target_revision="r",
            layer_maps=(
                TargetLayerMap(
                    target_layer=0,
                    source_layers=(0, 1),
                    key_maps=tuple(head_maps),
                    value_maps=tuple(value_maps),
                ),
            ),
            source_kv_heads=heads,
            head_dim=dim,
            metadata={"fit": "heterofold"},
        )

        # Apply via the shared centered-affine path; it takes features [batch, seq, p] and
        # broadcasts across heads, returning [batch, heads, seq, dim].
        feats = x[:3].reshape(1, 3, p).contiguous()
        applied = _apply_head_maps(feats, head_maps)
        # Head h should equal (feats - x_mean) @ coef[:, head slice] + y_mean[slice].
        for h in range(heads):
            expected = (feats[0] - fitted.x_mean) @ fitted.coef[
                :, h * dim : (h + 1) * dim
            ] + fitted.y_mean[h * dim : (h + 1) * dim]
            self.assertTrue(torch.allclose(applied[0, h], expected, atol=1e-5))

        try:
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest("safetensors not installed in this env (present in the kvt uv project)")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.safetensors"
            save_mapper_artifact(artifact, path)
            reloaded = load_mapper_artifact(path)
        self.assertEqual(reloaded.digest(), artifact.digest())


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestLayerAlignment(unittest.TestCase):
    def test_matches_paper_formula(self) -> None:
        from kvt.mapper import layer_alignment_neighborhood as nb

        ls, lr = 28, 36  # Qwen3 1.7B -> 4B

        def center(t: int) -> int:
            return round(t * (ls - 1) / (lr - 1))

        for t in range(lr):
            c = center(t)
            expected = tuple(sorted({min(max(c + off, 0), ls - 1) for off in (-4, 0, 4)}))
            self.assertEqual(nb(t, ls, lr), expected)
        # Endpoints clip into range; interior layers get all three.
        self.assertEqual(nb(0, ls, lr)[0], 0)
        self.assertEqual(nb(lr - 1, ls, lr)[-1], ls - 1)
        self.assertEqual(len(nb(18, ls, lr)), 3)

    def test_single_target_layer(self) -> None:
        from kvt.mapper import layer_alignment_neighborhood as nb

        self.assertEqual(nb(0, 10, 1), (0, 4))  # n_target==1 -> center 0, no div-by-zero


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestFitHeterofoldMap(unittest.TestCase):
    def test_assembles_fixed_neighborhood_artifact(self) -> None:
        from kvt.mapper import (
            fit_heterofold_map,
            layer_alignment_neighborhood,
            map_source_cache_to_target_cache,
        )

        g = torch.Generator().manual_seed(3)
        n_src, n_tgt, kv, seq, dim = 6, 8, 2, 60, 16  # tiny; dim even for later rope use
        shape_s = (n_src, 1, kv, seq, dim)
        shape_t = (n_tgt, 1, kv, seq, dim)
        sk = torch.randn(*shape_s, generator=g)
        sv = torch.randn(*shape_s, generator=g)
        tk = torch.randn(*shape_t, generator=g)
        tv = torch.randn(*shape_t, generator=g)
        art = fit_heterofold_map(
            sk, sv, tk, tv, radius=4, solve_dtype="float32",
            source_model_id="s", source_revision="r", target_model_id="t", target_revision="r",
        )
        self.assertEqual(len(art.layer_maps), n_tgt)
        self.assertEqual(art.metadata["fit"], "heterofold")
        for t, lm in enumerate(art.layer_maps):
            self.assertEqual(lm.source_layers, layer_alignment_neighborhood(t, n_src, n_tgt))
            self.assertEqual(len(lm.key_maps), kv)
            self.assertEqual(lm.key_maps[0].weights.shape, (len(lm.source_layers) * kv * dim, dim))
        # The artifact applies through the standard cache-mapping path.
        source = tuple((sk[i], sv[i]) for i in range(n_src))
        mapped = map_source_cache_to_target_cache(
            source, art, positions=torch.arange(seq), source_rope=None, target_rope=None
        )
        self.assertEqual(len(mapped), n_tgt)
        self.assertEqual(tuple(mapped[0].keys.shape), (1, kv, seq, dim))


if __name__ == "__main__":
    unittest.main()
