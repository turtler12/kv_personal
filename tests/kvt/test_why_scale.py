"""CPU tests of tools/why_scale.py (the streaming stage-1 fitter): window-chunked moment accumulation (RowBuffer, with
the per-window skip of the first captured rows) equals ONE-SHOT accumulation over the concatenated rows; the moments
checkpoint round-trips exactly; the k rung read off the streamed moments equals kvt's full-tensor relative-depth base
(uncentered) to float tolerance; the per-head rung equals a direct float64 per-head ridge on the rows; the spread rung
sp<nu> follows its layer rule, equals k<nu> at nu = all layers and a direct float64 ridge on its layer set; the shared
projection rung pca<r> at r = full dimension equals the all-layer k rung (and a direct float64 ridge), and a low rank
equals a direct ridge on the projected rows; sp / pca artifacts round-trip through kvt.mapper.load_mapper_artifact."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

REPO = Path(__file__).resolve().parents[2]
LS, LT, H, D = 5, 7, 2, 8


def _ws():
    spec = importlib.util.spec_from_file_location("why_scale", REPO / "tools" / "why_scale.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _window(n: int, seed: int):
    """Fake bf16 captures of one window [layers, 1, heads, n, dim] with shared latent structure + big means."""
    g = torch.Generator().manual_seed(seed)
    lat = torch.randn(1, H, n, 6, generator=g)

    def mk(layers: int, s: int):
        gg = torch.Generator().manual_seed(1000 + s)
        mix = torch.randn(layers, 6, D, generator=gg)
        mean = 3 * torch.randn(layers, 1, H, 1, D, generator=gg)
        x = torch.einsum("bhnf,lfd->lbhnd", lat, mix) + mean + 0.3 * torch.randn(layers, 1, H, n, D, generator=g)
        return x.to(torch.bfloat16)

    return mk(LS, 1), mk(LS, 2), mk(LT, 3), mk(LT, 4)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class WhyScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = _ws()
        cls.wins = [_window(n, i) for i, n in enumerate((37, 64, 5, 90, 41, 77))]

    def _streamed(self, skip: int, chunk_rows: int):
        from kvt.suffstats import MomentAccumulator

        kw = dict(source_layers=LS, target_layers=LT, kv_heads=H, source_dim=D, target_dim=D, device="cpu")
        acc_k, acc_v = MomentAccumulator(**kw), MomentAccumulator(**kw)
        buf = self.ws.RowBuffer(skip)
        for w in self.wins:
            buf.add(*w)
            if buf.rows >= chunk_rows:
                buf.flush(acc_k, acc_v)
        buf.flush(acc_k, acc_v)
        return acc_k, acc_v

    def _oneshot(self, skip: int):
        from kvt.suffstats import accumulate_kv_moments

        cat = [torch.cat([w[i][:, :, :, skip:] for w in self.wins], dim=3) for i in range(4)]
        return accumulate_kv_moments(*cat, device="cpu", chunk_rows=10**9), cat

    def _assert_same(self, a, b, tol=1e-10):
        self.assertEqual(a.n, b.n)
        for layers, t in (((0, 2), 3), ((4,), 0), (tuple(range(LS)), LT - 1)):
            for center in (True, False):
                ma, mb = a.blocks(layers, t, center=center), b.blocks(layers, t, center=center)
                for f in ("xx", "xy", "yy", "x_mean", "y_mean"):
                    x, y = getattr(ma, f), getattr(mb, f)
                    self.assertLessEqual(((x - y).norm() / y.norm()).item(), tol, f)

    def test_chunked_equals_oneshot(self):
        for skip in (0, 1, 3):
            (ok, ov), _ = self._oneshot(skip)
            for chunk in (1, 50, 10**6):
                sk, sv = self._streamed(skip, chunk)
                self._assert_same(sk, ok)
                self._assert_same(sv, ov)

    def test_checkpoint_roundtrip(self):
        sk, sv = self._streamed(1, 60)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.pt"
            self.ws.save_moments(p, sk, sv, {"tokens": 1})
            lk, lv, meta = self.ws.load_moments(p, "cpu")
        self.assertEqual(meta["tokens"], 1)
        for a, b in ((sk, lk), (sv, lv)):
            for f in self.ws.STATE_FIELDS:
                self.assertTrue(torch.equal(getattr(a, f), getattr(b, f)), f)
            self.assertEqual(a.n, b.n)
        self._assert_same(lk, sk, tol=0.0)

    def test_k_rung_equals_full_tensor_base(self):
        from kvt.distill import fit_relative_depth_base
        from kvt.layer_selection import relative_depth_scores

        (ok, ov), cat = self._oneshot(0)
        sk, sv = self._streamed(0, 50)
        for nu in (1, 2, LS):
            full = fit_relative_depth_base(*cat, layer_scores=relative_depth_scores(LS, LT), k=nu, ridge_lambda=0.01,
                                           standardize=False, center=False, source_model_id="s",
                                           source_revision="r", target_model_id="t", target_revision="r")
            got = self.ws.solve_rung(sk, sv, "k", nu, {"tokens": 0})
            for lf, lg in zip(full.layer_maps, got.layer_maps):
                self.assertEqual(lf.source_layers, lg.source_layers)
                for hf, hg in zip(lf.key_maps + lf.value_maps, lg.key_maps + lg.value_maps):
                    w, v = torch.as_tensor(hf.weights).double(), torch.as_tensor(hg.weights).double()
                    self.assertLessEqual(((w - v).norm() / w.norm()).item(), 2e-3)

    def test_per_head_rung_equals_direct_ridge(self):
        from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

        (_ok, _ov), cat = self._oneshot(0)
        sk, sv = self._streamed(0, 50)
        nu = 2
        art = self.ws.solve_rung(sk, sv, "ph", nu, {"tokens": 0})
        scores = relative_depth_scores(LS, LT)
        for lm in art.layer_maps:
            sel = select_top_k_source_layers(scores, target_layer=lm.target_layer, k=nu)
            self.assertEqual(lm.source_layers, sel)
            for kind, src, tgt, maps in (("k", cat[0], cat[2], lm.key_maps), ("v", cat[1], cat[3], lm.value_maps)):
                for h, hm in enumerate(maps):
                    x = torch.cat([src[s, 0, h] for s in sel], dim=-1).double()  # [rows, nu*D]
                    y = tgt[lm.target_layer, 0, h].double()
                    ref = torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ y)
                    w = torch.as_tensor(hm.weights).double()  # [nu*H*D, D], head h rows only
                    rows = torch.cat([torch.arange(j * H * D + h * D, j * H * D + (h + 1) * D) for j in range(nu)])
                    mask = torch.ones(w.shape[0], dtype=torch.bool)
                    mask[rows] = False
                    self.assertEqual(float(w[mask].abs().max()), 0.0)
                    self.assertLessEqual(((w[rows] - ref).norm() / ref.norm()).item(), 2e-3, (kind, h))

    def _direct(self, cat, layers, t, kind):
        """float64 uncentered ridge (lambda 0.01) on the rows: all heads of ``layers`` (in that order) -> target t."""
        src, tgt = (cat[0], cat[2]) if kind == "key" else (cat[1], cat[3])
        x = torch.cat([src[s, 0].permute(1, 0, 2).reshape(src.shape[3], H * D) for s in layers], dim=-1).double()
        y = tgt[t, 0].permute(1, 0, 2).reshape(tgt.shape[3], H * D).double()
        return x, y, torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ y)

    @staticmethod
    def _w(lm, kind):
        maps = lm.key_maps if kind == "key" else lm.value_maps
        return torch.cat([torch.as_tensor(m.weights).double() for m in maps], dim=1)  # [p, H*D]

    def test_parse_rungs(self):
        self.assertEqual(self.ws.parse_rungs("k2,ph28,sp8,pca1024"),
                         [("k", 2), ("ph", 28), ("sp", 8), ("pca", 1024)])
        for bad in ("x2", "sp", "pca0", "k-1"):
            with self.assertRaises(ValueError):
                self.ws.parse_rungs(bad)

    def test_spread_layer_rule(self):
        from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

        S, T = 28, 36
        scores = relative_depth_scores(S, T)
        for t in range(T):
            near = select_top_k_source_layers(scores, target_layer=t, k=1)[0]
            for nu in (1, 2, 4, 8, 16, S):
                sel = self.ws.spread_layers(S, T, t, nu)
                self.assertEqual(len(set(sel)), nu)
                self.assertEqual(sel[0], near)
                rank = select_top_k_source_layers(scores, target_layer=t, k=S)
                self.assertEqual(sel, tuple(s for s in rank if s in sel))  # relative-depth order
            self.assertEqual(set(self.ws.spread_layers(S, T, t, S)), set(range(S)))
        self.assertEqual(self.ws.spread_layers(S, T, 0, 8), (0, 1, 5, 9, 13, 17, 21, 25))
        self.assertEqual(set(self.ws.spread_layers(S, T, 35, 4)), {27, 4, 13, 23})
        self.assertEqual(set(self.ws.spread_layers(S, T, 17, 8)), {13, 1, 5, 9, 14, 17, 21, 25})  # c(17) = 13.1
        sc = self.ws.spread_scores(S, T, 8)
        for t in range(T):
            self.assertEqual(select_top_k_source_layers(sc, target_layer=t, k=8), self.ws.spread_layers(S, T, t, 8))

    def test_spread_rung(self):
        (_ok, _ov), cat = self._oneshot(0)
        sk, sv = self._streamed(0, 50)
        full_k = self.ws.solve_rung(sk, sv, "k", LS, {"tokens": 0})
        full_sp = self.ws.solve_rung(sk, sv, "sp", LS, {"tokens": 0})
        for a, b in zip(full_k.layer_maps, full_sp.layer_maps):
            self.assertEqual(a.source_layers, b.source_layers)
            for kind in ("key", "value"):
                self.assertTrue(torch.equal(self._w(a, kind), self._w(b, kind)))
        art = self.ws.solve_rung(sk, sv, "sp", 3, {"tokens": 0})
        for lm in art.layer_maps:
            self.assertEqual(lm.source_layers, self.ws.spread_layers(LS, LT, lm.target_layer, 3))
            for kind in ("key", "value"):
                _x, _y, ref = self._direct(cat, lm.source_layers, lm.target_layer, kind)
                w = self._w(lm, kind)
                self.assertLessEqual(((w - ref).norm() / ref.norm()).item(), 2e-3, (lm.target_layer, kind))

    def test_pca_full_rank_equals_all_layer_ridge(self):
        (_ok, _ov), cat = self._oneshot(0)
        sk, sv = self._streamed(0, 50)
        p = LS * H * D
        k_all = self.ws.solve_rung(sk, sv, "k", LS, {"tokens": 0})
        pca = self.ws.solve_rung(sk, sv, "pca", p, {"tokens": 0})
        self.assertEqual(pca.metadata["pca_rank"], str(p))
        for a, b in zip(k_all.layer_maps, pca.layer_maps):
            self.assertEqual(a.source_layers, b.source_layers)
            for kind in ("key", "value"):
                _x, _y, ref = self._direct(cat, b.source_layers, b.target_layer, kind)
                wk, wp = self._w(a, kind), self._w(b, kind)
                self.assertLessEqual(((wp - ref).norm() / ref.norm()).item(), 2e-3, (b.target_layer, kind))
                self.assertLessEqual(((wp - wk).norm() / wk.norm()).item(), 2e-3, (b.target_layer, kind))

    def test_pca_low_rank_equals_projected_ridge(self):
        (_ok, _ov), cat = self._oneshot(0)
        sk, sv = self._streamed(0, 50)
        r = 12
        eig = {"key": self.ws.source_eig(sk, 20), "value": self.ws.source_eig(sv, 20)}
        art = self.ws.solve_rung(sk, sv, "pca", r, {"tokens": 0}, eig)
        alone = self.ws.solve_rung(sk, sv, "pca", r, {"tokens": 0})  # own eigendecomposition: same map
        for lm, lm2 in zip(art.layer_maps, alone.layer_maps):
            for kind in ("key", "value"):
                x, y, _ = self._direct(cat, tuple(range(LS)), lm.target_layer, kind)  # natural layer order
                g = x.T @ x
                _ev, vec = torch.linalg.eigh(g)
                P = vec[:, -r:]
                z = x @ P
                b = torch.linalg.solve(z.T @ z + 0.01 * torch.eye(r, dtype=torch.float64), z.T @ y)
                ref = (P @ b).index_select(0, sk.source_index(lm.source_layers).cpu())  # rows in artifact order
                w = self._w(lm, kind)
                self.assertLessEqual(((w - ref).norm() / ref.norm()).item(), 2e-3, (lm.target_layer, kind))
                self.assertLessEqual(((w - self._w(lm2, kind)).norm() / w.norm()).item(), 1e-6)

    def test_artifacts_roundtrip(self):
        from kvt.mapper import load_mapper_artifact, save_mapper_artifact

        sk, sv = self._streamed(0, 50)
        with tempfile.TemporaryDirectory() as d:
            for kind, nu in (("sp", 3), ("pca", 16)):
                art = self.ws.solve_rung(sk, sv, kind, nu, {"tokens": 0})
                path = Path(d) / f"{kind}{nu}.safetensors"
                save_mapper_artifact(art, path)
                got = load_mapper_artifact(path)
                self.assertEqual(got.digest(), art.digest())
                self.assertEqual(got.metadata["why_scale_rung"], f"{kind}{nu}")
                for a, b in zip(art.layer_maps, got.layer_maps):
                    self.assertEqual(a.source_layers, b.source_layers)
                    for kk in ("key", "value"):
                        self.assertTrue(torch.equal(self._w(a, kk), self._w(b, kk)))
            timings = self.ws.solve_all(sk, sv, self.ws.parse_rungs("sp2,pca8,pca16"), Path(d), "t", {"tokens": 0})
            self.assertEqual(sorted(timings), ["pca16", "pca8", "sp2"])
            self.assertEqual(load_mapper_artifact(timings["pca16"]["path"]).digest(), timings["pca16"]["digest"])

    def test_split_windows(self):
        ids = list(range(10))
        self.assertEqual(self.ws.split_windows(ids, 4, 2, "split"), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        self.assertEqual(self.ws.split_windows(ids, 4, 3, "split"), [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(self.ws.split_windows(ids, 4, 2, "truncate"), [[0, 1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
