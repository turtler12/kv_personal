"""CPU tests for retrieval-weighted ridge (kvt.rwridge, ``--map-method rwridge``).

(a) uniform weights reproduce kvt.ridge.fit_centered_ridge (and fit_rwridge_map == fit_transfer_map);
(b) up-weighting a subset moves the solution toward fitting that subset;
(c) the attention-weight pass on a tiny random Qwen3: shape / finite / non-negative / zero for sinks
    and for keys with no eligible later query, and an exactness check of the per-token mass against
    the model's own eager attention probabilities (validates query RoPE + GQA grouping).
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

    # shared HPC node: nproc >> the CPU quota, and default oversubscription makes these tiny ops ~30x slower
    torch.set_num_threads(min(4, torch.get_num_threads()))
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestWeightedSolver(unittest.TestCase):
    def test_uniform_weights_equal_centered_ridge(self) -> None:
        from kvt.ridge import fit_centered_ridge
        from kvt.rwridge import fit_weighted_centered_ridge

        g = torch.Generator().manual_seed(0)
        for n, f in ((300, 24), (20, 40)):  # primal and dual (n < f) branches
            for standardize in (False, True):
                x = torch.randn(n, f, generator=g) * 3 + 1.5
                y = x @ torch.randn(f, 7, generator=g) + 0.1 * torch.randn(n, 7, generator=g) - 2
                ref = fit_centered_ridge(x, y, regularization=0.01, solve_dtype="float64", standardize=standardize)
                for scale in (1.0,):  # unit weights (temper_weights output has mean 1)
                    got = fit_weighted_centered_ridge(x, y, torch.full((n,), scale), regularization=0.01,
                                                      solve_dtype="float64", standardize=standardize)
                    torch.testing.assert_close(got.coef, ref.coef, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(got.x_mean, ref.x_mean, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(got.y_mean, ref.y_mean, atol=1e-5, rtol=1e-5)
        # float32 path (as used by learn) also matches
        x = torch.randn(500, 16, generator=g)
        y = torch.randn(500, 5, generator=g)
        ref = fit_centered_ridge(x, y, regularization=0.01, solve_dtype="float32")
        got = fit_weighted_centered_ridge(x, y, torch.ones(500), regularization=0.01, solve_dtype="float32")
        torch.testing.assert_close(got.coef, ref.coef, atol=1e-5, rtol=1e-4)

    def test_uniform_weight_map_equals_ridge_map(self) -> None:
        from kvt.layer_selection import score_source_target_layer_matrix
        from kvt.mapper import fit_transfer_map
        from kvt.rwridge import fit_rwridge_map

        g = torch.Generator().manual_seed(1)
        sk, sv = torch.randn(3, 1, 2, 120, 8, generator=g), torch.randn(3, 1, 2, 120, 8, generator=g)
        tk = torch.einsum("lbhsd,de->lbhse", sk[[1, 2, 0, 1]], torch.randn(8, 8, generator=g))
        tv = sv[[0, 0, 2, 1]] + 0.1 * torch.randn(4, 1, 2, 120, 8, generator=g)
        scores = score_source_target_layer_matrix(sk, sv, tk, tv, regularization=1e-6)
        ids = dict(source_model_id="a", source_revision="r" * 12, target_model_id="b", target_revision="r" * 12)
        for k in (1, 2):
            ref = fit_transfer_map(sk, sv, tk, tv, layer_scores=scores, k=k, ridge_lambda=0.01, **ids)
            got = fit_rwridge_map(sk, sv, tk, tv, torch.ones(4, 2, 120), layer_scores=scores, k=k,
                                  ridge_lambda=0.01, **ids)
            self.assertEqual(got.metadata["fit"], "rwridge")
            for lr, lg in zip(ref.layer_maps, got.layer_maps):
                self.assertEqual(lr.source_layers, lg.source_layers)
                for hr, hg in zip((*lr.key_maps, *lr.value_maps), (*lg.key_maps, *lg.value_maps)):
                    self.assertEqual((hr.kind, hr.target_head), (hg.kind, hg.target_head))
                    torch.testing.assert_close(hg.weights, hr.weights, atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(hg.x_mean, hr.x_mean, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(hg.y_mean, hr.y_mean, atol=1e-5, rtol=1e-5)

    def test_weighting_a_subset_fits_it_better(self) -> None:
        from kvt.ridge import fit_centered_ridge
        from kvt.rwridge import fit_weighted_centered_ridge

        g = torch.Generator().manual_seed(2)
        n, f = 400, 6
        x = torch.randn(n, f, generator=g)
        a, b = torch.randn(f, 3, generator=g), torch.randn(f, 3, generator=g)
        subset = torch.zeros(n, dtype=torch.bool)
        subset[:100] = True  # 1/4 of the samples follow map `a`, the rest map `b`
        y = torch.where(subset[:, None], x @ a + 1.0, x @ b - 1.0)
        w = torch.where(subset, 50.0, 1.0)
        plain = fit_centered_ridge(x, y, regularization=0.01, solve_dtype="float64")
        weighted = fit_weighted_centered_ridge(x, y, w, regularization=0.01, solve_dtype="float64")

        def sub_mse(m) -> float:
            return float((m.predict(x[subset].double()) - y[subset].double()).square().mean())

        self.assertLess(sub_mse(weighted), 0.2 * sub_mse(plain))
        self.assertLess((weighted.coef - a.double()).norm(), (plain.coef - a.double()).norm())

    def test_temper_weights(self) -> None:
        from kvt.rwridge import RWRidgeConfig, temper_weights

        raw = torch.rand(3, 2, 1000) ** 4 * 100
        raw[..., :5] = 0.0
        raw[2, 1] = 0.0  # a row with no mass -> uniform
        w = temper_weights(raw, RWRidgeConfig())
        torch.testing.assert_close(w.mean(-1), torch.ones(3, 2))
        self.assertTrue(bool((w > 0).all()))
        torch.testing.assert_close(w[2, 1], torch.ones(1000))
        ratio = w.amax(-1) / w.amin(-1)
        self.assertTrue(bool((ratio <= 100 + 1e-3).all()))  # clip [0.1, 10] bounds the dynamic range


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestAttentionMass(unittest.TestCase):
    def _model(self, attn: str, max_pos: int):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          max_position_embeddings=max_pos)
        cfg._attn_implementation = attn
        return Qwen3ForCausalLM(cfg).eval()

    def test_shape_and_zero_pattern(self) -> None:
        from kvt.rwridge import RWRidgeConfig, retrieval_attention_mass, retrieval_sample_weights

        model = self._model("sdpa", 4096)
        g = torch.Generator().manual_seed(3)
        docs = [torch.randint(0, 97, (2200,), generator=g).tolist(), torch.randint(0, 97, (2050,), generator=g).tolist()]
        stride = 4
        cfg = RWRidgeConfig(min_gap=512, query_every=64, query_block=8)
        raw = retrieval_attention_mass(model, docs, stride=stride, config=cfg)
        per_doc = [-(-len(d) // stride) for d in docs]
        self.assertEqual(tuple(raw.shape), (4, 2, sum(per_doc)))
        self.assertTrue(bool(torch.isfinite(raw).all()))
        self.assertTrue(bool((raw >= 0).all()))
        offset = 0
        for doc, n in zip(docs, per_doc):
            block = raw[..., offset:offset + n]
            pos = torch.arange(n) * stride  # captured position of each sample
            q_last = max(range(cfg.min_gap, len(doc), cfg.query_every))
            self.assertTrue(bool((block[..., pos < cfg.sinks] == 0).all()))        # sinks (window [0,4))
            self.assertTrue(bool((block[..., pos > q_last - cfg.min_gap] == 0).all()))  # no eligible query
            eligible = (pos >= cfg.sinks) & (pos <= q_last - cfg.min_gap)
            self.assertTrue(bool((block[..., eligible] > 0).all()))
            offset += n
        w = retrieval_sample_weights(model, docs, stride=stride, config=cfg)
        self.assertEqual(w.shape, raw.shape)
        torch.testing.assert_close(w.mean(-1), torch.ones(4, 2))

    def test_matches_eager_attention_probs(self) -> None:
        from kvt.rwridge import RWRidgeConfig, retrieval_attention_mass

        model = self._model("eager", 512)
        g = torch.Generator().manual_seed(4)
        doc = torch.randint(0, 97, (300,), generator=g).tolist()
        cfg = RWRidgeConfig(min_gap=64, query_every=16, query_block=5)
        got = retrieval_attention_mass(model, [doc], stride=1, config=cfg)  # [L, kv, T]
        with torch.no_grad():
            out = model(input_ids=torch.tensor([doc]), output_attentions=True)
        qpos = list(range(cfg.min_gap, len(doc), cfg.query_every))
        ref = torch.zeros_like(got)
        for layer, probs in enumerate(out.attentions):  # [1, q_heads, T, T]
            for q in qpos:
                row = probs[0, :, q, : q - cfg.min_gap + 1]  # eligible keys t <= q - min_gap
                ref[layer, :, : q - cfg.min_gap + 1] += row.view(2, 2, -1).sum(1)  # GQA: heads 2h, 2h+1 -> kv h
        ref[..., : cfg.sinks] = 0
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
        # stride aggregation = window sums of the per-token mass
        got4 = retrieval_attention_mass(model, [doc], stride=4, config=cfg)
        torch.testing.assert_close(got4, ref.view(4, 2, -1, 4).sum(-1), atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()


def test_weighted_solver_finite_on_ill_conditioned_dual() -> None:
    """More features than samples, large-scale features and 0.1-10 weights (the GPU smoke failure mode)."""
    import torch

    from kvt.rwridge import fit_weighted_centered_ridge

    torch.manual_seed(0)
    x = torch.randn(64, 512) * 300.0
    x[:, 256:] = x[:, :256] * 1.0001  # near-duplicate features -> near-singular
    y = torch.randn(64, 16)
    w = torch.rand(64) * 9.9 + 0.1
    fit = fit_weighted_centered_ridge(x, y, w, regularization=0.01, solve_dtype="float32")
    assert torch.isfinite(fit.coef).all()
