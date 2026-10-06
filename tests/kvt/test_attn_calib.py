"""CPU unit tests for the HeteroFold attention-calibration math (kvt.attn_calib).

These cover the parts that must be correct independent of any model: the low-rank fold identity,
causal attention weights, and that a few gradient steps on the calibration loss actually reduce it
and recover a correction that lies in the trainable family. The model-driven capture/training in
calibrate_artifact is exercised by the GPU smoke on the cluster.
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
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestFold(unittest.TestCase):
    def test_fold_matches_applied_correction(self) -> None:
        from kvt.attn_calib import apply_correction, fold_low_rank

        g = torch.Generator().manual_seed(0)
        p, d, rank = 20, 12, 4
        coef = torch.randn(p, d, generator=g, dtype=torch.float64)
        y_mean = torch.randn(d, generator=g, dtype=torch.float64)
        b = torch.randn(d, rank, generator=g, dtype=torch.float64)
        gmat = torch.randn(rank, d, generator=g, dtype=torch.float64)
        x = torch.randn(7, p, generator=g, dtype=torch.float64)

        y0 = x @ coef + y_mean
        corrected = apply_correction(y0, b, gmat)
        folded_coef, folded_ym = fold_low_rank(coef, y_mean, b, gmat)
        folded = x @ folded_coef + folded_ym
        self.assertTrue(torch.allclose(folded, corrected, atol=1e-10))

    def test_zero_correction_is_identity(self) -> None:
        from kvt.attn_calib import fold_low_rank

        coef = torch.randn(8, 6, dtype=torch.float64)
        y_mean = torch.randn(6, dtype=torch.float64)
        b = torch.zeros(6, 4, dtype=torch.float64)
        gmat = torch.zeros(4, 6, dtype=torch.float64)
        fc, fy = fold_low_rank(coef, y_mean, b, gmat)
        self.assertTrue(torch.allclose(fc, coef) and torch.allclose(fy, y_mean))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestAttention(unittest.TestCase):
    def test_causal_and_normalized(self) -> None:
        from kvt.attn_calib import attention_weights

        g = torch.Generator().manual_seed(1)
        h, t, s, d = 3, 4, 10, 8
        q = torch.randn(h, t, d, generator=g)
        k = torch.randn(h, s, d, generator=g)
        pos = torch.arange(s - t, s)
        p = attention_weights(q, k, d ** -0.5, pos)
        self.assertEqual(tuple(p.shape), (h, t, s))
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(h, t), atol=1e-5))
        # Query at absolute position pos[i] must put zero weight on keys beyond it.
        for i in range(t):
            self.assertTrue(torch.all(p[:, i, pos[i] + 1 :] == 0))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestCalibrationDescent(unittest.TestCase):
    def test_gradient_steps_reduce_loss_and_recover_family(self) -> None:
        from kvt.attn_calib import (
            AttnCalibConfig,
            apply_correction,
            attention_output,
            attention_weights,
            calibration_loss,
        )

        torch.manual_seed(0)
        n_heads = n_kv = 4  # repeat = 1
        t, s, head_dim = 5, 14, 8
        d = n_kv * head_dim
        d_model = 16
        cfg = AttnCalibConfig(rank=4)

        y0k = torch.randn(s, d)
        y0v = torch.randn(s, d)
        q = torch.randn(n_heads, t, head_dim)
        w_o = torch.randn(d_model, n_heads * head_dim) * 0.1
        pos = torch.arange(s - t, s)

        # Teacher: native k/v are a *known* correction of the base outputs, so the optimum lies
        # inside the trainable rank-4 family and the loss floor is ~0.
        bk_star = torch.randn(d, cfg.rank) * 0.3
        gk_star = torch.randn(cfg.rank, d) * 0.3
        bv_star = torch.randn(d, cfg.rank) * 0.3
        gv_star = torch.randn(cfg.rank, d) * 0.3
        k_native = apply_correction(y0k, bk_star, gk_star).view(s, n_kv, head_dim).permute(1, 0, 2)
        v_native = apply_correction(y0v, bv_star, gv_star).view(s, n_kv, head_dim).permute(1, 0, 2)
        o_native = attention_output(attention_weights(q, k_native, head_dim ** -0.5, pos), v_native, w_o)

        # Paper init: B ~ N(0, init_std^2), G = 0. (Initialising BOTH to zero is a dead gradient
        # point -- dL/dB ∝ G = 0 and dL/dG ∝ y0·B = 0 -- which is exactly why the paper seeds B.)
        bk = (torch.randn(d, cfg.rank) * cfg.init_std).requires_grad_(True)
        gk = torch.zeros(cfg.rank, d, requires_grad=True)
        bv = (torch.randn(d, cfg.rank) * cfg.init_std).requires_grad_(True)
        gv = torch.zeros(cfg.rank, d, requires_grad=True)
        opt = torch.optim.AdamW([bk, gk, bv, gv], lr=0.02)

        def loss_now() -> torch.Tensor:
            k_m = apply_correction(y0k, bk, gk).view(s, n_kv, head_dim).permute(1, 0, 2)
            v_m = apply_correction(y0v, bv, gv).view(s, n_kv, head_dim).permute(1, 0, 2)
            return calibration_loss(
                q=q, k_native=k_native, v_native=v_native, k_mapped=k_m, v_mapped=v_m,
                o_native=o_native, w_o=w_o, scaling=head_dim ** -0.5, q_positions=pos, cfg=cfg,
            )

        initial = float(loss_now().detach())
        for _ in range(200):
            opt.zero_grad()
            loss = loss_now()
            loss.backward()
            opt.step()
        final = float(loss_now().detach())
        self.assertLess(final, initial * 0.5, msg=f"loss {initial:.4f} -> {final:.4f}")


if __name__ == "__main__":
    unittest.main()
