"""CPU tests for the trajectory snapshot hooks (tools/trajectory.py): kvt.distill.distill_artifact and
kvt.attn_calib.calibrate_artifact with ``snapshot=`` must (1) not change training or the returned artifact,
(2) start from the base map (step 0), (3) contain the map the stage itself selected; plus the constant lr schedule."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

_HERE = Path(__file__).resolve().parent


def _helpers(name: str):
    spec = importlib.util.spec_from_file_location(f"_traj_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _weights(art):
    return [torch.as_tensor(x).float() for lm in art.layer_maps for hm in (*lm.key_maps, *lm.value_maps)
            for x in (hm.weights, hm.y_mean)]


def _layer_weights(art, li: int):
    lm = art.layer_maps[li]
    return [torch.as_tensor(x).float() for hm in (*lm.key_maps, *lm.value_maps) for x in (hm.weights, hm.y_mean)]


def _close(a, b, tol: float = 1e-5) -> bool:
    return len(a) == len(b) and all(torch.allclose(x, y, atol=tol, rtol=tol) for x, y in zip(a, b, strict=True))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestDistillSnapshots(unittest.TestCase):
    def _run(self, snapshot=None, every: int = 0, schedule: str = "cosine"):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h = _helpers("test_distill_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (40,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=4, eff_batch=2, eval_every=1, distill_docs=3, heldout_docs=2, distill_seq_len=40,
                            continuation_len=8, distill_rank=4, lr=1e-2, lr_schedule=schedule)
        torch.manual_seed(0)
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])):
            art = distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                   config=cfg, snapshot=snapshot, snapshot_every=every)
        return art, base

    def test_snapshots(self) -> None:
        ref, base = self._run()
        snaps = []
        art, _ = self._run(lambda step, hl, a: snaps.append((step, hl, a)), every=1)
        self.assertTrue(_close(_weights(art), _weights(ref), 0.0))  # training and selection unchanged
        self.assertEqual([s for s, _, _ in snaps], [0, 1, 2, 3, 4])
        self.assertTrue(_close(_weights(snaps[0][2]), _weights(base)))  # step 0 = the base map
        best = int(art.metadata["distill_best_step"])  # optimizer-step index; snapshot after it = best + 1
        self.assertTrue(_close(_weights(snaps[best + 1][2]), _weights(art)))
        self.assertAlmostEqual(min(hl for _, hl, _ in snaps), min(hl for _, hl, _ in snaps[1:] + snaps[:1]))

    def test_constant_schedule(self) -> None:
        from kvt.distill import DistillConfig, _cosine_lr

        cfg = DistillConfig(steps=100, lr=1e-3, warmup_frac=0.05, lr_schedule="constant")
        self.assertAlmostEqual(_cosine_lr(0, cfg), 1e-3 / 5)
        self.assertEqual([_cosine_lr(s, cfg) for s in (5, 50, 99)], [1e-3] * 3)
        cos = DistillConfig(steps=100, lr=1e-3, warmup_frac=0.05)
        self.assertLess(_cosine_lr(99, cos), 1e-5)
        with self.assertRaises(ValueError):
            _cosine_lr(50, DistillConfig(steps=100, lr_schedule="linear"))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestCalibSnapshots(unittest.TestCase):
    def _run(self, snapshot=None, every: int = 0):
        import kvt.attn_calib as ac
        from kvt.calibration import FINEWEB_1K

        h = _helpers("test_attn_calib_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (48,), generator=g).tolist() for _ in range(5)]
        base = h._base(3, 4, k=2, seed=3)
        cfg = ac.AttnCalibConfig(rank=4, epochs=2, tail_window=8, cal_train=3, cal_heldout=2, lr=1e-2)
        torch.manual_seed(123)
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])):
            art = ac.calibrate_artifact("S", "T", base, k=0, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                        config=cfg, snapshot=snapshot, snapshot_every=every)
        return art, base

    def test_snapshots(self) -> None:
        ref, base = self._run()
        snaps = []
        art, _ = self._run(lambda step, hl, a: snaps.append((step, hl, a)), every=3)  # 3 docs/epoch -> per epoch
        self.assertTrue(_close(_weights(art), _weights(ref), 0.0))
        self.assertEqual([s for s, _, _ in snaps], [0, 3, 6])
        self.assertTrue(_close(_weights(snaps[0][2]), _weights(base)))
        for li in range(len(art.layer_maps)):  # every layer's selected map is one of its snapshots (epoch ends)
            self.assertTrue(any(_close(_layer_weights(a, li), _layer_weights(art, li)) for _, _, a in snaps), li)


if __name__ == "__main__":
    unittest.main()
