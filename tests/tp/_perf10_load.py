"""Perf scout (round 10): TP load-time breakdown. Not collected by pytest; torchrun on a GPU pod.

Wraps ``tests/tp/_perf4_load.py`` (``real`` / ``proto`` / ``glm``) and adds a synced timer on the FP8 ``dequantize``
of the streamed GQA path, so ``real`` splits into read+H2D / dequant / cut (``take``)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import _perf4_load as p4  # noqa: E402

import kvt.models.fp8_dequant as fq  # noqa: E402

_deq = fq.dequantize


def _timed_deq(*a, **k):  # noqa: ANN002, ANN003, ANN202
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _deq(*a, **k)
    torch.cuda.synchronize()
    p4.T["dequant"] += time.perf_counter() - t0
    p4.T["n_fp8"] += 1
    return out


fq.dequantize = _timed_deq

if __name__ == "__main__":
    p4.main()
