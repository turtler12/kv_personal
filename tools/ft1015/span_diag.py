#!/usr/bin/env python3
"""1015 round-4 span diagnostic: on the eval's specific queries, A / B / T with the context = the annotated relevant
turns (bench qmsum_span, k = 2) vs the full transcript (bench qmsum, the same items, seeds 1-2). Gap closed
GC = (T − A) / (B − A), meeting-clustered CIs (joint resamples). Pre-registered rule in reports/1015_finetune_vs_transfer.md."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import reason_ci as RC  # noqa: E402
from report import arm_matrix, stat_str  # noqa: E402

ARMS = {"A": "A", "B": "B", "T": "A->B@rc-4b3e9ddea946"}


def main() -> int:
    span = RC.load_bench("qmsum_span").load()
    ids = [it.id for it in span]
    boot = RC.ClusterBoot([RC.item_cluster("qmsum", it) for it in span])
    for bench in ("qmsum_span", "qmsum"):
        v = {k: np.nanmean(arm_matrix({"label": k, "fits": [{"arm": a}]}, bench, "1.7B-8B", [1, 2], ids, 512)
                           ["scores"].reshape(-1, len(ids)), axis=0) for k, a in ARMS.items()}
        ba, ta = boot.mean(v["B"] - v["A"]), boot.mean(v["T"] - v["A"])
        gc = boot.ratio(v["T"] - v["A"], v["B"] - v["A"])
        print(f"{bench:11s} ({len(ids)} specific queries, k=2): A {v['A'].mean():.3f}  B {v['B'].mean():.3f}  "
              f"T {v['T'].mean():.3f} | B−A {stat_str(ba)} | T−A {stat_str(ta)} | GC {gc.est:.0%} [{gc.lo:.0%}, {gc.hi:.0%}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
