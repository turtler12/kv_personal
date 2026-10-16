#!/usr/bin/env python3
"""1015 round 4, DESCRIPTIVE: gap closed by the map, (T − A) / (B − A), and T − A, per context-length tercile, on both
benchmarks (k = 4, seeds 1-4; clusters = repositories / meetings; joint cluster resamples within a benchmark). On
QMSum the length is confounded with the meeting (one context per meeting).

    python tools/ft1015/length_terciles.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import reason_ci as RC  # noqa: E402
from report import arm_matrix, fit_rows, stat_str, stratum_stat  # noqa: E402

ARMS = {"deveval": {"A": "A", "B": "B", "T": "A->B@rc-90962817986b"},
        "qmsum": {"A": "A", "B": "B", "T": "A->B@rc-4b3e9ddea946"}}


def main() -> int:
    for bench, arms in ARMS.items():
        b = RC.load_bench(bench)
        items = b.load()
        ids = [it.id for it in items]
        v = {}
        for k, arm in arms.items():
            m = arm_matrix({"label": k, "fits": [{"arm": arm}]}, bench, "1.7B-8B", [1, 2, 3, 4], ids, b.max_new)
            v[k] = np.nanmean(m["scores"].reshape(-1, len(ids)), axis=0)
        rows = fit_rows(bench, "1.7B-8B", "A", 1, b.max_new)
        ctx = np.array([rows[i]["context_tokens"] for i in ids], dtype=float)
        cuts = np.quantile(ctx, [1 / 3, 2 / 3])
        terc = np.digitize(ctx, cuts)
        boot = RC.ClusterBoot([RC.item_cluster(bench, it) for it in items])
        print(f"\n{bench}: context tokens tercile cuts {cuts.astype(int).tolist()}")
        print("| tercile | items | ctx tokens median | A | B | T | T − A [95% CI] | gap closed (T−A)/(B−A) [95% CI] |")
        print("|---|---|---|---|---|---|---|---|")
        for t, nm in enumerate(("short", "mid", "long")):
            m = terc == t
            ta = stratum_stat(boot, v["T"] - v["A"], m)
            gc = boot.ratio(np.where(m, v["T"] - v["A"], 0.0), np.where(m, v["B"] - v["A"], 0.0))
            print(f"| {nm} | {int(m.sum())} | {int(np.median(ctx[m]))} | {v['A'][m].mean():.3f} | {v['B'][m].mean():.3f} | "
                  f"{v['T'][m].mean():.3f} | {stat_str(ta)} | {gc.est:.0%} [{gc.lo:.0%}, {gc.hi:.0%}] |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
