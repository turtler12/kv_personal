#!/usr/bin/env python3
"""1015 cross-benchmark test (QMSum design, pre-registered): Δ = T − F* per benchmark, interaction Δ_DevEval − Δ_QMSum.

Each benchmark's Δ uses its own cluster bootstrap (DevEval: repositories, QMSum: meetings; tools/reason_ci.ClusterBoot,
10,000 resamples); the two bootstraps are independent, so the interaction's resample i = Δ_DevEval[i] − Δ_QMSum[i]
(variances add). QMSum extras: mean words / ROUGE-L per arm, and strata by per-item B − A tercile (strata on A/B seeds
1-2, all arms measured on seeds 3-4 for A/B and their own samples otherwise).

    python tools/ft1015/interaction.py spec.json      # {"deveval": {"t": arm, "f": arm}, "qmsum": {...}, arms...}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import reason_ci as RC  # noqa: E402
from report import arm_matrix, fit_rows  # noqa: E402


def per_item(bench: str, spec_arm: dict, ids: list[str], first_max_new: int) -> tuple[np.ndarray, dict]:
    m = arm_matrix(spec_arm, bench, spec_arm.get("pair", "1.7B-8B"), spec_arm.get("seeds", [1, 2, 3, 4]), ids,
                   first_max_new)
    if m["missing"]:
        raise SystemExit(f"{bench} {spec_arm['label']}: missing {m['missing'][:4]}")
    return np.nanmean(m["scores"].reshape(-1, len(ids)), axis=0), m


def boots(bench: str, v: np.ndarray, items: list) -> tuple[float, np.ndarray, "RC.ClusterBoot"]:
    b = RC.ClusterBoot([RC.item_cluster(bench, it) for it in items])
    s = b._sums(v)
    return float(s.sum() / b.cnt.sum()), (b.W @ s) / b.wcnt, b


def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x[np.isfinite(x)], [2.5, 97.5])
    return float(lo), float(hi)


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = {}
    for bench in ("deveval", "qmsum"):
        b = RC.load_bench(bench)
        items = b.load()
        ids = [it.id for it in items]
        t, _ = per_item(bench, spec[bench]["t"], ids, b.max_new)
        f, _ = per_item(bench, spec[bench]["f"], ids, b.max_new)
        pt, bt, _ = boots(bench, t - f, items)
        out[bench] = {"delta": pt, "boots": bt, "ci": ci(bt), "t": float(t.mean()), "f": float(f.mean()),
                      "items": items, "ids": ids, "max_new": b.max_new}
        print(f"{bench}: T {t.mean():.3f}  F* {f.mean():.3f}  Δ = T − F* = {pt:+.3f} [{ci(bt)[0]:+.3f}, {ci(bt)[1]:+.3f}]")
    inter = out["deveval"]["boots"] - out["qmsum"]["boots"]
    pi = out["deveval"]["delta"] - out["qmsum"]["delta"]
    lo, hi = ci(inter)
    q_lo, q_hi = out["qmsum"]["ci"]
    print(f"interaction Δ_DevEval − Δ_QMSum = {pi:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if q_lo > 0:
        verdict = "FALSIFIED (T − F* on QMSum has its CI above 0)"
    elif lo > 0 and q_hi < 0.03:
        verdict = "SUPPORTED (interaction CI above 0 and T − F* on QMSum below +.03)"
    else:
        verdict = "INCONCLUSIVE"
    print("pre-registered verdict:", verdict)
    # QMSum extras: words / ROUGE-L per arm, B − A terciles
    q = out["qmsum"]
    rows_w = {}
    for lab, sa in spec.get("qmsum_arms", {}).items():
        ws, rl = [], []
        for sd in sa.get("seeds", [1, 2, 3, 4]):
            for fa in sa["fits"]:
                r = fit_rows("qmsum", fa.get("pair", "1.7B-8B"), fa["arm"], sd, q["max_new"])
                if r:
                    ws += [x.get("words") or 0 for x in r.values()]
                    rl += [x.get("rougeL") or 0 for x in r.values()]
        rows_w[lab] = (float(np.mean(ws)) if ws else float("nan"), float(np.mean(rl)) if rl else float("nan"))
    if rows_w:
        print("\n| arm | mean words | ROUGE-L |\n|---|---|---|")
        for lab, (w, r) in rows_w.items():
            print(f"| {lab} | {w:.1f} | {r:.3f} |")
    st = spec.get("qmsum_strata")
    if st:
        def seedm(sa: dict, seeds: list[int]) -> np.ndarray:
            v, _ = per_item("qmsum", {**sa, "seeds": seeds}, q["ids"], q["max_new"])
            return v
        a12, b12 = seedm(st["a"], [1, 2]), seedm(st["b"], [1, 2])
        a34, b34 = seedm(st["a"], [3, 4]), seedm(st["b"], [3, 4])
        t, _ = per_item("qmsum", spec["qmsum"]["t"], q["ids"], q["max_new"])
        f, _ = per_item("qmsum", spec["qmsum"]["f"], q["ids"], q["max_new"])
        g = b12 - a12
        cuts = np.quantile(g, [1 / 3, 2 / 3])
        terc = np.digitize(g, cuts)
        bt = RC.ClusterBoot([RC.item_cluster("qmsum", it) for it in q["items"]])
        print("\n| B − A tercile (seeds 1-2) | items | A (s3-4) | B (s3-4) | T | F* | T − F* [95% CI] |\n|---|---|---|---|---|---|---|")
        from report import stratum_stat, stat_str
        for k, nm in enumerate(("low", "mid", "high")):
            m = terc == k
            s = stratum_stat(bt, t - f, m)
            print(f"| {nm} | {int(m.sum())} | {a34[m].mean():.3f} | {b34[m].mean():.3f} | {t[m].mean():.3f} | "
                  f"{f[m].mean():.3f} | {stat_str(s)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
