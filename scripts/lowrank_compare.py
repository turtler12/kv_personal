"""Paired comparison of proxy_score.py CBR JSONs on identical held-out rows: per map KL / CBR with 95% cluster-bootstrap
CIs, and the paired difference vs a base map (same resamples).

    python scripts/lowrank_compare.py BASE.json OTHER.json [...]
"""

from __future__ import annotations

import json
import sys

import numpy as np

N_BOOT, SEED = 2000, 0


def main(paths: list[str]) -> int:
    runs = [json.load(open(p)) for p in paths]
    rows = [{r["id"]: r for r in run["cbr"]["rows"]} for run in runs]
    ids = sorted(set.intersection(*(set(r) for r in rows)))
    groups = sorted({rows[0][i]["group"] for i in ids})
    by_group = {g: [i for i in ids if rows[0][i]["group"] == g] for g in groups}
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(len(groups), len(groups)) for _ in range(N_BOOT)]

    def arr(run: dict, kind: str, arm: str) -> np.ndarray:
        return np.array([run[i][kind][arm] for i in ids])

    pos = {i: k for k, i in enumerate(ids)}
    gidx = [np.array([pos[i] for i in by_group[g]]) for g in groups]

    def stat(f, *vs: np.ndarray) -> tuple[float, float, float]:
        full = f(*vs)
        bs = []
        for d in draws:
            sel = np.concatenate([gidx[j] for j in d])
            bs.append(f(*(v[sel] for v in vs)))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(full), float(lo), float(hi)

    def cbr(noctx: np.ndarray, m: np.ndarray, nat: np.ndarray) -> float:
        return float((noctx - m).mean() / (noctx - nat).mean())

    nat, noctx = arr(rows[0], "nll", "native"), arr(rows[0], "nll", "noctx")
    base_kl, base_m = arr(rows[0], "kl", "map"), arr(rows[0], "nll", "map")
    print(f"n = {len(ids)} rows in {len(groups)} clusters; base = {runs[0]['map_name']} ({runs[0]['run_key']})")
    print("| map | KL | CBR | dKL vs base | dCBR vs base |")
    print("|---|---|---|---|---|")
    for run, r in zip(runs, rows, strict=True):
        kl, m = arr(r, "kl", "map"), arr(r, "nll", "map")
        k = stat(lambda a: a.mean(), kl)
        c = stat(cbr, noctx, m, nat)
        dk = stat(lambda a, b: (a - b).mean(), kl, base_kl)
        dc = stat(lambda n0, a, b, nt: cbr(n0, a, nt) - cbr(n0, b, nt), noctx, m, base_m, nat)
        f = "{:.4f} [{:.4f}, {:.4f}]".format
        g = "{:+.4f} [{:+.4f}, {:+.4f}]".format
        print(f"| {run['map_name']} | {f(*k)} | {f(*c)} | {g(*dk)} | {g(*dc)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
