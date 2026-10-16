#!/usr/bin/env python3
"""1015 builder 2 pilot table (MATH-500 / BigCodeBench): native arms on the first N eval items at one seed -- pass
rate, B - A (paired, cluster bootstrap), first-pass out-of-budget rate, still-OOB after the retry, and the generated
length distribution (the inputs of the pre-registered go and budget rules).

    python tools/b2_pilot.py math500 --n 50 [--first 1024] [--seed 0]
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reason_ci as RC  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", choices=("math500", "bcb"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pair", default="1.7B-8B")
    a = ap.parse_args()
    b = RC.load_bench(a.bench)
    items = b.load()[:a.n]
    ids = [it.id for it in items]
    first = a.first or b.max_new
    fn = importlib.import_module(f"kvt.gen_{a.bench}").arm_scores
    found = RC.discover(a.bench, a.pair, first_max_new=first, seed=a.seed)
    rows = {}
    for arm in ("A", "B", "Bq"):
        f = found.get(arm)
        if f is None:
            print(f"{arm}: no result file")
            continue
        try:
            rows[arm] = fn(f.first, f.retry, ids=ids)
        except KeyError as e:
            print(f"{arm}: {e}")
    print(f"{a.bench}: first {len(ids)} eval items, seed {a.seed}, first-pass budget {first}")
    for arm, r in rows.items():
        p = np.array([r[i]["pass"] for i in ids], float)
        oob1 = np.mean([r[i]["first_outcome"] == "out_of_budget" for i in ids])
        oob2 = np.mean([r[i]["outcome"] == "out_of_budget" for i in ids])
        looped = np.mean([r[i]["outcome"] == "looped" for i in ids])
        toks = np.array([r[i].get("gen_tokens", 0) for i in ids])
        kinds = {}
        for i in ids:
            kinds[r[i]["kind"]] = kinds.get(r[i]["kind"], 0) + 1
        print(f"  {arm:3s} pass {p.mean():.3f}  first-pass OOB {oob1:.2f}  OOB after retry {oob2:.2f}  looped "
              f"{looped:.2f}  gen tokens p50/p90/p95/max {np.percentile(toks, 50):.0f}/{np.percentile(toks, 90):.0f}/"
              f"{np.percentile(toks, 95):.0f}/{toks.max():.0f}  kinds {kinds}")
    if "A" in rows and "B" in rows:
        cl = [RC.item_cluster(a.bench, it) for it in items]
        arms_in = {k: {"correct": {i: float(rows[k][i]["pass"]) for i in ids}} for k in ("A", "B")}
        st = RC.compare(arms_in, ids, cl, [], n_boot=RC.N_BOOT, boot_seed=RC.BOOT_SEED)
        print(f"  B - A: {st['b_minus_a']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
