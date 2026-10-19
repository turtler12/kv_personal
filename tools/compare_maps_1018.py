#!/usr/bin/env python3
"""1018 Mistral: paired comparison of two generic maps ministral-3B -> mistral-128B (ν 8 rc-f6d4a0544319 vs ν 16 + BOS
rc-fdbb2bdf6ef3) on QuALITY-off (raw letters + <s>, ctx split, quality_d50q10_bos) and DevEval (500), with the natives
where present. Same readers / clusters / bootstrap as tools/receiver_sweep_table.py (arm_items, bench_items,
reason_ci.ClusterBoot: 10,000 resamples, seed 0, documents / repos). Pre-registered winner rule (user, 2026-10-18):
ν 16 + BOS wins iff it beats ν 8 on QuALITY or DevEval with the paired 95% CI excluding 0 and does not lose (CI
excluding 0 the other way) on the other; otherwise ν 8.

    CUDA_VISIBLE_DEVICES= python tools/compare_maps_1018.py [--old rc-f6d4a0544319] [--new rc-fdbb2bdf6ef3] [--json out]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PAIR = "ministral-3B-to-mistral-128B"
BENCHES = (("off", "quality_d50q10_bos", None), ("gen", "deveval", 500))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="rc-f6d4a0544319")
    ap.add_argument("--new", default="rc-fdbb2bdf6ef3")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import reason_ci as RC
    from plot_1013_p1 import arm_items
    from receiver_sweep_table import bench_items

    res, verdict = {}, {}
    for regime, bench, n in BENCHES:
        order, cl = bench_items(regime, bench, n)
        ids = list(order) if regime == "gen" else None
        arms = {}
        for lab, arm, cfg in (("3B", "A", None), ("128B", "B", None), ("map_old", f"A->B@{a.old}", a.old),
                              ("map_new", f"A->B@{a.new}", a.new)):
            r = arm_items(bench, regime, PAIR, arm, cfg=cfg, ids=ids)
            if r.get("vals"):
                arms[lab] = r["vals"]
        if "map_old" not in arms or "map_new" not in arms:
            print(f"[cmp] {bench}: maps missing ({sorted(arms)})")
            continue
        common = [i for i in (order or sorted(arms["map_old"])) if i in arms["map_old"] and i in arms["map_new"]]
        inc = {k: v for k, v in arms.items() if all(i in v for i in common)}
        boot = RC.ClusterBoot([cl.get(i, i) for i in common])
        vec = {k: np.array([float(v[i]) for i in common]) for k, v in inc.items()}
        d = boot.mean(vec["map_new"] - vec["map_old"])
        out = {"n": len(common), "clusters": boot.G, "acc": {k: boot.mean(v).to_dict() for k, v in vec.items()},
               "new_minus_old": d.to_dict()}
        for k in ("3B", "128B"):
            if k in vec:
                out[f"new_minus_{k}"] = boot.mean(vec["map_new"] - vec[k]).to_dict()
                out[f"old_minus_{k}"] = boot.mean(vec["map_old"] - vec[k]).to_dict()
        res[bench] = out
        verdict[bench] = "new" if d.sig and d.est > 0 else ("old" if d.sig and d.est < 0 else "tie")
        print(f"[cmp] {bench}: n {len(common)} ({boot.G} clusters); " +
              "; ".join(f"{k} {boot.mean(v).fmt(signed=False)}" for k, v in vec.items()) + f"; new − old {d.fmt()}")
    if len(verdict) == 2:
        win = "new" if "new" in verdict.values() and "old" not in verdict.values() else "old"
        print(f"[cmp] pre-registered rule: per bench {verdict} -> winner = {win} "
              f"({a.new if win == 'new' else a.old})")
        res["winner"] = {"per_bench": verdict, "winner": a.new if win == "new" else a.old}
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
