"""Golden ClusterBoot numbers from the OLD tools/reason_ci.py (run in a SEPARATE process, never next to the new kvt):

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/I-score/make_clusterboot_golden.py

Writes clusterboot.json next to this file: the fixture inputs (item ids, cluster labels, per-arm values, gold labels)
and the old statistics as float.hex strings (bitwise comparison in tests/analysis/test_stats.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/xiaoqingsun004/kvt_ref/tools")
import reason_ci as RC  # noqa: E402

OUT = Path(__file__).resolve().parent / "clusterboot.json"


def case(name: str, n: int, n_clusters: int, *, kind: str, rng_seed: int, n_boot: int = 10_000, seed: int = 0,
         own_clusters: bool = False) -> dict:
    rng = np.random.default_rng(rng_seed)
    ids = [f"{name}-q{i}" for i in range(n)]
    if own_clusters:
        clusters = list(ids)
    else:
        # uneven cluster sizes, interleaved (round-robin-like order exercises first-appearance indexing)
        sizes = rng.integers(1, 9, n_clusters)
        lab = np.repeat(np.arange(n_clusters), sizes)[:n]
        lab = np.concatenate([lab, rng.integers(0, n_clusters, max(0, n - len(lab)))])
        rng.shuffle(lab)
        clusters = [f"doc:{int(c):03d}" for c in lab]
    arms = {}
    for arm, p in (("A", 0.35), ("B", 0.7), ("M", 0.55)):
        if kind == "binary":
            arms[arm] = [float(x) for x in (rng.random(n) < p)]
        else:
            arms[arm] = [float(round(x, 4)) for x in np.clip(rng.normal(p, 0.25, n), 0, 1)]
    gold = [str(g) for g in rng.choice(["A", "B", "C"], n)]
    boot = RC.ClusterBoot(clusters, n_boot=n_boot, seed=seed)
    vec = {k: np.array(v) for k, v in arms.items()}

    def st(s: RC.Stat) -> dict:
        return {"est": float(s.est).hex(), "lo": float(s.lo).hex(), "hi": float(s.hi).hex(), "n": s.n,
                "clusters": s.clusters}

    stats = {f"mean_{k}": st(boot.mean(v)) for k, v in vec.items()}
    stats["diff_M_A"] = st(boot.mean(vec["M"] - vec["A"]))
    stats["diff_M_B"] = st(boot.mean(vec["M"] - vec["B"]))
    stats["diff_B_A"] = st(boot.mean(vec["B"] - vec["A"]))
    stats["ratio_gap"] = st(boot.ratio(vec["M"] - vec["A"], vec["B"] - vec["A"]))
    stats["bal_M"] = st(boot.balanced_accuracy(vec["M"] if kind == "binary" else (vec["M"] > 0.5).astype(float),
                                               gold))
    return {"name": name, "ids": ids, "clusters": clusters, "arms": arms, "gold": gold, "n_boot": n_boot,
            "seed": seed, "kind": kind, "stats": stats}


def main() -> int:
    cases = [
        case("long", 120, 23, kind="binary", rng_seed=1),
        case("gen", 90, 31, kind="score", rng_seed=2),
        case("short", 60, 0, kind="binary", rng_seed=3, own_clusters=True),
        case("tiny", 7, 2, kind="binary", rng_seed=4, n_boot=1000, seed=3),
    ]
    OUT.write_text(json.dumps({"source": "~/kvt_ref/tools/reason_ci.py ClusterBoot", "numpy": np.__version__,
                               "cases": cases}, indent=0) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
