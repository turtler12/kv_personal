"""Paired, document-clustered comparison of kvt.reason map arms on one benchmark (first N items of the fixed order; each
arm = first pass merged with its out-of-budget retry, as tools/reason_ci.py; clusters = reason_ci.item_cluster:
patients / papers / articles / puzzles). Used for round-5 arm readouts (report 1015 §10.13), e.g. H2 vs sup1k:

    python tools/pair_reason_arms.py longhealth_test_think 200 G2n8sup1kthink G2n8sup1k G2n8
    (arms = file:<name> map arms under $KVT_REASON_ROOT/<bench>/1.7B-to-8B/; the first arm is compared with each other)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    import reason_ci as RC
    from why_long_output import arm_rows

    bench, n, arms = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    items = RC.load_bench(bench).load()[:n]
    by_id = {it.id: it for it in items}
    root = RC._reason_root() / bench / "1.7B-to-8B"
    rows = {a: arm_rows(bench, f"{root}/A-_B@file_{a}-*.jsonl", by_id) for a in arms}
    ids = [it.id for it in items if all(it.id in rows[a] for a in arms)]
    if len(ids) < n:
        print(f"WARNING: only {len(ids)} of {n} items covered by every arm")
    cl = [RC.item_cluster(bench, by_id[i]) for i in ids]
    keys = sorted(set(cl))
    idx = np.array([keys.index(c) for c in cl])
    rng = np.random.default_rng(0)
    G = len(keys)
    draws = rng.integers(0, G, (10000, G))
    cnt = np.stack([np.bincount(d, minlength=G) for d in draws])[:, idx].astype(float)  # [B, n] item weights
    v = {a: np.array([float(rows[a][i]["correct"]) for i in ids]) for a in arms}
    print(f"{bench}: n {len(ids)} items, {G} clusters")
    for a in arms:
        bs = (cnt * v[a]).sum(1) / cnt.sum(1)
        print(f"  {a}: {v[a].mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
    a0 = arms[0]
    for b in arms[1:]:
        d = v[a0] - v[b]
        bs = (cnt * d).sum(1) / cnt.sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {a0} − {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
