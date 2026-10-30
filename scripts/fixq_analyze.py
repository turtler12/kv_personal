"""Reason-eval (gsminf / docmath / longreason @on) arm comparison on a fixed item list: accuracy, per bucket, rows AT
the 16,384 cap vs loop stops, paired 95% bootstrap CIs (10,000 resamples) over items.

    python scripts/fixq_analyze.py --ids IDS.txt NAME=A.jsonl[,A.shard1.jsonl] ... --pairs new:s2,new:source
        [--scorer letter@v1 --buckets ID_TAB_BUCKET.txt]   (longreason: its scores carry no bucket)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BUCKETS = ("0-16k", "16k-64k", "64k+")
CAP = 16384


def load(paths: list[Path], scorer: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in paths:
        for line in path.read_text().splitlines()[1:]:
            r = json.loads(line)
            if r.get("pass", "first") == "first" or "rid" not in r:
                rows[r["id"]] = r
        sc = path.parent / (re.sub(r"\.shard\d+$", "", path.stem) + ".scores") / f"{scorer}.jsonl"   # shards: base
        if not sc.exists():
            continue
        for line in sc.read_text().splitlines()[1:]:
            s = json.loads(line)
            if s["id"] in rows and s.get("pass", "first") == "first":
                rows[s["id"]]["correct"] = bool(s["correct"])
                rows[s["id"]]["bucket"] = s["detail"].get("bucket")
    return rows


def boot(d: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--scorer", default="gsminf@v1")
    ap.add_argument("--buckets", default="", help="id<TAB>bucket lines, for scores without a bucket")
    a = ap.parse_args()
    arms = {k: load([Path(p) for p in v.split(",")], a.scorer) for k, v in (x.split("=", 1) for x in a.arms)}
    want = [x.strip() for x in Path(a.ids).read_text().split() if x.strip()]
    for k, r in arms.items():
        miss = [i for i in want if i not in r or "correct" not in r[i]]
        if miss:
            raise SystemExit(f"{k}: {len(miss)} of {len(want)} items missing / unscored, e.g. {miss[:3]}")
    ids = sorted(want)
    ref = next(iter(arms.values()))
    given = dict(x.split("\t", 1) for x in Path(a.buckets).read_text().splitlines() if "\t" in x) if a.buckets else {}
    bucket = {i: ref[i].get("bucket") or given[i] for i in ids}
    print(f"items {len(ids)}")
    print("| arm | all | " + " | ".join(BUCKETS) + " | at 16,384 % | loop % | cut % | think closed % | median gen tok"
          " | acc finished | cap % (length, no loop) |")
    print("|---|" + "---|" * (len(BUCKETS) + 8))
    for k, r in arms.items():
        acc = np.array([r[i]["correct"] for i in ids], float)
        per = [np.mean([r[i]["correct"] for i in ids if bucket[i] == b]) for b in BUCKETS]
        at = np.mean([(r[i].get("gen_tokens") or 0) >= CAP for i in ids])
        loop = np.mean([bool(r[i].get("looped")) for i in ids])
        cut = np.mean([r[i].get("finish") == "length" for i in ids])
        closed = np.mean([bool(r[i].get("think_closed")) for i in ids])
        gen = np.median([r[i].get("gen_tokens") or 0 for i in ids])
        fin = [r[i]["correct"] for i in ids if r[i].get("finish") == "stop" and not r[i].get("looped")]
        capn = np.mean([r[i].get("finish") == "length" and not r[i].get("looped") for i in ids])
        print(f"| {k} | {acc.mean():.3f} ({int(acc.sum())}/{len(ids)}) | " + " | ".join(f"{p:.2f}" for p in per)
              + f" | {100 * at:.0f} | {100 * loop:.0f} | {100 * cut:.0f} | {100 * closed:.0f} | {gen:.0f} | "
              + (f"{np.mean(fin):.2f} ({len(fin)})" if fin else "- (0)") + f" | {100 * capn:.0f} |")
    for b in (None, *BUCKETS):
        sel = [i for i in ids if b is None or bucket[i] == b]
        print(f"\npaired diffs, {'all' if b is None else b} (n={len(sel)}), 95% bootstrap CI over items:")
        for pr in [p for p in a.pairs.split(",") if p]:
            x, y = pr.split(":")
            d = np.array([float(arms[x][i]["correct"]) - float(arms[y][i]["correct"]) for i in sel])
            m, lo, hi = boot(d)
            won, lost = int((d > 0).sum()), int((d < 0).sum())
            print(f"  {x} - {y}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''} won {won} / lost {lost}")
    for k, r in arms.items():
        at_by = {b: np.mean([(r[i].get("gen_tokens") or 0) >= CAP for i in ids if bucket[i] == b]) for b in BUCKETS}
        loop_by = {b: np.mean([bool(r[i].get("looped")) for i in ids if bucket[i] == b]) for b in BUCKETS}
        print(f"{k}: at-16,384% by bucket " + " ".join(f"{b}={100 * v:.0f}" for b, v in at_by.items())
              + " | loop% " + " ".join(f"{b}={100 * v:.0f}" for b, v in loop_by.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
