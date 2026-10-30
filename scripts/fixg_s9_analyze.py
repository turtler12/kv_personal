"""fixmaps-gemma screen9 analysis: paired cluster-bootstrap 95% CIs (clusters = row ``doc``) of the per-item scorer
``score`` (``--by-item``: items) over the items shared by all arms, won/lost counts, and per-subgroup means from the score
``detail`` or context length. First pass only unless ``--merged`` (retry rows replace out-of-budget first passes).

    python scripts/fixg_s9_analyze.py NAME=ROWS.jsonl ... --bench ruler --group length --pairs a-b,c-d
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path, bench: str, merged: bool = False) -> dict[str, dict]:
    rows, retry = {}, {}
    for line in path.read_text().splitlines()[1:]:
        r = json.loads(line)
        rec = {"doc": r.get("doc") or r["id"], "gen": r.get("gen_tokens"), "finish": r.get("finish"),
               "ctx": r.get("context_tokens"), "oob": not r.get("looped") and r.get("finish") not in ("stop", None)}
        (rows if r.get("pass", "first") == "first" else retry)[r["id"]] = rec
    scores = defaultdict(dict)
    for line in (path.with_suffix(".scores") / f"{bench}@v1.jsonl").read_text().splitlines()[1:]:
        s = json.loads(line)
        scores[s.get("pass", "first")][s["id"]] = dict(score=float(s["score"]), correct=bool(s["correct"]),
                                                       detail=s.get("detail") or {})
    for i, r in rows.items():
        if merged and r["oob"] and i in retry and i in scores["retry"]:   # kvt.analysis.results.merge_retry
            r.update(retry[i], **scores["retry"][i])
        elif i in scores["first"]:
            r.update(scores["first"][i])
    return {k: v for k, v in rows.items() if "score" in v}


def cboot(d: np.ndarray, cl: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    keys, inv = np.unique(cl, return_inverse=True)
    sums, cnts = np.bincount(inv, d), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(keys), (n, len(keys)))
    m = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--group", default="", help="score detail field for the subgroup table")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--by-item", action="store_true", help="resample items, not docs")
    ap.add_argument("--merged", action="store_true", help="out-of-budget first passes scored by their retry row")
    ap.add_argument("--ctx-edges", default="", help="group by context tokens at these edges (e.g. 32768,65536)")
    a = ap.parse_args()
    arms = {k: load(Path(v), a.bench, a.merged) for k, v in (x.split("=", 1) for x in a.arms)}
    ids = sorted(set.intersection(*(set(r) for r in arms.values())))
    print(f"{a.bench}: {len(ids)} shared items; " + ", ".join(f"{k} {len(v)}" for k, v in arms.items()))
    groups = defaultdict(list)
    edges = [int(x) for x in a.ctx_edges.split(",") if x]
    for i in ids:
        r0 = next(iter(arms.values()))[i]
        if edges:
            a.group = "ctx"
            e = next((e for e in edges if r0["ctx"] < e), None)
            groups[f"<{e // 1024}k" if e else f">={edges[-1] // 1024}k"].append(i)
        else:
            groups[str(r0["detail"].get(a.group, "-"))].append(i)
    gk = sorted(groups, key=lambda g: (len(g), g))
    print("| arm | mean score | acc (correct) | " + " | ".join(f"{a.group}={g} (n={len(groups[g])})" for g in gk)
          + " | median gen tok | len-stop % |")
    for k, r in arms.items():
        sc = np.array([r[i]["score"] for i in ids])
        acc = np.mean([r[i]["correct"] for i in ids])
        sub = " | ".join(f"{np.mean([r[i]['score'] for i in groups[g]]):.3f}" for g in gk)
        gen = np.median([r[i]["gen"] or 0 for i in ids])
        ln = 100 * np.mean([r[i]["finish"] == "length" for i in ids])
        print(f"| {k} | {sc.mean():.3f} | {acc:.3f} | {sub} | {gen:.0f} | {ln:.0f} |")
    for p in filter(None, a.pairs.split(",")):
        x, y = p.split("-")
        d = np.array([arms[x][i]["score"] - arms[y][i]["score"] for i in ids])
        cl = np.array([i if a.by_item else arms[x][i]["doc"] for i in ids])
        m, lo, hi = cboot(d, cl)
        star = "*" if lo > 0 or hi < 0 else ""
        print(f"{x} - {y}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star} won/lost {(d > 0).sum()}/{(d < 0).sum()} "
              f"({len(set(cl))} clusters)")
        for g in gk:
            gi = [ids.index(i) for i in groups[g]]
            mg, lg, hg = cboot(d[gi], cl[gi])
            print(f"    {a.group}={g}: {mg:+.3f} [{lg:+.3f}, {hg:+.3f}]{'*' if lg > 0 or hg < 0 else ''} "
                  f"{(d[gi] > 0).sum()}/{(d[gi] < 0).sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
