"""fixmaps-gemma analysis (improve_r6_analyze.py + cap at max_new vs loop stops, flips; any reason4 bench): paired bootstrap 95% CIs over the
shared items of result RowLogs (+ their <bench>@v1 scores), restricted to an ids file, per-bucket accuracy and
generation diagnostics.

    python scripts/fixg_analyze.py NAME=PATH.jsonl ... --bench docmath --ids FILE [--exclude FILE] [--pairs A-B,C-D]
        [--pipeline P.toml --eval E]   # buckets from the items' meta (scores without a bucket, e.g. longreason)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BUCKETS = ("0-16k", "16k-64k", "64k+")


def load(path: Path, bench: str) -> dict[str, dict]:
    rows = {}
    for line in path.read_text().splitlines()[1:]:
        r = json.loads(line)
        if r.get("pass", "first") == "first" or "rid" not in r:
            rows[r["id"]] = r
    sc = path.with_suffix(".scores") / f"{bench}@v1.jsonl"
    for line in sc.read_text().splitlines()[1:]:
        s = json.loads(line)
        if s["id"] in rows and s.get("pass", "first") == "first":
            rows[s["id"]]["correct"] = bool(s["correct"])
            rows[s["id"]]["bucket"] = s["detail"].get("bucket")
    return rows


def boot(d: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--ids-from", default=None)
    ap.add_argument("--bench", default="docmath")
    ap.add_argument("--ids", default=None, help="file of item ids to restrict to (one per line)")
    ap.add_argument("--exclude", default=None, help="file of item ids to leave out (one per line)")
    ap.add_argument("--pipeline", default=None, help="pipeline TOML: buckets from the eval items' meta")
    ap.add_argument("--eval", default=None, help="eval id for --pipeline (default: --bench)")
    ap.add_argument("--max-new", type=int, default=16384)
    ap.add_argument("--buckets", default="0-16k,16k-64k,64k+", help="comma-separated bucket names (zebralogic_r: small,medium,large,xlarge)")
    a = ap.parse_args()
    global BUCKETS
    BUCKETS = tuple(a.buckets.split(","))
    arms = {k: load(Path(v), a.bench) for k, v in (x.split("=", 1) for x in a.arms)}
    if a.pipeline:
        from kvt.pipeline.dag import load_context
        from kvt.pipeline.steps import eval_items_of

        ctx = load_context(Path(a.pipeline))
        meta = {it.id: it.meta.get("bucket") for it in eval_items_of(ctx, ctx.evals.evals[a.eval or a.bench], "eval")}
        for r in arms.values():
            for i, row in r.items():
                if row.get("bucket") is None:
                    row["bucket"] = meta.get(i)
    base = a.ids_from or next(iter(arms))
    ids = sorted(i for i in arms[base] if all(i in r and "correct" in r[i] for r in arms.values()))
    if a.ids:
        want = set(Path(a.ids).read_text().split())
        missing = want - set(ids)
        print(f"ids file {len(want)}; missing from some arm: {len(missing)}")
        ids = [i for i in ids if i in want]
    if a.exclude:
        drop = set(Path(a.exclude).read_text().split())
        print(f"excluding {len(drop & set(ids))} of {len(drop)} ids in {a.exclude}")
        ids = [i for i in ids if i not in drop]
    bucket = {i: arms[base][i].get("bucket") for i in ids}
    print(f"items {len(ids)} (shared by every arm; ids from {base})")
    print("| arm | all | " + " | ".join(BUCKETS) + " | cap % (at max_new) | loop % | length % | think closed % | median gen tok | acc finished |")
    print("|---|" + "---|" * (len(BUCKETS) + 7))
    for k, r in arms.items():
        acc = np.array([r[i]["correct"] for i in ids], float)
        per = [np.mean([r[i]["correct"] for i in ids if bucket[i] == b]) for b in BUCKETS]
        length = np.mean([r[i].get("finish") == "length" for i in ids])
        cap = np.mean([(r[i].get("gen_tokens") or 0) >= a.max_new and not r[i].get("looped") for i in ids])
        loop = np.mean([bool(r[i].get("looped")) for i in ids])
        closed = np.mean([bool(r[i].get("think_closed")) for i in ids])
        gen = np.median([r[i].get("gen_tokens") or 0 for i in ids])
        fin = [r[i]["correct"] for i in ids if r[i].get("finish") == "stop" and not r[i].get("looped")]
        print(f"| {k} | {acc.mean():.3f} | " + " | ".join(f"{p:.2f}" for p in per)
              + f" | {100 * cap:.0f} | {100 * loop:.0f} | {100 * length:.0f} | {100 * closed:.0f} | {gen:.0f} | "
              + (f"{np.mean(fin):.2f} ({len(fin)})" if fin else "- (0)") + " |")
    for b in (None, *BUCKETS):
        sel = [i for i in ids if b is None or bucket[i] == b]
        print(f"\npaired diffs, {'all' if b is None else b} (n={len(sel)}), 95% bootstrap CI over items:")
        for pr in [p for p in a.pairs.split(",") if p]:
            x, y = pr.split("-", 1) if "-" in pr and pr.count("-") == 1 else pr.split(":")
            d = np.array([float(arms[x][i]["correct"]) - float(arms[y][i]["correct"]) for i in sel])
            m, lo, hi = boot(d)
            w, l = int((d > 0).sum()), int((d < 0).sum())
            print(f"  {x} - {y}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}  (flips +{w} / -{l})")
    for k, r in arms.items():
        cap_by = {b: np.mean([(r[i].get("gen_tokens") or 0) >= a.max_new and not r[i].get("looped")
                              for i in ids if bucket[i] == b]) for b in BUCKETS}
        loop_by = {b: np.mean([bool(r[i].get("looped")) for i in ids if bucket[i] == b]) for b in BUCKETS}
        print(f"{k}: cap% by bucket " + " ".join(f"{b}={100 * v:.0f}" for b, v in cap_by.items())
              + " | loop% " + " ".join(f"{b}={100 * v:.0f}" for b, v in loop_by.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
