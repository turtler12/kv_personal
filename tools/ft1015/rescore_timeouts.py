#!/usr/bin/env python3
"""Re-test DevEval completions whose score is TimeOut, at low concurrency, once the pod is quiet.

Under heavy CPU load (many concurrent harness jobs + GPU jobs) a passing completion can exceed DevEval's 60 s budget:
validation of harness copies at load ~45 showed 2 of 112 passes turning into TimeOut (0 at low load). The 1015 scoring
runs at high load, so every TimeOut row is re-tested here (kvt.gen_deveval's own harness path, ``--workers`` repos at a
time, after ``--max-load``) and the new row is APPENDED to the same .scores.jsonl with the same key (read_scores keeps
the last row per key) and ``timeout_rescored: true``. Rows that are TimeOut again stay TimeOut.

    python tools/ft1015/rescore_timeouts.py <result.jsonl ...> [--workers 4] [--max-load 20]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    from kvt import gen_deveval as G
    from kvt.reason import final_part

    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-load", type=float, default=20.0)
    a = ap.parse_args()
    meta = {r["namespace"]: r for r in G._data_rows()}
    todo: dict[Path, list[dict]] = {}
    for p in map(Path, a.paths):
        sc = G.read_scores(p)
        rows = {}
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if "id" in r:
                rows[(r["id"], G._sha(r["text"]))] = r
        for key, s in sc.items():
            if s.get("result") != "TimeOut":
                continue
            r = rows.get(key[:2])
            if r is None:
                continue
            kind, body = G.extract_body(final_part(r["text"]), meta[r["id"]]["namespace"].split(".")[-1])
            todo.setdefault(p, []).append({**{k: v for k, v in s.items()}, "completion": body})
    n = sum(map(len, todo.values()))
    print(f"[rescore] {n} TimeOut rows in {len(todo)} files", flush=True)
    if not n:
        return 0
    while os.getloadavg()[0] > a.max_load:
        print(f"[rescore] load {os.getloadavg()[0]:.1f} > {a.max_load}: waiting", flush=True)
        time.sleep(120)
    h, venv = G.harness_dir(), G.harness_venv()
    work = h.parent / "deveval_work" / "rescore"
    jobs: dict[str, list] = defaultdict(list)
    tag_rows = {}
    with G.HarnessLock(h):
        G.restore_source(h, venv)
        for p, xs in todo.items():
            by_repo = defaultdict(list)
            for x in xs:
                by_repo[x["repo"]].append(x)
            for repo, rs in by_repo.items():
                comps = [{"namespace": x["id"], "completion": x["completion"]} for x in rs]
                tag = G._repo_tag(f"rescore{int(time.time())}", f"{p}|{repo}", comps)
                jobs[repo].append((tag, comps))
                tag_rows[tag] = (p, rs)
        res = G.run_repos(h, venv, work, jobs, a.workers, f"rescore TimeOut ({n})")
        G.restore_source(h, venv)
    new = defaultdict(list)
    for tag, (p, rs) in tag_rows.items():
        for x in rs:
            result = res.get(tag, {}).get(x["id"], "TimeOut")
            new[p].append({**{k: v for k, v in x.items() if k != "completion"}, "result": result,
                           "pass": result == "Pass", "timeout_rescored": True})
    for p, rows in new.items():
        with open(G.scores_path(p), "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"[rescore] {p}: {sum(r['pass'] for r in rows)}/{len(rows)} TimeOut rows now pass", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
