#!/usr/bin/env python3
"""Re-test DevEval rows whose current-key score came from an OLD pod's pass_k log (2026-10-16 audit).

The harness work dir restored on the new pod (/root/deveval_work/score) held 3,044 pass_k logs of the old, CPU-loaded
pod. ``run_pass_k`` resumes from an existing log of the same tag (tag = file path + repo + completions; the scorer
version is not in it), so 1,792 (file, repo) units that the new pod "re-scored" under deveval-score-v1-pod2 in fact
reused old-pod results. The old logs are archived (/root/deveval_work/score_oldpod_archive); this tool re-runs every
scored row of the given (file, repo) units on this pod (``--affected`` JSON {result file: [repo, ...]}, from the
audit) and APPENDS the new rows with the same key (read_scores keeps the last row per key) and
``resume_rescored: true``. Rows without a test (no block / unparseable / looped / out of budget) are not re-run.

    python tools/ft1015/rescore_resumed.py --affected affected.json [--files <subset> ...] [--workers 16]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    from kvt import gen_deveval as G
    from kvt.reason import final_part

    ap = argparse.ArgumentParser()
    ap.add_argument("--affected", required=True)
    ap.add_argument("--files", nargs="*", default=None, help="restrict to these result files")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    aff = json.loads(Path(a.affected).read_text())
    if a.files:
        aff = {p: v for p, v in aff.items() if p in set(a.files)}
    meta = {r["namespace"]: r for r in G._data_rows()}
    todo: dict[Path, list[dict]] = {}
    for ps, repos in aff.items():
        p, repos = Path(ps), set(repos)
        sc = G.read_scores(p)
        rows = {}
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if "id" in r:
                rows[(r["id"], G._sha(r["text"]))] = r
        for key, s in sc.items():
            if s.get("repo") not in repos or s.get("result") is None or s.get("resume_rescored"):
                continue
            r = rows.get(key[:2])
            if r is None:
                continue
            kind, body = G.extract_body(final_part(r["text"]), meta[r["id"]]["namespace"].split(".")[-1])
            if kind != "ok":
                continue
            todo.setdefault(p, []).append({**s, "completion": body})
    n = sum(map(len, todo.values()))
    print(f"[rescore-resumed] {n} rows in {len(todo)} files", flush=True)
    if not n:
        return 0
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
                tag = G._repo_tag(f"resumed{int(time.time())}", f"{p}|{repo}", comps)
                jobs[repo].append((tag, comps))
                tag_rows[tag] = (p, rs)
        res = G.run_repos(h, venv, work, jobs, a.workers, f"rescore resumed ({n})")
        G.restore_source(h, venv)
    for tag, (p, rs) in tag_rows.items():
        out = []
        for x in rs:
            result = res.get(tag, {}).get(x["id"])
            if result is None:  # harness gave no result: keep the old row (reported)
                print(f"[rescore-resumed] {p.name} {x['id']}: no result, old row kept", flush=True)
                continue
            out.append({**{k: v for k, v in x.items() if k not in ("completion", "timeout_rescored")}, "result": result,
                        "pass": result == "Pass", "resume_rescored": True, "old_result": x.get("result")})
        with open(G.scores_path(p), "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in out)
    flips = defaultdict(int)
    for tag, (p, rs) in tag_rows.items():
        for x in rs:
            r = res.get(tag, {}).get(x["id"])
            if r is not None and r != x.get("result"):
                flips[f"{x.get('result')}->{r}"] += 1
    print(f"[rescore-resumed] done: flips {dict(flips)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
