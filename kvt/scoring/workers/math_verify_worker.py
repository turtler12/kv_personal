#!/usr/bin/env python3
"""math_verify equivalence for kvt.gen_math500, run in its OWN venv (default /root/b2/mvenv, ``math-verify`` pinned in
:data:`PIN`) so the GPU venv is untouched. Input JSONL rows {"i", "gold", "pred"} (both bare LaTeX answers, no
``\\boxed``); output JSONL rows {"i", "ok", "err"}: ok = ``verify(parse("$gold$"), parse("$pred$"))``.

Each pair runs in a pool worker (math_verify's own parse/verify timeouts use SIGALRM in that worker's main thread);
a pair that still takes longer than OUTER_TIMEOUT_S is marked {"ok": false, "err": "timeout"} and the pool is rebuilt.

    /root/b2/mvenv/bin/python -I tools/math_verify_worker.py in.jsonl out.jsonl --workers 48
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys

PIN = "math-verify[antlr4_13_2]==0.8.0"
OUTER_TIMEOUT_S = 60


def one(row: dict) -> dict:
    try:
        from math_verify import parse, verify

        g = parse(f"${row['gold']}$")
        p = parse(f"${row['pred']}$")
        if not g:
            return {"i": row["i"], "ok": False, "err": "gold_unparsed"}
        if not p:
            return {"i": row["i"], "ok": False, "err": "pred_unparsed"}
        return {"i": row["i"], "ok": bool(verify(g, p)), "err": None}
    except Exception as e:  # noqa: BLE001  (a scorer error is a wrong answer, recorded)
        return {"i": row["i"], "ok": False, "err": f"{type(e).__name__}: {e}"[:200]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in open(a.inp) if ln.strip()]
    res: dict[int, dict] = {}
    pending = list(rows)
    while pending:
        with mp.get_context("fork").Pool(min(a.workers, 48), maxtasksperchild=500) as pool:
            futs = [(r, pool.apply_async(one, (r,))) for r in pending]
            pending = []
            broken = False
            for r, f in futs:
                if broken:
                    pending.append(r)
                    continue
                try:
                    res[r["i"]] = f.get(timeout=OUTER_TIMEOUT_S)
                except mp.TimeoutError:
                    res[r["i"]] = {"i": r["i"], "ok": False, "err": "timeout"}
                    broken = True  # a wedged worker: rebuild the pool for the rest
            pool.terminate()
    with open(a.out, "w") as f:
        for i in sorted(res):
            f.write(json.dumps(res[i]) + "\n")
    print(f"[math_verify_worker] {len(res)} pairs, {sum(r['ok'] for r in res.values())} equivalent", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
