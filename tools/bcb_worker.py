#!/usr/bin/env python3
"""BigCodeBench test runner for kvt.gen_bcb, run in the harness venv (Python 3.10, the benchmark's pinned
requirements-eval.txt + the ``bigcodebench`` package; ``tools/bcb_harness.sh``). Never imports kvt.

Input JSONL rows {"i", "mode", "task_id", "program" | "text", "code_prompt", "test", "entry_point"}:
  mode "gold": ``program`` is run as is (the reference program);
  mode "gen":  ``text`` = a model reply -> ``bigcodebench.sanitize.sanitize(text, entry_point)``; empty -> status
               "no_code"; else the calibrated program ``code_prompt + "\\n    pass\\n" + solution`` (bigcodebench.evaluate
               with calibrated=True, its default).
Each program runs through ``bigcodebench.eval.untrusted_check`` with the benchmark's defaults (max_as_limit = max_data_limit
= 30*1024 MB, max_stack_limit = 10 MB, min_time_limit = 1, gt_time_limit = 1 -> 240 s per task), in a
ProcessPoolExecutor of ``--workers`` (<= 48), as bigcodebench.evaluate does. Output JSONL rows {"i", "status"
(pass / fail / timeout / no_code), "details" (first failing test trace, truncated)}.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME, GT_TIME = 30 * 1024, 30 * 1024, 10, 1.0, 1.0


def one(row: dict) -> dict:
    from bigcodebench.eval import untrusted_check
    from bigcodebench.sanitize import sanitize

    if row["mode"] == "gold":
        program = row["program"]
    else:
        try:
            sol = sanitize(row["text"] or "", row["entry_point"])
        except Exception as e:  # noqa: BLE001
            return {"i": row["i"], "status": "no_code", "details": f"sanitize: {type(e).__name__}: {e}"[:400]}
        if not sol.strip():
            return {"i": row["i"], "status": "no_code", "details": ""}
        program = row["code_prompt"] + "\n    pass\n" + sol
    try:
        stat, det = untrusted_check(program, row["test"], row["entry_point"], MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME,
                                    GT_TIME)
    except Exception as e:  # noqa: BLE001  (a harness error is recorded, never silently a pass)
        return {"i": row["i"], "status": "fail", "details": f"harness: {type(e).__name__}: {e}"[:400]}
    d = "" if not det else "; ".join(f"{k}: {str(v)[-300:]}" for k, v in list(det.items())[:2])
    return {"i": row["i"], "status": stat, "details": d[:800]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in open(a.inp) if ln.strip()]
    res = []
    with ProcessPoolExecutor(max_workers=min(a.workers, 48)) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for k, f in enumerate(as_completed(futs)):
            res.append(f.result())
            if (k + 1) % 200 == 0:
                print(f"[bcb_worker] {k + 1}/{len(rows)}", file=sys.stderr, flush=True)
    with open(a.out, "w") as f:
        for r in sorted(res, key=lambda r: r["i"]):
            f.write(json.dumps(r) + "\n")
    print(f"[bcb_worker] {len(res)} done", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
