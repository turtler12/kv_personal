#!/usr/bin/env python3
"""DevEval scorer plug-in for tools/gen_analyze.py and a CLI alias of ``python -m kvt.gen_deveval score``.

``load_scores(result_path, rows)`` -> {item id: score row} for the kvt.reason rows of ONE result file, read from its
``<result>.scores.jsonl`` (kvt/gen_deveval.py; keyed by item id + sha256 of the generated text + arm key + scorer
version): ``score`` = 1.0 (all of the item's tests pass) / 0.0, ``kind`` (ok / no_block / unparseable / empty_body /
looped / out_of_budget), ``result`` (DevEval Pass / Error / OOM / TimeOut, None when not run), ``unusable`` (no code
block / unparseable / empty body: the 1014 §4 health count). Items without a score row are absent.

    python tools/deveval_score.py <result.jsonl ...> [--workers 16 --retry-workers 8]     (on the pod; harness on /root)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

UNUSABLE = ("no_block", "unparseable", "empty_body")


def load_scores(result_path: Path, rows: dict[str, dict]) -> dict[str, dict]:
    from kvt import gen_deveval as G

    result_path = Path(result_path)
    sc = G.read_scores(result_path)
    if not sc:
        return {}
    akey = G.arm_key(result_path)
    out = {}
    for i, r in rows.items():
        s = sc.get((i, hashlib.sha256(r["text"].encode()).hexdigest(), akey))
        if s is None:
            continue
        out[i] = {"id": i, "score": 1.0 if s["pass"] else 0.0, "kind": s["kind"], "result": s["result"],
                  "unusable": s["kind"] in UNUSABLE, "no_block": s["kind"] == "no_block",
                  "scorer": s["scorer"]}
    return out


if __name__ == "__main__":
    from kvt import gen_deveval as G

    raise SystemExit(G.main(["score", *sys.argv[1:]]))
