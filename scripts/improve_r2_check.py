"""Round-2 checks. ``items IDS_FILE``: the screen-20 gsminf@on items equal the round-1 set. ``keys A.jsonl B.jsonl``:
two result files' headers differ only in the map fields (arm.map / map_run_key / label).

    python scripts/improve_r2_check.py items /root/kvt/improve/screen20_ids.txt
    python scripts/improve_r2_check.py keys NEW.jsonl BASE.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PAIR = "qwen3.5-4b__qwen3.8-27b"


def _flat(o: object, p: str = "") -> dict[str, object]:
    if isinstance(o, dict):
        out: dict[str, object] = {}
        for k, v in o.items():
            out.update(_flat(v, f"{p}{k}."))
        return out
    return {p[:-1]: o}


def main() -> int:
    if sys.argv[1] == "items":
        from kvt.fit import config_context
        from kvt.pipeline.steps import pair_items_of

        ctx = config_context((PAIR,), ("sup1k_s1_tok_attnnu8",))
        s20 = pair_items_of(ctx, ctx.evals.evals["gsminf@on"], PAIR, 20)[0]
        want = Path(sys.argv[2]).read_text().split()
        ok = sorted(s20) == sorted(want) and len(want) == 60
        print(f"screen20 items {len(s20)}; file {len(want)}; equal {ok}")
        return 0 if ok else 1
    a, b = (_flat(json.loads(Path(f).read_text().splitlines()[0])["header"]) for f in sys.argv[2:4])
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    for k in diff:
        print(f"  {k}: {str(a.get(k))[:80]} | {str(b.get(k))[:80]}")
    print("DIFF KEYS", diff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
