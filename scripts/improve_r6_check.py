"""Round-6 pre-launch check (Gemma E4B -> 31B, docmath@on): the screen-20 items nest in every reference row set,
the ids file, and each reference file's protocol header (thinking, budget_first, retry, items).

    python scripts/improve_r6_check.py REF_DIR OUT_IDS
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kvt.fit import config_context
from kvt.pipeline.steps import pair_items_of

PAIR = "gemma-4-e4b__gemma-4-31b"


def main() -> int:
    ref, out = Path(sys.argv[1]), Path(sys.argv[2])
    ctx = config_context((PAIR,), ("sup1k_tad_nu4_p128_tok",))
    spec = ctx.evals.evals["docmath@on"]
    s20 = pair_items_of(ctx, spec, PAIR, 20)[0]
    s50 = pair_items_of(ctx, spec, PAIR, 50)[0]
    print(f"screen20 items {len(s20)}; screen50 items {len(s50)}; nested {set(s20) <= set(s50)}")
    out.write_text("".join(f"{i}\n" for i in s20))
    ok = len(s20) == 60
    for f in sorted(ref.glob("*.jsonl")):
        lines = f.read_text().splitlines()
        head = json.loads(lines[0]).get("header", {})
        ids = {json.loads(l)["id"] for l in lines[1:]}
        sub = set(s20) <= ids
        print(f"  {f.name}: {len(ids)} ids; screen20 subset {sub}; missing {len(set(s20) - ids)}")
        flat = json.dumps(head, sort_keys=True)
        for k in ("think", "thinking", "budget_first", "retry", "context_cap", "max_new", "label", "model"):
            hits = [seg for seg in flat.split(", ") if f'"{k}' in seg][:3]
            if hits:
                print(f"     {k}: {hits}")
        if f.stem in ("1990f8c611b643f6", "c7982aa23ede1924"):
            ok &= sub
    print("CHECKS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
