"""Round-1 pre-launch checks: (1) the screen-20 gsminf@on items nest in the existing 150-item rows; (2) the
canonical arm's result key is unchanged by native_slots (absent = old payload) and the oracle arm's differs.

    python scripts/improve_r1_check.py REF_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kvt.config.keys import arm_fields, result_key
from kvt.evals.base import ArmId
from kvt.config.schema import BackendId
from kvt.fit import config_context
from kvt.pipeline.steps import pair_items_of

PAIR = "qwen3.5-4b__qwen3.8-27b"


def main() -> int:
    ref = Path(sys.argv[1])
    ctx = config_context((PAIR,), ("sup1k_s1_tok",))
    spec = ctx.evals.evals["gsminf@on"]
    pair = ctx.pairs[PAIR]
    s20 = pair_items_of(ctx, spec, PAIR, 20)[0]
    s50 = pair_items_of(ctx, spec, PAIR, 50)[0]
    print(f"screen20 items {len(s20)}; screen50 items {len(s50)}; nested {set(s20) <= set(s50)}")
    ok = True
    for f in sorted(ref.glob("*.jsonl")):
        ids = {json.loads(l)["id"] for l in f.read_text().splitlines()[1:]}
        sub = set(s20) <= ids
        ok &= sub
        print(f"  {f.name}: {len(ids)} ids; screen20 subset {sub}; missing {len(set(s20) - ids)}")
    # key invariance
    rec = json.loads((ref / "cf78246b4417fa90.jsonl").read_text().splitlines()[0])["header"]
    models = ctx.models
    base = ArmId(kind="mapped", label="map:x", model=pair.receiver, backend=BackendId(kind="hf"), source=pair.source,
                 pair=PAIR, map_digest=rec["arm"]["map"], map_dtype=spec.map_dtype, map_run_key="k")
    fields = arm_fields(base, models)
    same = fields == rec["arm"]
    from dataclasses import replace
    from kvt.evals.benches import bench
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=models[pair.receiver].sampling, rules=ctx.rules)
    k0 = result_key(arm=fields, **kw)
    k1 = result_key(arm=arm_fields(replace(base, label="map:x+natkv", native_slots=("k", "v")), models), **kw)
    print(f"canonical s2 arm payload reproduced: {same}; key {k0} (stored cf78246b4417fa90) -> match "
          f"{k0 == 'cf78246b4417fa90'}; oracle key {k1}")
    ok &= same and k0 == "cf78246b4417fa90" and k1 != k0
    print("CHECKS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
