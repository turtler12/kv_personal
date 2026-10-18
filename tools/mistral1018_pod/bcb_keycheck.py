"""BCB / MATH-500 scorer keys on this pod vs KEYS.json; dist-info list diffs vs the frozen lists (local copies)."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/opt/kv_cache")
from kvt import gen_bcb as B, gen_math500 as M
ref = Path("/root/rs/bcb_env")
keys = json.loads((ref / "KEYS.json").read_text())
for name, py, lst, mod, want in [("bcb", B.BCB_PYTHON, "bcb_hash_dist_info_list.txt", B, keys["bcb_key"]),
                                  ("math", M.MV_PYTHON, "math_hash_dist_info_list.txt", M, keys["math500_key"])]:
    venv = Path(py).parent.parent
    have = sorted(p.name for p in venv.glob("lib/python*/site-packages/*.dist-info"))
    exp = [l.strip() for l in (ref / lst).read_text().splitlines() if l.strip()]
    k = mod.scorer_key()
    print(f"{name}: python {py}; {len(have)} dist-infos (frozen list {len(exp)}); key {k} want {want} -> "
          f"{'MATCH' if k == want else 'MISMATCH'}")
    print("  only here:", sorted(set(have) - set(exp)))
    print("  missing  :", sorted(set(exp) - set(have)))
if len(sys.argv) > 1:  # show the BCB tasks whose tests mention a path
    for r in B.rows():
        if sys.argv[1] in r["test"] or sys.argv[1] in r["canonical_solution"]:
            print(r["task_id"], "scorable" if r["task_id"] in B.scorable_ids() else "NOT scorable")
