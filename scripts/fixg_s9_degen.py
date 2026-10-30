"""Per arm, first passes: rows ending in "l / la / de" token garbage (> 60% of the last 300 characters' words) and the
length-stop share, on all shared items and on the >= 64k-context ones. Args: NAME=ROWS.jsonl ... (one named r6n)."""
import json, sys
def deg(t):
    w = t[-300:].split()
    return len(w) > 20 and sum(x in ("l", "la", "de", "L", "a", "lL", "laL", "deL") for x in w) / len(w) > 0.6
arms = {}
for a in sys.argv[1:]:
    k, p = a.split("=", 1)
    R = [json.loads(l) for l in open(p).read().splitlines()[1:]]
    arms[k] = {r["id"]: r for r in R if r["pass"] == "first"}
ids = sorted(set.intersection(*(set(v) for v in arms.values())))
ref = arms["r6n"] if "r6n" in arms else next(iter(arms.values()))
r6deg = {i for i in ids if deg(ref[i]["text"])}
print(f"{len(ids)} shared items; R6n-garbage items: {len(r6deg)}")
for k, R in arms.items():
    for name, sel in (("all", ids), (">=64k", [i for i in ids if R[i]["context_tokens"] >= 65536])):
        d = [i for i in sel if deg(R[i]["text"])]
        ln = sum(R[i]["finish"] == "length" for i in sel)
        print(f"{k:6s} {name:6s} n={len(sel):3d} garbage {len(d):2d} (on R6n-garbage items: {len(set(d) & r6deg)}/{len(r6deg & set(sel))})"
              f" length-stop {ln}/{len(sel)} = {100 * ln / len(sel):.0f}%  ctx of garbage rows: {sorted(R[i]['context_tokens'] for i in d)}")
