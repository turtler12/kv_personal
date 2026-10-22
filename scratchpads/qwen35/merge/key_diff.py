"""Diff two key_snapshot.py outputs (lily, merge): every lily key must be unchanged; keys only the merge has are
listed by section (the Qwen3.5 models / pair / pipeline). Usage: python key_diff.py LILY.json MERGE.json"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
bad = 0
for sec in ("identity", "answers", "results", "dags"):
    la, lb = a[sec], b[sec]
    if sec == "dags":
        for pipe, steps in la.items():
            other = lb.get(pipe)
            if other != steps:
                bad += 1
                print(f"DAG {pipe}: CHANGED ({len(steps)} vs {len(other or {})} steps)")
                for k in sorted(set(steps) | set(other or {})):
                    if steps.get(k) != (other or {}).get(k):
                        print("   ", k, steps.get(k), (other or {}).get(k))
            else:
                print(f"DAG {pipe}: {len(steps)} steps identical")
    else:
        changed = [k for k in la if la[k] != lb.get(k)]
        bad += len(changed)
        print(f"{sec}: lily {len(la)}, unchanged {len(la) - len(changed)}, changed {len(changed)} {changed[:5]}")
    new = sorted(set(lb) - set(la))
    print(f"   only in merge: {len(new)} {sorted({k.split('|')[0] for k in new})}")
print("LILY KEYS UNCHANGED" if bad == 0 else f"{bad} LILY KEYS CHANGED")
