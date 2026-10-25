"""PAIRS: compare two keydump.py outputs (step ids + digests, recipe digests, args, issues)."""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in sorted(set(a) | set(b)):
    x, y = a.get(k), b.get(k)
    if k.endswith(":recipes") or k.endswith(":plan_errors"):
        print(f"{k}: {'IDENTICAL' if x == y else 'DIFF'}")
        if x != y:
            if isinstance(x, dict):
                for r in sorted(set(x) | set(y)):
                    if x.get(r) != y.get(r):
                        print("   ", r, x.get(r), "->", y.get(r))
            else:
                print("    before:", x, "\n    after:", y)
        continue
    sx, sy = x["steps"], y["steps"]
    gone, new = sorted(set(sx) - set(sy)), sorted(set(sy) - set(sx))
    changed = sorted(s for s in set(sx) & set(sy) if sx[s] != sy[s])
    args = sorted(s for s in set(sx) & set(sy) if x["args"][s] != y["args"][s])
    print(f"{k}: {len(sx)} -> {len(sy)} steps; gone {len(gone)}, new {len(new)}, digest changed {len(changed)}, "
          f"args changed {len(args)}; issues {'same' if x['issues'] == y['issues'] else 'DIFF'}")
    for tag, lst in (("-", gone), ("+", new), ("~", changed)):
        for s in lst[: int(sys.argv[3]) if len(sys.argv) > 3 else 12]:
            print(f"   {tag} {s}")
        if len(lst) > 12:
            print(f"   {tag} ... {len(lst) - 12} more")
    for s in args[:5]:
        print("   args", s, x["args"][s], "->", y["args"][s])
    if x["issues"] != y["issues"]:
        for i in sorted(set(x["issues"]) - set(y["issues"])):
            print("   issue- ", i[:200])
        for i in sorted(set(y["issues"]) - set(x["issues"])):
            print("   issue+ ", i[:200])
