"""Kernel busy share inside ``phase::<name>`` spans of a chrome trace and the CPU ops running during the largest GPU
gaps there (perf scout helper)."""
import json
import sys

ev = json.load(open(sys.argv[1]))["traceEvents"]
phase = sys.argv[2] if len(sys.argv) > 2 else "teacher"
k = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "kernel")
spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation"
               and e["name"] == f"phase::{phase}")
cpu = [e for e in ev if e.get("cat") == "cpu_op" and e.get("dur", 0) > 0]
tot = busy = 0.0
gaps = []
for a, b in spans:
    tot += b - a
    end = a
    for s, t in k:
        if t <= a or s >= b:
            continue
        s, t = max(s, a), min(t, b)
        if s > end:
            gaps.append((s - end, end, s))
        if t > end:
            busy += t - max(s, end)
            end = t
    if b > end:
        gaps.append((b - end, end, b))
print(f"{phase}: span {tot / 1e6:.3f} s, kernel busy {busy / 1e6:.3f} s ({busy / max(tot, 1):.1%}); "
      f"gaps>1ms total {sum(g for g, *_ in gaps if g > 1000) / 1e6:.3f} s")
gaps.sort(reverse=True)
for g, a, b in gaps[:6]:
    ops = sorted(((e["dur"], e["name"]) for e in cpu if e["ts"] < b and e["ts"] + e["dur"] > a and e["dur"] > 0.3 * g),
                 reverse=True)[:6]
    print(f"gap {g / 1e3:.1f} ms:", [(round(d / 1e3, 1), n[:60]) for d, n in ops])
