"""Gap analysis of a perf_scout chrome trace (CPU only; tp-perf1 scout): every GPU kernel of device ``pid`` merged into
one timeline; per kernel name the count, mean duration and the idle gap before it (time since the latest end)."""
import json
import sys
from collections import defaultdict

tr = json.load(open(sys.argv[1]))
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 33
ks = [e for e in tr["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
streams = defaultdict(int)
for e in ks:
    streams[(e.get("pid"), e.get("tid"))] += 1
print("streams", dict(streams))
ks.sort(key=lambda e: e["ts"])
busy_end, gap, n, dur, where = None, defaultdict(float), defaultdict(int), defaultdict(float), defaultdict(set)
host_gaps = 0.0
for e in ks:
    name = e["name"][:72]
    if busy_end is not None:
        g = e["ts"] - busy_end
        if g > 300:
            host_gaps += g
        elif g > 0:
            gap[name] += g
    n[name] += 1
    dur[name] += e["dur"]
    where[name].add(e.get("tid"))
    busy_end = max(busy_end or 0, e["ts"] + e["dur"])
span = ks[-1]["ts"] + ks[-1]["dur"] - ks[0]["ts"]
print(f"{len(ks)} kernels ({len(ks)/steps:.0f}/step), span {span/1e3:.1f} ms, busy-sum {sum(dur.values())/1e3:.1f} ms, "
      f"in-step gaps {sum(gap.values())/1e3:.1f} ms, host gaps (>300us) {host_gaps/1e3:.1f} ms; per step: "
      f"kernels {sum(dur.values())/1e3/steps:.2f} ms, gaps {sum(gap.values())/1e3/steps:.2f} ms")
for name in sorted(set(n), key=lambda k: -(gap[k] + dur[k]))[:24]:
    print(f"{n[name]/steps:6.1f}/step dur {dur[name]/n[name]:7.2f} us gap {gap[name]/n[name]:6.2f} us | per step "
          f"{(dur[name])/1e3/steps:6.3f} + {gap[name]/1e3/steps:6.3f} ms  s{sorted(where[name])} {name}")
