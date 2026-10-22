"""Top kernels inside vs outside the ``phase::losses`` spans (outside ~ backward + optimizer) of a chrome trace window
(perf scout round 8 helper; CPU only)."""
import collections
import json
import sys

ev = json.load(open(sys.argv[1]))["traceEvents"]
ks = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("cat") == "kernel")
spans = {p: sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation"
                   and e["name"] == f"phase::{p}") for p in ("losses", "source", "heldout")}


def where(a: float) -> str:
    for p in ("source", "losses", "heldout"):
        if any(s <= a < t for s, t in spans[p]):
            return p
    return "outside"


agg: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
cnt: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
for a, b, n in ks:
    w = where(a)
    agg[w][n[:80]] += (b - a) / 1e6
    cnt[w][n[:80]] += 1
for w, c in agg.items():
    print(f"== {w}: {sum(c.values()):.3f} s kernel time")
    for n, v in c.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
        print(f"  {v:7.3f} s x{cnt[w][n]:5d} {n}")
