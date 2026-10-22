"""All-reduce kernel durations by message size in a chrome trace (perf scout round 8 helper; CPU only)."""
import collections
import json
import sys

ev = json.load(open(sys.argv[1]))["traceEvents"]
by: dict[tuple[str, int], list[float]] = collections.defaultdict(list)
for e in ev:
    if e.get("cat") == "kernel" and "AllReduce" in e["name"]:
        by[(e["name"][15:45], e["args"].get("In msg nelems", 0))].append(e["dur"])
for (k, n), ds in sorted(by.items(), key=lambda x: -sum(x[1]))[:8]:
    ds.sort()
    mb = n * 2 / 1e6
    print(f"{k} {mb:7.2f} MB x{len(ds):5d} total {sum(ds) / 1e6:.3f} s min {ds[0]:6.0f} p25 {ds[len(ds) // 4]:6.0f} "
          f"med {ds[len(ds) // 2]:6.0f} us; algbw at min {mb / 1e3 / (ds[0] / 1e6):.0f} GB/s")
