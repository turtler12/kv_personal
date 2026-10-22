"""Busy / idle of the GPU kernels in a chrome trace (perf scout helper): union of kernel intervals per stream, the
gaps, and per-phase (``phase::*`` user annotations on the host) kernel time."""
import json
import sys

ev = json.load(open(sys.argv[1]))["traceEvents"]
k = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("cat") == "kernel")
t0, t1 = k[0][0], max(b for _, b, _ in k)
busy, end = 0.0, t0
for a, b, _ in k:
    if b > end:
        busy += b - max(a, end)
        end = b
print(f"window {(t1 - t0) / 1e6:.3f} s, kernel busy {busy / 1e6:.3f} s ({busy / (t1 - t0):.1%}), kernels {len(k)}")
cats: dict[str, float] = {}
for a, b, n in k:
    low = n.lower()
    c = ("nccl" if "nccl" in low else "flash" if "flash" in low else "gemm" if any(s in low for s in ("nvjet", "gemm", "cutlass", "xmma")) else "triton" if "triton" in low else "other")
    cats[c] = cats.get(c, 0) + (b - a) / 1e6
print({c: round(v, 3) for c, v in sorted(cats.items(), key=lambda x: -x[1])})
ph = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("phase::"))
for name in sorted({n for *_, n in ph}):
    iv = [(a, b) for a, b, n in ph if n == name]
    tot = sum(b - a for a, b in iv) / 1e6
    print(name, len(iv), f"{tot:.3f} s span")
