"""Per ``phase::*`` span of a chrome trace: span, kernel busy (union), nccl kernel time, gemm / flash / other time,
the largest idle gaps (perf scout round 8 helper; CPU only)."""
import json
import sys

ev = json.load(open(sys.argv[1]))["traceEvents"]
ks = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("cat") == "kernel")


def cat(n: str) -> str:
    low = n.lower()
    return ("nccl" if "nccl" in low else "flash" if "flash" in low else "gemm" if any(
        s in low for s in ("nvjet", "gemm", "cutlass", "xmma")) else "triton" if "triton" in low else "other")


for phase in ("source", "student", "teacher", "losses", "backward", "heldout", "grad_sync", "grad_clip"):
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation"
                   and e["name"] == f"phase::{phase}")
    if not spans:
        continue
    tot = busy = 0.0
    cats: dict[str, float] = {}
    ncount = 0
    for a, b in spans:
        tot += b - a
        end = a
        for s, t, n in ks:
            if t <= a or s >= b:
                continue
            c = cat(n)
            cats[c] = cats.get(c, 0.0) + (min(t, b) - max(s, a))
            ncount += c == "nccl"
            s, t = max(s, a), min(t, b)
            if t > end:
                busy += t - max(s, end)
                end = t
    print(f"{phase:9s} n={len(spans):3d} span {tot / 1e6:7.3f} s busy {busy / 1e6:7.3f} ({busy / max(tot, 1):5.1%}) "
          + " ".join(f"{c} {v / 1e6:.3f}" for c, v in sorted(cats.items(), key=lambda x: -x[1])) + f" nccl_n {ncount}")
