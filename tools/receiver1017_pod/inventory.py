"""Pod-side, read-only: headers + row counts of existing native result sets (serial, small reads)."""
import json, os, sys
from pathlib import Path
LOT = Path("/workspace/lambda_OT/kvt")
roots = {"main": LOT / "reason"}
models = ["1.7B", "4B", "8B", "14B", "32B"]
benches = sys.argv[1:] or ["zebralogic", "deveval", "qmsum"]
for b in benches:
    for m in models:
        d = roots["main"] / b / "native" / m
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jsonl")):
            with open(p) as f:
                head = json.loads(f.readline())
                n = sum(1 for ln in f if ln.strip())
            st = head.get("settings", head)
            print(f"{b:12s} {m:5s} {p.name:32s} rows={n:4d} {json.dumps(st, sort_keys=True)}")
for m in models:
    d = LOT / "cache" / "native" / m
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            if any(k in p.name for k in ("quality_d50q10", "longbench2_28k")):
                print("QA", m, p.name, p.stat().st_size)
