"""post-fit checks for 1.7B->M (rc-8660e1807241): map shape vs receiver layers, early-stop held-out KL curve."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, "/opt/kv_cache")
M = sys.argv[1]; SRC = sys.argv[2] if len(sys.argv) > 2 else "1.7B"
from kvt import store
from kvt.evaluate_benchmark import _LAMBDA, _STANDARDIZE
from kvt.reason import resolve_cfg
from kvt.mapper import load_mapper_artifact
from kvt.registry import REGISTRY
method, _p, cal = resolve_cfg("rc-8660e1807241")
rec = store.find(SRC, M, lam=_LAMBDA, stride=cal.capture_stride, standardize=_STANDARDIZE, calib_key=cal.key(), method=method, k=None)
print("mapper", rec.path, "digest", rec.digest[:16])
art = load_mapper_artifact(rec.path, device="cpu")
L = REGISTRY[M].expected_layers
lm = art.layer_maps
shapes = {tuple(h.weights.shape) for l in lm for h in (*l.key_maps, *l.value_maps)}
nsrc = {len(l.source_layers) for l in lm}
print(f"layers {len(lm)} (receiver {L}) -> matrices {2*len(lm)} (expect {2*L}); head weight shapes {shapes}; source layers per target {nsrc}")
assert len(lm) == L and all(len(l.key_maps) == 8 and len(l.value_maps) == 8 for l in lm)
print("metadata:", {k: v for k, v in art.metadata.items() if any(s in k for s in ("stop", "best", "step", "heldout", "kl"))})
log = Path(f"/root/rs/logs/fit_{M}.log" if SRC == "1.7B" else f"/root/rs/logs/fit_{SRC}src_{M}.log").read_text(errors="ignore")
base = re.search(r"base \(step -1\) heldout KL=([0-9.]+)", log)
pts = [(int(s), float(k), int(b)) for s, k, b in re.findall(r"step (\d+)/\d+ .*?best heldout KL=([0-9.]+) @ step (\d+)", log)]
print("base KL", base.group(1) if base else None)
for s, k, b in pts[::max(1, len(pts) // 25)] + pts[-1:]:
    print(f"  step {s:4d}  best {k:.4f} @ {b}")
tail = [l for l in log.splitlines() if "early" in l.lower() or "stopp" in l.lower() or "best step" in l.lower()]
print("\n".join(tail[-5:]))
