"""Export the frozen Qwen-to-Phi representation diagnostic; no quality claim."""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kv-layer-audit-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
source = ROOT / "retrieved-v1/gh200/run-v1/result.json"
raw = source.read_bytes()
digest = hashlib.sha256(raw).hexdigest()
if digest != "cde5542838d1c0b7a0482fe459d2519f8830dfabfcc6f1fc4bb4f78ac945e82f":
    raise ValueError("completed result binding changed")
result = json.loads(raw)
if result["edge"] != "qwen3_to_phi3" or result["quality_certified"] is not False:
    raise ValueError("result scope changed")
primary = result["comparisons"]["primary_monotone"]
mapping = primary["mapping"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.12, 1]})
fig.subplots_adjust(top=.81, bottom=.28, left=.065, right=.98, wspace=.25)
fig.suptitle("Qwen3 → Phi3: layer-mapping audit", fontsize=23, fontweight="bold", y=.96)
fig.text(.5, .89, "Maps frozen before the 64-article validation comparison", ha="center", fontsize=13)
blue, gray = "#2563eb", "#64748b"
axis = axes[0]
x = np.arange(mapping["target_layers"])
axis.plot(x, result["baseline"]["source_by_target"], "--", color=gray, lw=2.3, label="Normalized-depth map")
axis.step(x, mapping["source_by_target"], where="mid", color=blue, lw=2.5, label="Selected order-preserving map")
axis.set(xlabel="Phi3 target layer (zero-based index)", ylabel="Qwen3 source layer (zero-based index)",
         xlim=(-.5, len(x)-.5), ylim=(-1, mapping["source_layers"]), title="Which source layer supplies each target layer?")
axis.set_xticks([0, 8, 16, 24, 31])
axis.set_yticks([0, 8, 16, 24, 35])
axis.grid(axis="y", alpha=.18)
axis.legend(fontsize=10, loc="upper left", frameon=False)
axis = axes[1]
xx = np.arange(2)
old = [primary[k]["depth_mean_r2"] for k in ("k", "v")]
new = [primary[k]["mapped_mean_r2"] for k in ("k", "v")]
lo, hi = min(0, *old, *new), max(0, *old, *new)
span = max(hi-lo, .1)
for positions, values, color in ((xx-.16, old, gray), (xx+.16, new, blue)):
    bars = axis.bar(positions, values, .32, color=color)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x()+bar.get_width()/2, value+(.035 if value >= 0 else -.035)*span,
                  f"{value:.3f}", ha="center", va="bottom" if value >= 0 else "top", fontweight="bold")
axis.axhline(0, color=gray, lw=.7)
axis.set_xticks(xx, ["Keys\n32 target layers", "Values\n32 target layers"])
axis.set(ylabel="Mean validation prediction R² (unitless)", ylim=(lo-.18*span, hi+.2*span),
         title="Prediction on reserved validation articles")
axis.grid(axis="y", alpha=.18)
axis.set_axisbelow(True)
intervals = []
for name, key in (("Keys", "k"), ("Values", "v")):
    estimate = primary[key]
    ci = estimate["paired_document_bootstrap"]
    intervals.append(f"{name}: ΔR² {estimate['delta']:+.3f}  (paired 95% CI {ci['lower']:+.3f} to {ci['upper']:+.3f})")
fig.text(.60, .14, "\n".join(intervals), fontsize=10, color="#334155", linespacing=1.6)
fig.text(.065, .085, "GH200 audit · 2 Oct 2026 UTC · 32 fit / 32 selection / 64 validation articles", fontsize=10, color="#475569")
fig.text(.065, .05, "Previously exposed TRAIN articles; held out only from this probe. FP16 checkpoint load → FP32 execution.", fontsize=10, color="#475569")
fig.text(.065, .015, "Representation diagnostic: no answer-quality, globally optimal mapping, or route-qualification claim.", fontsize=10, color="#475569")
for extension in ("png", "svg"):
    fig.savefig(ROOT / f"layer-mapping-result-v1.{extension}", dpi=170, facecolor="white")
summary = {"result_sha256": digest, "primary_mapping": mapping, "baseline": result["baseline"],
           "quality_certified": False, "metrics": {k: {n: primary[k][n] for n in (
               "mapped_mean_r2", "depth_mean_r2", "delta", "paired_document_bootstrap"
           )} for k in ("k", "v")}}
(ROOT / "figure-source-v1.json").write_text(json.dumps(summary, indent=2) + "\n")
print(ROOT / "layer-mapping-result-v1.png")
