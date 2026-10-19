#!/usr/bin/env python3
"""YaRN long-context plot: KL / needle / TTFT-speedup vs context length (16k -> 124k),
base (no YaRN) vs YaRN-4, for both champion maps. Data from raw/long-*.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path("raw")

def load(name):
    out = {}
    for f in RAW.glob(name):
        d = json.loads(f.read_text())
        for L, e in d["lengths"].items():
            out[int(L)] = e
    return dict(sorted(out.items()))

series = {
    # (data, color, linestyle, marker, fill)
    "7B ν4 · base (no YaRN)":   (load("long-7b-nu4-base.json"), "#b45f06", ":", "s", "none"),
    "7B ν4 · YaRN×4":  (load("long-7b-nu4-yarn4*.json"), "#ff7f0e", "-", "o", "full"),
    "14B r64 · base (no YaRN)":  (load("long-14b-r64-base.json"), "#1a6e1a", ":", "s", "none"),
    "14B r64 · YaRN×4": ({**load("long-14b-r64-yarn4.json"), **load("long-14b-r64-yarn4-long.json"),
                          **load("long-14b-r64-yarn4-124k.json")}, "#2ca02c", "-", "o", "full"),
}

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
titles = ["held-out KL (median) — lower is better",
          "needle retrieval through mapped cache (10/50/90% depths)",
          "end-to-end TTFT speedup vs native 72B"]
keys = ["kl_median", "needle_acc", "speedup"]
for ax, title, key in zip(axes, titles, keys):
    for label, (data, color, ls, marker, fill) in series.items():
        xs = [L for L in data if data[L].get(key) is not None]
        ys = [data[L][key] for L in xs]
        if not xs:
            continue
        kw = dict(marker=marker, color=color, ls=ls, label=label, lw=2.2, ms=8)
        if fill == "none":
            kw.update(markerfacecolor="white", markeredgewidth=1.8, lw=1.6, alpha=0.85)
        ax.plot(xs, ys, **kw)
    ax.set_xscale("log")
    ax.set_xticks([16384, 32768, 65536, 98304, 126976])
    ax.minorticks_off()
    ax.set_xticklabels(["16k", "32k", "64k", "96k", "124k"])
    ax.axvline(32768, color="#aaaaaa", lw=1, ls=":")
    ax.set_xlabel("context length (tokens)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
axes[0].annotate("map training limit /\nnative RoPE limit", (34500, axes[0].get_ylim()[0] * 1.02),
                 fontsize=8.5, color="#888888", ha="left", va="bottom")
axes[0].set_ylabel("KL(B native ‖ mapped)")
axes[1].set_ylim(0, 1.05)
axes[2].axhline(1.0, color="k", lw=1, ls=":")
axes[0].legend(fontsize=9, loc="lower right")
fig.suptitle("YaRN-extended KV-cache transfer to Qwen2.5-72B: champion maps beyond their 32k training length "
             "(fitted maps unchanged; rotary tables YaRN-scaled factor 4)", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig("yarn-long-context.png", dpi=180)
print("wrote yarn-long-context.png")
