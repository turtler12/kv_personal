"""Knee plot of the h-feature stage-1 nu sweep: mean held-out boundary NLL (left, with native 4B / 0.8B reference lines)
and pooled held-out NRMSE (right) against nu in blocks. Two panels, one y-scale each.
Usage: python s1fix_knee.py <table.json> <out.png> <native_4b_nll> <native_0.8b_nll>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

t = json.loads(Path(sys.argv[1]).read_text())
out, n4, n08 = Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
rows = sorted(t["rows"], key=lambda r: r["nu"])
INK, MUTED, GRID, SERIES = "#333333", "#6b6b6b", "#e6e6e6", "#2a6fb0"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, key, label in ((axes[0], "heldout_nll", "mean held-out boundary NLL (nats)"),
                       (axes[1], "nrmse", "pooled held-out NRMSE")):
    pts = [(r["nu"], r[key]) for r in rows if r[key] is not None]
    ax.plot(*zip(*pts), color=SERIES, linewidth=2, marker="o", markersize=8, zorder=3)
    nu, v = min(pts, key=lambda p: (p[1], p[0]))
    ax.annotate(f"nu={nu}: {v:.3f}", (nu, v), textcoords="offset points", xytext=(6, 8), color=INK, fontsize=9)
    if key == "heldout_nll":
        for y, name in ((n4, "native 4B"), (n08, "native 0.8B")):
            ax.axhline(y, color=MUTED, linewidth=1.2, linestyle="--" if name == "native 4B" else ":", zorder=2)
            ax.annotate(f"{name} {y:.3f}", (rows[-1]["nu"], y), textcoords="offset points", xytext=(-4, 4),
                        ha="right", color=MUTED, fontsize=8)
    ax.set_xticks([r["nu"] for r in rows])
    ax.set_xlabel("nu (blocks of 3 DeltaNet + 1 attention)", color=INK)
    ax.set_ylabel(label, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(f"{t['pair']}:{t['map']} stage 1, h features (A's normalized DeltaNet input), all of B's prefix mapped",
             fontsize=10.5, color=INK)
fig.text(0.01, 0.01, f"fixed {json.dumps(t['fixed'], sort_keys=True)}; {t['docs']}; {t['selection_docs']} select docs "
         f"x 32768 tokens; stats {t['stats_key']}", fontsize=7, color=MUTED, wrap=True)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
fig.savefig(out, dpi=150)
print(out)
