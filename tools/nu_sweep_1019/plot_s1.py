"""Stage-1 validation loss vs nu (1019 nu sweep): the base's held-out KL (stage-2 step -1 check, 100 held-out rows of
generic-selfstudy v1, 8B's stored 1k turns) per relative-depth band width nu.

    python tools/nu_sweep_1019/plot_s1.py OUT.png 2=0.61 4=0.4376 8=0.3202 12=0.2766 16=0.2630
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def main(argv: list[str]) -> None:
    out, pairs = argv[0], sorted((int(k), float(v)) for k, v in (a.split("=") for a in argv[1:]))
    nus, vals = [p[0] for p in pairs], [p[1] for p in pairs]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(nus, vals, color=SERIES, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    for n, v in pairs:
        ax.annotate(f"{v:.3f}", (n, v), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9,
                    color=INK)
    ax.set_xticks(nus)
    ax.set_xlabel("source layers per target layer (ν)", color=INK2)
    ax.set_ylabel("held-out KL of the stage-1 base (lower is better)", color=INK2)
    ax.set_title("Stage-1 validation loss vs ν  (Qwen3-1.7B → 8B, canonical generic recipe)", color=INK, fontsize=10,
                 loc="left")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    fig.text(0.01, 0.01, "one stage-1 moment pass (200 × 32k pool docs, stride 16); KL on stage 2's 100 held-out rows, "
             "before any stage-2 training", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=SURFACE)


if __name__ == "__main__":
    main(sys.argv[1:])
