"""Accuracy-vs-latency frontier, one figure per benchmark.

Each point is an arm: native model M (A->A / B->B share the "native M" point) or a transfer
pair A->B in a given hand-off mode. x = median end-to-end TTFT p50 on that benchmark's real
prompts (from `kvt timing`, transfer INCLUDING A's prefill), y = accuracy under the current
protocol (`kvt.results`). The gray step line is the Pareto frontier (no other arm is both
faster and more accurate). Lettered variants (`<name>_abcd`) reuse their base benchmark's
timings -- the prompt differs only by the short option listing.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from . import results

# Validated categorical slots (light surface): native / transfer-ctx / transfer-full,
# each paired with its own marker so identity never rests on color alone.
STYLE = {
    "native": {"color": "#2a78d6", "marker": "o", "label": "native (A→A / B→B)"},
    "ctx": {"color": "#eb6834", "marker": "^", "label": "A→B ctx: A prefills context, B the question"},
    "full": {"color": "#1baf7a", "marker": "s", "label": "A→B full: A prefills all, B decodes answer"},
}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a63", "#e6e5df"


def frontier_points(benchmark: str, models: Sequence[str]) -> list[dict[str, Any]]:
    suite = benchmark  # timing suites carry the same variant suffix (_abcd / _chat) as the scores
    pts = []
    for m in models:
        acc = results.native_correct(m, benchmark)
        lat = results.native_ttft(m, suite)
        if acc and lat:
            pts.append({"kind": "native", "name": m, "acc": float(np.mean(acc)), "n": len(acc), "ms": lat})
    for a, b in combinations(models, 2):
        for kind, arm in (("full", "A->B"), ("ctx", "A->B(ctx)")):
            acc = results.transfer_correct(a, b, benchmark, arm)
            lat = results.transfer_ttft(a, b, suite, kind)
            if acc and lat:
                pts.append({"kind": kind, "name": f"{a}→{b}", "acc": float(np.mean(acc)),
                            "n": len(acc), "ms": lat})
    return pts


def pareto(pts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best, out = -1.0, []
    for p in sorted(pts, key=lambda p: (p["ms"], -p["acc"])):
        if p["acc"] > best:
            out.append(p)
            best = p["acc"]
    return out


def plot_frontier(benchmark: str, models: Sequence[str], out_path: str | Path, *,
                  chance: float | None = None, subtitle: str = "") -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = frontier_points(benchmark, models)
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(8.4, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    front = pareto(pts)
    xs = [p["ms"] for p in front]
    ys = [p["acc"] for p in front]
    ax.step(xs + [max(p["ms"] for p in pts) * 1.6], ys + [ys[-1]], where="post",
            color=MUTED, lw=1.5, ls="--", zorder=1, label="Pareto frontier")
    if chance is not None:
        ax.axhline(chance, color=MUTED, lw=1, ls=":", zorder=0)
        ax.annotate("chance", (min(p["ms"] for p in pts) * 0.8, chance), color=MUTED, fontsize=8,
                    va="bottom")
    for kind, st in STYLE.items():
        sel = [p for p in pts if p["kind"] == kind]
        if not sel:
            continue
        err = [1.96 * np.sqrt(p["acc"] * (1 - p["acc"]) / p["n"]) for p in sel]
        ax.errorbar([p["ms"] for p in sel], [p["acc"] for p in sel], yerr=err, fmt="none",
                    ecolor=st["color"], elinewidth=1, alpha=0.45, zorder=2)
        ax.scatter([p["ms"] for p in sel], [p["acc"] for p in sel], s=70, marker=st["marker"],
                   color=st["color"], edgecolors=SURFACE, linewidths=2, zorder=3, label=st["label"])
        for p in sel:
            ax.annotate(p["name"], (p["ms"], p["acc"]), xytext=(6, 5), textcoords="offset points",
                        fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("time to first answer, ms (median p50, log scale; transfer includes A prefill)",
                  color=MUTED, fontsize=9)
    ax.set_ylabel("accuracy", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"{benchmark}: accuracy vs latency" + (f"\n{subtitle}" if subtitle else ""),
                 loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out
