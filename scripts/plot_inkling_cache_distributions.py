"""Render complete archived token distributions and matched native-query readout.

Run from any directory with:
    python scripts/plot_inkling_cache_distributions.py
"""
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/inkling/figures"
BACKGROUND = "#faf8f3"
INK = "#302f2b"
COLORS = {"cached_v": "#b96349", "cached_k": "#377d78"}
LABELS = {"cached_v": "Values", "cached_k": "Keys"}


def load_data():
    with gzip.open(FIGURES / "token-probe-captures.json.gz", "rt") as stream:
        archive = json.load(stream)
    geometry = json.loads((FIGURES / "mini-small-kv-geometry.json").read_text())
    visits = sorted(map(int, archive["layers"]))
    fields = archive["metric_fields"]
    samples = {
        state: [np.asarray(archive["layers"][str(visit)][state]["rows"]).reshape(-1, len(fields))
                for visit in visits]
        for state in COLORS
    }
    count = sum(len(doc["positions"]) for doc in archive["documents"])
    if count != 12288 or any(len(rows) != count for layers in samples.values() for rows in layers):
        raise ValueError("Unexpected token population")
    if not all(np.isfinite(rows).all() for layers in samples.values() for rows in layers):
        raise ValueError("Non-finite archived metric")
    return visits, fields, samples, geometry, count


def distributions(ax, visits, samples, index, edges, title, xlabel, ticks):
    histograms = {
        state: [np.histogram(rows[:, index], bins=edges)[0] for rows in layers]
        for state, layers in samples.items()
    }
    for state, layers in samples.items():
        for rows, counts in zip(layers, histograms[state], strict=True):
            if counts.sum() != len(rows):
                raise ValueError("Histogram clips observations")
    peak = max(counts.max() / counts.sum() for layers in histograms.values() for counts in layers)
    centers = (edges[1:] + edges[:-1]) / 2
    for row in range(len(visits)):
        ax.axhline(row, color="#ddd8ce", lw=.6, zorder=0)
        for state, direction in [("cached_v", -1), ("cached_k", 1)]:
            counts = histograms[state][row]
            height = counts / counts.sum() / peak * .39
            ax.fill_between(centers, row, row + direction * height,
                            color=COLORS[state], alpha=.4, step="mid", linewidth=0)
            ax.step(centers, row + direction * height, color=COLORS[state],
                    lw=1, where="mid")
            median = np.median(samples[state][row][:, index])
            ax.plot(median, row + direction * .07, "o", color=COLORS[state], ms=3.8)
    ax.set(ylim=(len(visits)-.35, -.6), yticks=range(len(visits)),
           yticklabels=visits, xlim=(edges[0], edges[-1]), xticks=ticks,
           xlabel=xlabel, ylabel="Global visit")
    ax.set_title(title, loc="left", pad=18, fontsize=13, fontweight="bold")
    ax.grid(axis="x", color="#e8e3d9", linewidth=.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbb5aa")
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)


def main():
    visits, fields, samples, geometry, count = load_data()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
        "svg.fonttype": "none", "svg.hashsalt": "inkling-cache-population-v1",
    })
    fig = plt.figure(figsize=(11.5, 11.3))
    grid = fig.add_gridspec(2, 2, left=.085, right=.97, top=.825, bottom=.21,
                           height_ratios=[1.6, 1], hspace=.56, wspace=.27)
    fig.text(.085, .965, "How the mapped cache changes across depth",
             fontsize=19, weight="bold")
    fig.text(.085, .932, f"{count:,} captured positions per visit · six documents · eight global visits",
             fontsize=11, color="#656158")
    fig.legend([Line2D([0], [0], color=COLORS[s], lw=4) for s in COLORS],
               list(LABELS.values()), loc="upper left", bbox_to_anchor=(.079, .915),
               frameon=False, ncol=2, columnspacing=2)
    fig.text(.45, .89, "Dots mark medians. Each silhouette includes every token.",
             fontsize=10, color="#656158")
    angle = fig.add_subplot(grid[0, 0])
    length = fig.add_subplot(grid[0, 1])
    distributions(angle, visits, samples, fields.index("angle_degrees"),
                  np.arange(0, 112, 2), "Direction misses grow toward the middle",
                  "Angle to native Small (degrees)", np.arange(0, 111, 20))
    distributions(length, visits, samples, fields.index("norm_ratio"),
                  np.arange(.50, 1.201, .01), "Mapped values contract more",
                  "Mapped length / native length", [.5, .7, .9, 1.1])
    length.axvline(1, color="#79756e", lw=1, ls=(0, (3, 3)), zorder=1)
    length.text(1.005, -.45, "equal length", fontsize=9, color="#656158")

    readout = fig.add_subplot(grid[1, :])
    all_visits = sorted(map(int, geometry["readout_mean_by_visit"]))
    if all_visits != list(range(1, 49)):
        raise ValueError("Expected readout measurements at all 48 visits")
    for state, field in [("cached_v", "values"), ("cached_k", "keys")]:
        values = np.array([geometry["readout_mean_by_visit"][str(visit)][field]
                           for visit in all_visits])
        if not np.isfinite(values).all() or values.min() < 0 or values.max() >= .5:
            raise ValueError("Readout measurements exceed the plot range")
        readout.plot(all_visits, values, marker=".", markersize=3, linewidth=.9,
                     color=COLORS[state], label=LABELS[state] + " replaced")
        readout.scatter(visits, values[np.array(visits) - 1], s=25,
                        color=COLORS[state], zorder=3)
    readout.set_title("Value errors also reach the attention output", loc="left",
                      fontsize=13, fontweight="bold", pad=20)
    readout.set(xlabel="Visit · large circles mark global attention, small dots mark local attention",
                ylabel="Relative readout MSE", xticks=[1, *visits],
                ylim=(0, .5), yticks=[0, .1, .2, .3, .4, .5], xlim=(0, 49))
    readout.legend(frameon=False, ncol=2, loc="upper left", fontsize=10)
    readout.grid(axis="y", color="#e0dbd1", linewidth=.6)
    readout.spines[["top", "right", "left"]].set_visible(False)
    readout.spines["bottom"].set_color("#bbb5aa")
    readout.tick_params(axis="y", length=0)
    fig.text(.085, .115,
             "Top panels use 2° angle bins and 0.01 length-ratio bins. Heights show token fractions,\n"
             "with one common height scale per panel. Values sit above each visit line and keys below.",
             fontsize=10, color="#656158", linespacing=1.5)
    fig.text(.085, .057,
             "Readout uses the same six documents and native Small queries, changing one cache state at a time.\n"
             "128 queries × 512 sampled causal keys per document/visit · equal-document means · BF16 mapped cache.\n"
             "Source — archived day-one ridge on day-two selection captures. These are previously examined documents.",
             fontsize=9, color="#656158", linespacing=1.5)
    path = FIGURES / "cache-population.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {path}; verified {count * len(visits) * len(samples):,} token/state/visit rows")


if __name__ == "__main__":
    main()
