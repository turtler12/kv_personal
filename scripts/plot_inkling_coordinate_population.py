"""Plot exact BF16 coordinate histograms and head-wise reconstruction loss."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

FIGURES = Path(__file__).resolve().parents[1] / "docs/inkling/figures"
PAPER, INK, MUTED = "#faf8f3", "#292b29", "#676761"
COLORS = {"cached_v": "#af573a", "cached_k": "#28736d"}
TITLES = {"cached_v": "Values", "cached_k": "Keys"}
SOURCES = ("mini", "small", "mapped")


def coordinate_distributions(layers, frequencies, visits):
    # Each count column corresponds to an unsigned 16-bit BF16 bit pattern.
    bf16 = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    inside = np.isfinite(bf16)
    if frequencies[..., ~inside].any():
        raise ValueError("Nonfinite cache coordinates")
    bin_width = .25
    edges = np.arange(-6, 6 + bin_width, bin_width)
    centers = np.r_[edges[0] - bin_width / 2, (edges[:-1] + edges[1:]) / 2, edges[-1] + bin_width / 2]
    fig, axes = plt.subplots(len(visits), 2, figsize=(10.2, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.975, top=.85, bottom=.12, hspace=.07, wspace=.12)
    fig.text(.105, .96, "What numbers are in the cache?", size=19, weight="bold")
    fig.text(.105, .917, "One line per model output. Each bin counts its share of all 12,582,912 signed coordinates per visit.", size=10)
    fig.legend(handles=[
        Line2D([], [], color=MUTED, ls=(0,(3,2)), label="Native Mini"),
        Line2D([], [], color=INK, label="Native Small"),
        Line2D([], [], color=COLORS["cached_v"], label="Mapped values"),
        Line2D([], [], color=COLORS["cached_k"], label="Mapped keys"),
    ], loc="upper left", bbox_to_anchor=(.1, .906), ncol=4, frameon=False, fontsize=9)
    for col, state in enumerate(TITLES):
        state_index = 0 if state == "cached_k" else 1
        for row, visit in enumerate(visits):
            ax = axes[row, col]
            for i, name in enumerate(SOURCES):
                counts = frequencies[row, state_index, i]
                mask = inside & (counts > 0)
                weighted = np.histogram(bf16[mask], bins=np.r_[-np.inf, edges, np.inf], weights=counts[mask])[0]
                n = layers[visit, state]["distributions"][name]["count"]
                if weighted.sum() != n:
                    raise ValueError("Coordinate count mismatch")
                color = [MUTED, INK, COLORS[state]][i]
                ax.step(centers, 100 * weighted / n, where="mid", color=color, lw=1.5 if i == 2 else 1.03,
                        ls=(0, (3, 2)) if i == 0 else "-", alpha=.84 if i == 0 else 1)
            if row == 0:
                ax.set_title(TITLES[state], loc="left", size=13, pad=6, weight="bold")
            if col == 0:
                ax.text(-.065, .38, str(visit), va="center", ha="right", transform=ax.transAxes,
                        weight="bold" if visit == 30 else "normal", fontsize=10)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#d4cfc4")
            ax.tick_params(axis="both", length=0, labelsize=8)
            ax.axvline(0, lw=.5, color="#bdb8ad", zorder=0)
    for ax in axes.flat:
        ax.set_ylim(bottom=0)
        ax.set_yticks([0, 10])
        ax.set_yticklabels(["", "10%"])
        ax.set_xlim(-6.35, 6.35)
    for ax in axes[-1]:
        ax.set_xticks([-6.125,-4,-2,0,2,4,6.125], ["<−6","−4","−2","0","2","4","≥6"])
        ax.set_xlabel("Signed cache coordinate", fontsize=10)
    fig.text(.012, .855, "Visit", fontsize=9, color=MUTED)
    fig.text(.105, .042, "All panels share a scale. Interior bins are 0.25 units wide. The two end bins include the full tails.", fontsize=10)
    save(fig, "cache-coordinate-shapes.svg")


def head_errors(layers, visits):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.85))
    fig.subplots_adjust(left=.085, right=.865, top=.75, bottom=.2, wspace=.32)
    fig.text(.085, .94, "Which heads accumulate the error?", size=19, weight="bold")
    fig.text(.085, .865, "Squared mapping error divided by native energy, pooled over all 12,288 positions. Darker means larger error.", size=10)
    cmap = LinearSegmentedColormap.from_list("error", ["#faf8f3","#d7bba0","#a45c3e","#723827"])
    for ax, state in zip(axes, TITLES, strict=True):
        values = np.array([layers[v, state]["head_relative_sse"] for v in visits])
        im = ax.imshow(values, cmap=cmap, vmin=0, vmax=max(1, values.max()), aspect="auto")
        for row in range(len(visits)):
            for col in range(8):
                ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center",
                        fontsize=8.2, color="white" if values[row, col] > .6 else "#2d2824")
        ax.set(xticks=range(8), xticklabels=range(1,9), yticks=range(len(visits)), yticklabels=visits,
               xlabel="KV head", ylabel="Global visit")
        ax.set_title(TITLES[state], loc="left", size=13, weight="bold", pad=7)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, cax=fig.add_axes([.90,.22,.014,.50]), ticks=[0,.25,.5,.75,1])
    fig.text(.085, .047, "Head numbers identify receiver heads. A score of 1 means squared error equals native energy.", size=10, color=MUTED)
    save(fig, "cache-transfer-heads.svg")


def save(fig, name):
    fig.savefig(FIGURES / name, metadata={"Date": None})
    plt.close(fig)


def main():
    plt.rcParams.update({"svg.fonttype":"none", "svg.hashsalt":"inkling-signed-cache", "font.size":10,
                         "text.color":INK, "axes.labelcolor":INK, "axes.facecolor":PAPER, "figure.facecolor":PAPER})
    data = json.loads((FIGURES / "cache-coordinate-population.json").read_text())
    layers = {(row["visit"], row["state"]): row for row in data["layers"]}
    visits = sorted({visit for visit, _ in layers})
    with np.load(FIGURES / "cache-coordinate-counts.npz") as counts:
        coordinate_distributions(layers, counts["counts"], visits)
    head_errors(layers, visits)


if __name__ == "__main__":
    main()
