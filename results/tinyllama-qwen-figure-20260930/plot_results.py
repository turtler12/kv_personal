"""Reproduce the TinyLlama-to-Qwen figure from saved aggregate measurements."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUNS = ROOT / "results/cross-family-20260925"
SOURCES = []


def read(relative):
    path = RUNS / relative
    raw = path.read_bytes()
    SOURCES.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()})
    return json.loads(raw)


def arm(data, name="mapped"):
    return {"correct": data[name]["correct"], "n": data[name]["count"]}


def accuracy(row):
    return 100 * row["correct"] / row["n"]


def wilson(row):
    k, n = row["correct"], row["n"]
    assert 0 <= k <= n and n > 0
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [100 * max(0, center - half), 100 * min(1, center + half)]


dev = [
    arm(read("mps-train-v4-fp32/dev-ridge-summary.json")),
    arm(read("mps-train-v4-fp32/dev-step-00050-summary.json")),
    arm(read("mps-train-v5-query-augmentation/dev-step-00200-summary.json")),
]
heldout = [read(f"mps-heldout-v{i}/heldout-summary.json") for i in (1, 2, 3)]
short = [arm(d) for d in heldout]
short_native = [arm(d, "native") for d in heldout]
lengths = [90, 256, 512, 1024]
sweep = read("mps-length-sweep-v1/summary.json")
frozen = [arm(sweep["buckets"][str(n)]) for n in lengths]
frozen_native = [arm(sweep["buckets"][str(n)], "native") for n in lengths]
diversity = read("long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/mps-v2/evaluation/heldout-score.json")


def long_arm(name):
    return [{"correct": diversity["metrics"][str(n)]["arms"][name]["exact_eos"],
             "n": diversity["metrics"][str(n)]["arms"][name]["count"]} for n in lengths]


long = long_arm("mapped")
long_native = long_arm("native")
assert [(r["correct"], r["n"]) for r in dev] == [(6, 12), (9, 12), (11, 12)]
assert [(r["correct"], r["n"]) for r in short] == [(36, 48), (91, 96), (187, 192)]
assert [r["correct"] for r in frozen] == [16, 11, 11, 11]
assert [r["correct"] for r in long] == [192, 184, 173, 178]
assert [r["correct"] for r in long_native] == [191, 192, 190, 191]

data = {
    "models": {"source": "TinyLlama-1.1B-Chat-v1.0", "target": "Qwen3-4B-Instruct-2507"},
    "task": "Eight-record synthetic color recall; exact answer with EOS termination",
    "recorded_period": "2026-09-25 through 2026-09-29",
    "panels": {
        "A": {"kind": "development-selected checkpoints; same 12 cases", "mapped": dev},
        "B": {"kind": "successive fresh short-context held-out sets", "mapped": short, "native": short_native},
        "C": {"kind": "frozen short-context v8 checkpoint; 16 documents repeated across lengths", "tokens": lengths, "mapped": frozen, "native": frozen_native},
        "D": {"kind": "diversity-trained step-256 checkpoint; 192 fresh documents repeated across lengths", "tokens": lengths, "mapped": long, "native": long_native},
    },
    "uncertainty": "Pointwise 95% Wilson binomial intervals for transferred accuracy in B-D only. Not selection-adjusted, simultaneous, or confidence intervals for native-minus-mapped differences.",
    "limits": [
        "No general-language quality claim.",
        "A contains selected development results, not independent test estimates.",
        "B uses a different fresh held-out set per attempt; C and D also use different documents and sample sizes.",
        "Length variants of one document are correlated; do not pool them as independent documents.",
        "D measurements were independently validated despite a final resource-guard runtime failure; long-context quality gates failed at 512 and 1024 tokens.",
        "Potential error sources (layer matching, bottleneck rank, alignment, loss) have not been individually quantified by these plots.",
    ],
    "sources": SOURCES,
}
for panel in ("B", "C", "D"):
    for row in data["panels"][panel]["mapped"]:
        row["wilson95_pct"] = wilson(row)
(OUT / "figure-data.json").write_text(json.dumps(data, indent=2) + "\n")

BLUE = "#2368A0"
INK = "#202020"
GRAY = "#646464"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.labelsize": 11, "axes.titlesize": 13, "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})
fig, axes = plt.subplots(2, 2, figsize=(14, 10.2))
fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.81, hspace=0.64, wspace=0.22)
fig.suptitle("Cross-family KV-cache transfer: TinyLlama → Qwen", x=0.075, y=0.974,
             ha="left", fontsize=19, fontweight="semibold")
fig.text(0.075, 0.936, "TinyLlama-1.1B → Qwen3-4B  |  Eight-record synthetic recall  |  Recorded September 25–29, 2026", fontsize=11, color=GRAY)
legend = [Line2D([0], [0], color=BLUE, marker="o", lw=1.8, label="Transferred source cache"),
          Line2D([0], [0], color=INK, marker="s", mfc="white", lw=1.3, ls="--", label="Native Qwen (reads the full prefix)")]
fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.069, 0.918), ncol=2, frameon=False,
           fontsize=11, handlelength=2.7, columnspacing=2.8)


def setup(ax, title, subtitle):
    ax.set_title(title, loc="left", fontweight="semibold", pad=29)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=10, color=GRAY)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Exact-answer accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3)


def points(ax, xs, rows, native, *, intervals=True):
    ys = np.array([accuracy(r) for r in rows])
    ax.plot(xs, [accuracy(r) for r in native], "s--", color=INK, lw=1.2,
            mfc="white", mew=1.1, ms=6, zorder=4)
    if intervals:
        bounds = np.array([wilson(r) for r in rows])
        errors = np.maximum(0, np.vstack([ys - bounds[:, 0], bounds[:, 1] - ys]))
        ax.errorbar(xs, ys, yerr=errors, color=BLUE, lw=1.7, marker="o", ms=5,
                    elinewidth=1.0, capsize=3.5, zorder=5)
    else:
        ax.plot(xs, ys, "o-", color=BLUE, lw=1.7, ms=5, zorder=5)
    return ys


ax = axes[0, 0]
setup(ax, "A  Short-context development", "Same 12 development cases; best checkpoints shown")
ax.axhline(100, ls="--", color=INK, lw=1.2)
x = np.arange(3)
ys = [accuracy(r) for r in dev]
ax.bar(x, ys, width=0.52, color=BLUE, zorder=3)
for xx, yy, row in zip(x, ys, dev):
    ax.text(xx, yy + 3.0, f"{yy:.1f}% ({row['correct']}/{row['n']})", ha="center", fontsize=10)
ax.set_xticks(x, ["Linear fit\n(ridge)", "Answer training\n(FP32)", "Question\naugmentation"])
ax.set_xlim(-0.65, 2.65)

ax = axes[0, 1]
setup(ax, "B  Short-context held-out tests", "A fresh test set per attempt; native accuracy is 100%")
points(ax, x, short, short_native)
for xx, row in zip(x, short):
    yy = accuracy(row)
    ax.annotate(f"{yy:.1f}%", (xx, yy), xytext=(10, -15), textcoords="offset points", fontsize=10)
    ax.text(xx, 111, f"{row['correct']}/{row['n']}", ha="center", fontsize=10)
ax.set_xticks(x, ["Attempt 1\nQuestion augmentation", "Attempt 2\nFull question coverage", "Attempt 3\nLower learning rate"])
ax.set_xlim(-0.55, 2.7)

ax = axes[1, 0]
setup(ax, "C  Length stress test before retraining", "Frozen successful short-context translator; n = 16 per length")
points(ax, lengths, frozen, frozen_native)
for xx, row in zip(lengths, frozen):
    yy = accuracy(row)
    ax.annotate(f"{yy:.1f}%\n{row['correct']}/{row['n']}", (xx, yy),
                xytext=(10, -43 if xx == 90 else -24), textcoords="offset points", ha="left", fontsize=10)

ax = axes[1, 1]
setup(ax, "D  Held-out test after length + diversity training", "Selected checkpoint; n = 192 per length on a fresh test set")
points(ax, lengths, long, long_native)
for xx, row in zip(lengths, long):
    yy = accuracy(row)
    ax.annotate(f"{yy:.1f}%\n{row['correct']}/{row['n']}", (xx, yy), xytext=(0, -31),
                textcoords="offset points", ha="center", fontsize=10)

for ax in axes[1, :]:
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, ["90", "256", "512", "1,024"])
    ax.set_xlim(65, 1420)
    ax.minorticks_off()
    ax.set_xlabel("Nominal Qwen prefix length (tokens; logarithmic spacing)", labelpad=9)

notes = [
    "Error bars: pointwise 95% Wilson intervals for transferred accuracy in B–D; no intervals on selected development scores in A.",
    "B uses different fresh test sets. C and D use different documents and sample sizes; their difference is not a paired treatment effect.",
    "Within C and D, the same underlying documents recur across lengths. D still fails the native-gap gate at 512 and 1,024 tokens.",
    "Source: saved cross-family-20260925 run artifacts. Counts, input hashes and limitations are provided in figure-data.json.",
]
for i, note in enumerate(notes):
    fig.text(0.075, 0.132 - i * 0.023, note, fontsize=9.2, color=GRAY)

fig.savefig(OUT / "tinyllama-qwen-results.png", dpi=240)
fig.savefig(OUT / "tinyllama-qwen-results.svg")
plt.close(fig)
print(json.dumps({"png": str(OUT / "tinyllama-qwen-results.png"),
                  "svg": str(OUT / "tinyllama-qwen-results.svg"),
                  "source_files": len(SOURCES), "verified_data": True}, indent=2))
