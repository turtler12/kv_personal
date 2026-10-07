"""Plot the independently replayed fixed-weight TRAIN normalization diagnostic."""

from pathlib import Path
import hashlib
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "qwen-granite-input-normalization-diagnostic-v1/python310-retry-v1"
raw = (RUN / "summary-v1.json").read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "d9c7681eec39ad0ca02e6b24a9faa99e572beb6494a587b47c47bc244442ae67"
)
s = json.loads(raw)
assert s["cases"] == 32 and s["arm_case_rows"] == 96 and s["metric_rows"] == 7680
assert s["quality_certified"] is False and s["no_quality_or_optimal_map_claim"]
acceptance = json.loads((RUN / "diagnostic-independent-acceptance-v1.json").read_text())
assert (
    acceptance["accepted"]
    and acceptance["summary"]["sha256"] == hashlib.sha256(raw).hexdigest()
)
colors = ["#2668A7", "#D47B08", "#167D78"]
labels = [
    "A  Original layer map + original statistics",
    "B  Selected layer map + original statistics",
    "C  Selected layer map + recalibrated statistics",
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#172B3A",
        "axes.titleweight": "bold",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.8))
fig.subplots_adjust(left=0.075, right=0.97, bottom=0.24, top=0.70, wspace=0.29)
fig.text(
    0.055,
    0.94,
    "Recalibrating input statistics reduces the layer-map regression",
    fontsize=21,
    fontweight="bold",
)
fig.text(
    0.055,
    0.892,
    "Qwen3 → Granite • fixed weights • GH200 • 32 previously exposed training cases",
    fontsize=12,
    color="#546574",
)
xx = np.arange(2)
width = 0.24
for i, (arm, label, color) in enumerate(zip(s["arm_order"], labels, colors)):
    for ax, key in zip(axes, ["cache", "kl"]):
        vals = [
            s["buckets"][b]["arms"][arm]["mean_case_cache_error"]
            if key == "cache"
            else s["buckets"][b]["arms"][arm]["mapped"]["kl_mean"]
            for b in s["bucket_order"]
        ]
        bars = ax.bar(
            xx + (i - 1) * width, vals, width=width, color=color, label=label, zorder=3
        )
        for bar, val in zip(bars, vals):
            ax.annotate(
                f"{val:.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                fontweight="bold",
                color=color,
            )
axes[0].set_yscale("log")
axes[0].set(
    ylim=(0.5, 80),
    ylabel="Mean per-case cache error (SSE/SST, log scale)",
    title="Much smaller cache error after recalibration",
)
axes[1].set(
    ylim=(0, 11.8),
    ylabel="Mean KL from native output (lower is better)",
    title="Receiver output remains far from the control",
)
for ax in axes:
    ax.set(xticks=xx, xticklabels=["~256 prefix tokens", "~512 prefix tokens"])
    ax.grid(axis="y", alpha=0.2, zorder=0)
handles, _ = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper left",
    bbox_to_anchor=(0.07, 0.852),
    frameon=False,
    ncol=1,
    fontsize=11,
)
fig.text(
    0.055,
    0.15,
    "Only the layer map changes from A to B; only input means/scales change from B to C. No optimizer steps.",
    fontsize=11,
)
fig.text(
    0.055,
    0.11,
    "C reduces cache error by about 97% vs B and KL by about 46–47%; its KL remains 8.7–9.8× the original-map control.",
    fontsize=11,
)
fig.text(
    0.055,
    0.056,
    "16 measurement cases per bucket; calibration uses a separate 32 TRAIN cases. No fresh quality evaluation or optimal-map claim.\nThe result supports a conditional normalization effect. Recalibration also changes the sample used to estimate the statistics.",
    fontsize=10,
    color="#546574",
)
for ext in ["png", "pdf", "svg"]:
    fig.savefig(ROOT / ("normalization-diagnostic." + ext), dpi=180, facecolor="white")
plt.close(fig)
