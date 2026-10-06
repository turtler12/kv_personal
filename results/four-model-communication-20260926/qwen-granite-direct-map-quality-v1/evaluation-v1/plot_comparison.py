"""Plot the accepted fixed-map comparison without rerunning models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
COMPARISON_SHA256 = "84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e"
REVIEW_SHA256 = "4965aad872f18d9b3fe77c4d17fdccaf057900eadd0cf7ecd99a3b67bafc1cd9"
ACCEPTANCE_SHA256 = "cf15aafed5e8600c45c33c490f2cfcbe51ab87517590956d9b16f19f763c83c4"


def read_pinned(name: str, expected: str) -> dict[str, Any]:
    raw = (ROOT / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{name} changed")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError(f"{name} must contain an object")
    return value


comparison = read_pinned("comparison-v1.json", COMPARISON_SHA256)
review = read_pinned("comparison-independent-review-v1.json", REVIEW_SHA256)
acceptance = read_pinned("evaluation-independent-acceptance-v1.json", ACCEPTANCE_SHA256)
if (
    comparison.get("schema") != "qwen-granite-direct-map-quality-comparison/v1"
    or comparison.get("classification") != "DIRECT_MAP_NOT_SUPPORTED"
    or review.get("approved") is not True
    or review.get("comparison", {}).get("sha256") != COMPARISON_SHA256
    or review.get("evaluation_acceptance", {}).get("sha256") != ACCEPTANCE_SHA256
    or acceptance.get("approved") is not True
    or acceptance.get("verdict") != "ACCEPT_VALID_DIRECT_MAP_QUALITY_EVALUATION_PHASE"
):
    raise ValueError("accepted fixed-map comparison lineage changed")

buckets = ["approximately-256", "approximately-512"]
bucket_labels = ["~256", "~512"]
control = str(comparison["baseline"])
direct = str(comparison["candidate"])
candidate_labels = ["Normalized-depth control", "Fixed direct map"]
colors = ["#2368A2", "#C44E52"]
x = np.arange(len(buckets))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
figure, axes = plt.subplots(
    1, 3, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1, 1, 0.83]}
)

for axis, metric, title, ylabel in zip(
    axes[:2],
    ["mean_mapped_native_kl", "mean_mapped_nll_delta"],
    ["Distribution mismatch", "Continuation loss above native"],
    ["Mean KL (nats; lower is better)", "Mean NLL difference (nats/token)"],
    strict=True,
):
    for label, display, color, offset in zip(
        [control, direct], candidate_labels, colors, [-0.18, 0.18], strict=True
    ):
        values = [
            comparison["buckets"][key]["candidates"][label][metric] for key in buckets
        ]
        bars = axis.bar(
            x + offset, values, width=0.32, color=color, label=display, zorder=3
        )
        axis.bar_label(
            bars, labels=[f"{value:.4f}" for value in values], padding=5, fontsize=10
        )
    axis.axhline(
        0.02,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label="Absolute reference: 0.02",
    )
    axis.set_xticks(x, bucket_labels)
    axis.set_xlabel("Prefix token bucket")
    axis.set_ylabel(ylabel)
    axis.set_title(title, fontweight="bold", pad=12)
    axis.set_ylim(0, max(patch.get_height() for patch in axis.patches) * 1.18)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.16)

wins = [comparison["buckets"][key]["paired_kl_improvements"] for key in buckets]
bars = axes[2].bar(x, wins, width=0.5, color=colors[1], zorder=3)
axes[2].bar_label(bars, labels=[f"{value}/32" for value in wins], padding=5)
axes[2].axhline(20, color="#555555", linestyle="--", linewidth=1.2)
axes[2].text(0.5, 20.6, "Required: 20/32", ha="center", fontsize=10, color="#555555")
axes[2].set_ylim(0, 32)
axes[2].set_yticks([0, 8, 16, 24, 32])
axes[2].set_xticks(x, bucket_labels)
axes[2].set_xlabel("Prefix token bucket")
axes[2].set_ylabel("Cases with lower KL than control")
axes[2].set_title("Direct-map wins", fontweight="bold", pad=12)
axes[2].set_axisbelow(True)
axes[2].grid(axis="y", alpha=0.16)

figure.suptitle(
    "Qwen3 → Granite: fixed direct-map warm start worsened fidelity",
    fontsize=16,
    fontweight="bold",
    y=0.98,
)
handles, labels = axes[0].get_legend_handles_labels()
figure.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.07),
    ncol=3,
    frameon=False,
    fontsize=10,
)
figure.text(
    0.5,
    0.027,
    "64 fresh DEV cases • 32/bucket • 64-token suffix • native parity 128/128 • "
    "no route qualification, speed, or global-map claim",
    ha="center",
    fontsize=9,
    color="#555555",
)
figure.subplots_adjust(top=0.80, bottom=0.24, left=0.065, right=0.985, wspace=0.36)

for extension in ("png", "pdf"):
    output = ROOT / f"comparison-v1.{extension}"
    if output.exists():
        raise FileExistsError(output)
    figure.savefig(output, dpi=180, facecolor="white")
    print(output)
