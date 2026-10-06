"""Plot the accepted fixed-coverage comparison without recomputing its gates."""

from pathlib import Path
import hashlib
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/four-model-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "evaluation-resource-retry-v1/comparison-v1.json"
EXPECTED_SHA = "fa800ca71b7023dbef0f45126decadc48056822e6ecd8f0b70d9889a16faed4a"


def main() -> None:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA:
        raise ValueError("Accepted comparison changed")
    result = json.loads(raw)
    buckets = [result["buckets"][name] for name in (
        "approximately-256", "approximately-512")]
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    x = np.arange(2)
    for ax, field, title in zip(axes, ("mean_mapped_native_kl", "mean_mapped_nll_delta"),
                               ("Divergence from native Granite (KL)",
                                "Extra continuation loss (NLL difference)")):
        for offset, key, label, color in (
                (-0.19, "current_endpoint", "Before: 64 updates", "#8696ab"),
                (0.19, "extended_endpoint", "After: 576 total updates", "#176ca4")):
            values = [b["candidates"][key][field] for b in buckets]
            bars = ax.bar(x + offset, values, width=0.36, label=label, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=11)
        ax.axhline(0.02, color="#b7353d", linestyle="--", linewidth=1.6,
                   label="Absolute target: 0.02")
        ax.set_xticks(x, ["≈256 tokens", "≈512 tokens"])
        ax.set_xlabel("Recipient prefix length")
        ax.set_title(title, fontsize=14, pad=14)
        ax.set_ylim(0, max(b["candidates"]["current_endpoint"][field] for b in buckets) * 1.21)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
        ax.set_ylabel("Mean across 32 held-out cases · lower is better", fontsize=10)
    fig.suptitle("Qwen → Granite: better transfer after 512 additional training examples",
                 fontsize=17, weight="bold", y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.115),
               ncol=3, frameon=False, fontsize=11)
    fig.text(0.5, 0.069,
             "All 64 held-out cases improved and beat source controls. Both length groups passed the relative gates.",
             ha="center", fontsize=11)
    fig.text(0.5, 0.026,
             "Both still miss the absolute quality targets. No route is qualified. These are distribution/loss metrics, not answer accuracy.",
             ha="center", fontsize=10, color="#9a2931")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.81, bottom=0.28, wspace=0.30)
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / f"accepted-coverage-result-v1.{suffix}", dpi=180,
                    facecolor="white", metadata={"Title": "Accepted Qwen to Granite coverage comparison"})
    plt.close(fig)


if __name__ == "__main__":
    main()
