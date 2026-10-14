"""Render the completed, fixed HeteroFold quality comparison as research figures."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


ROOT = Path(__file__).resolve().parent
PAPER = {
    "qasper": {"native": 45.59, "mapped": 20.57},
    "hotpotqa": {"native": 64.56, "mapped": 42.65},
}
ARMS = ("native", "mapped", "no_context")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.report
    report = json.loads(report_path.read_text())
    if report["case_count"] != 400:
        raise ValueError("The comparison requires all 400 planned evaluation cases")
    scores = report["scores"]["by_dataset"]
    for dataset in PAPER:
        if scores[dataset]["count"] != 200:
            raise ValueError(f"Incomplete {dataset} cohort")
        for arm in ARMS:
            value = scores[dataset]["f1"][arm]
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"Invalid F1 for {dataset}/{arm}")
    runtime = report.get("map_runtime", {}).get("name", "cpu-fp32")
    if runtime not in ("cpu-fp32", "receiver-bf16"):
        raise ValueError(f"Unknown mapper runtime {runtime}")
    runtime_label = "BF16 receiver maps" if runtime == "receiver-bf16" else "FP32 CPU maps (reference)"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.1), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.24, top=0.76, wspace=0.13)
    measured_color, paper_color = "#2D6591", "#B5BBC2"
    width = 0.34
    for ax, (dataset, title) in zip(
        axes, (("qasper", "Qasper"), ("hotpotqa", "HotpotQA")), strict=True
    ):
        for index, arm in enumerate(ARMS):
            measured = scores[dataset]["f1"][arm]
            published = PAPER[dataset].get(arm)
            xpos = index if published is None else index - width / 2
            ax.bar(xpos, measured, width, color=measured_color, zorder=3)
            ax.text(xpos, measured + 1.5, f"{measured:.2f}", ha="center", fontsize=9)
            if published is not None:
                xpos = index + width / 2
                ax.bar(xpos, published, width, color=paper_color, zorder=3)
                ax.text(xpos, published + 1.5, f"{published:.2f}", ha="center", fontsize=9)
        ax.set_title(f"{title} · 200 cases", fontsize=12, pad=10)
        ax.set_xticks(range(3), ("Native prefill", "Transferred cache", "No context"))
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlim(-0.55, 2.5)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color="#E2E5E8", linewidth=0.6, zorder=0)
    axes[0].set_ylabel("LongBench token F1 (%)")
    fig.suptitle("HeteroFold: Qwen3-4B → Ministral-3-14B", y=0.985, fontsize=15)
    fig.legend(
        handles=[Patch(color=measured_color, label=f"Measured: {runtime_label}"),
                 Patch(color=paper_color, label="Paper Table 1 (v2)")],
        loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=False,
    )
    seed = report["decoding_protocol"]["seed"]
    fig.text(
        0.08, 0.055,
        f"Replication: seed {seed}, SDPA; point estimates. "
        "Paired case-bootstrap intervals are in the JSON report.\n"
        "Exact author calibration samples and evaluation seed are unavailable. "
        "No-context paper cells are omitted.\n"
        "Sources: longbench-report.json; arXiv:2609.32259v2, Table 1.",
        fontsize=9, linespacing=1.45,
    )
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(args.output_prefix.with_suffix(f".{extension}"), dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
