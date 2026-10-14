"""Render the verified HeteroFold timing comparison and source-cost boundary."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parent
PAPER_NATIVE = (445.1, 2099.6, 5178.2)
PAPER_TRANSFER = (128.4, 290.1, 483.2)
PAPER_SPEEDUP = (3.47, 7.24, 10.72)


def main() -> None:
    report = json.loads((ROOT / "heterofold-fa2-latency-v002/table4-latency.json").read_text())
    if report.get("partial") or report.get("format") != "heterofold-table4-latency-v1":
        raise ValueError("Timing report is incomplete")
    rows = report["results"]
    lengths = [row["receiver_article_tokens"] for row in rows]
    if lengths != [4096, 16384, 32768]:
        raise ValueError("Expected all three published context lengths")
    if not all(row["passed"] for row in report["native_raw_reconstruction_controls"]):
        raise ValueError("Native reconstruction control failed")
    native = [row["native"]["median_run"]["total_ms"] for row in rows]
    mapped = [row["transfer"]["median_run"]["total_ms"] for row in rows]
    speedup = [row["speedup"] for row in rows]
    fresh = [n / row["fresh_source_inclusive_diagnostic"]["median_run"]["total_ms"]
             for n, row in zip(native, rows, strict=True)]
    x = [length / 1024 for length in lengths]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.4))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.24, top=0.78, wspace=0.27)
    blue, orange, purple, gray = "#2D6591", "#B85E25", "#7959A0", "#727C85"
    ax = axes[0]
    ax.plot(x, native, "o-", color=blue, label="Native · measured")
    ax.plot(x, PAPER_NATIVE, "x--", color=blue, alpha=0.65, label="Native · paper")
    ax.plot(x, mapped, "o-", color=orange, label="Transfer · measured")
    ax.plot(x, PAPER_TRANSFER, "x--", color=orange, alpha=0.65, label="Transfer · paper")
    for xx, nn, mm in zip(x, native, mapped, strict=True):
        ax.annotate(f"{nn:.0f}", (xx, nn), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9)
        ax.annotate(f"{mm:.0f}", (xx, mm), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(90, 7500)
    ax.set_yticks([100, 200, 500, 1000, 2000, 5000])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylabel("Time to first receiver logit (ms, log scale)")
    ax.set_title("Primary latency · existing source cache", pad=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax = axes[1]
    ax.plot(x, speedup, "o-", color=purple, label="Measured · existing cache")
    ax.plot(x, PAPER_SPEEDUP, "x--", color=purple, alpha=0.65, label="Paper · existing cache")
    ax.plot(x, fresh, "^--", color=gray, label="Measured · fresh source included")
    for xx, measured, paper, inclusive in zip(x, speedup, PAPER_SPEEDUP, fresh, strict=True):
        ax.annotate(f"{measured:.2f}×", (xx, measured), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"{paper:.2f}×", (xx, paper), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"{inclusive:.2f}×", (xx, inclusive), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylim(0, 12)
    ax.set_ylabel("Native latency / transfer latency")
    ax.set_title("Speedup depends on source-cache reuse", pad=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    for ax in axes:
        ax.set_xlim(1, 35)
        ax.set_xticks(x, ("4K", "16K", "32K"))
        ax.set_xlabel("Receiver article tokens")
        ax.grid(axis="y", color="#E2E5E8", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("HeteroFold: Qwen3-4B → Ministral-3-14B", fontsize=15, y=0.97)
    fig.text(0.085, 0.045,
             "Two H100 80GB GPUs over NV18 · batch 2 · BF16 maps · FlashAttention-2 · median of 3 runs.\n"
             "Each measurement follows a matched warm-up. Controlled public-text fixtures approximate the paper's articles.\n"
             "Sources: table4-latency.json; arXiv:2609.32259v2, Table 4. Source prefill is excluded from primary latency.",
             fontsize=9, linespacing=1.45)
    for extension in ("png", "svg"):
        fig.savefig(ROOT / f"heterofold-latency.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
