#!/usr/bin/env python3
"""Render a simple waterfall chart of the strongest completed KV-cache result."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROWS_PATH = (
    REPO
    / "results/kv-transfer/qwen3-4b-residual-feature-ablation-20260816T232710Z"
    / "arms/ridge-r8/final_samples.json"
)

OBSERVED = "#263B53"
RIDGE = "#397DB3"
RESIDUAL = "#18A875"
CONNECTOR = "#8A96A6"
INK = "#172033"
MUTED = "#5E6878"
GRID = "#E1E6ED"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titleweight": "bold",
        "axes.titlesize": 24,
        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#C7CFDA",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": MUTED,
        "svg.hashsalt": "kv-cache-waterfall-20260817",
    }
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def load_summary() -> dict[str, object]:
    rows = json.loads(ROWS_PATH.read_text())
    if len(rows) != 40 or len({row["sample_id"] for row in rows}) != 40:
        raise ValueError("expected 40 unique paired Qwen3-4B rows")

    # The first 20 windows selected the input feature. The last 20 are untouched confirmation.
    confirmation = rows[20:]
    direct = mean([float(row["direct_kl32"]) for row in confirmation])
    ridge = mean([float(row["ridge_kl32"]) for row in confirmation])
    residual = mean([float(row["residual_kl32"]) for row in confirmation])

    summary: dict[str, object] = {
        "schema_version": "kv-cache-best-waterfall/v1",
        "model_pair": "Qwen3-4B Instruct to Thinking",
        "metric": "mean oracle-forced KL over 32 target rollout steps",
        "evaluation": "untouched confirmation windows 77-96",
        "n": len(confirmation),
        "direct_kl32": direct,
        "ridge_kl32": ridge,
        "ridge_rank8_residual_kl32": residual,
        "ridge_reduction": direct - ridge,
        "residual_reduction": ridge - residual,
        "total_reduction": direct - residual,
        "ridge_reduction_percent": 100 * (direct - ridge) / direct,
        "residual_reduction_percent_vs_ridge": 100 * (ridge - residual) / ridge,
        "total_reduction_percent": 100 * (direct - residual) / direct,
        "source": str(ROWS_PATH.relative_to(REPO)),
        "source_sha256": sha256(ROWS_PATH),
    }

    assert math.isclose(direct, 0.061669921875, abs_tol=1e-15)
    assert math.isclose(ridge, 0.0407958984375, abs_tol=1e-15)
    assert math.isclose(residual, 0.036114501953125, abs_tol=1e-15)
    return summary


def render(summary: dict[str, object]) -> None:
    direct = float(summary["direct_kl32"])
    ridge = float(summary["ridge_kl32"])
    residual = float(summary["ridge_rank8_residual_kl32"])
    ridge_gain = float(summary["ridge_reduction"])
    residual_gain = float(summary["residual_reduction"])
    ridge_percent = float(summary["ridge_reduction_percent"])
    residual_percent = float(summary["residual_reduction_percent_vs_ridge"])
    total_percent = float(summary["total_reduction_percent"])

    x = [0, 1, 2, 3]
    width = 0.68
    fig, ax = plt.subplots(figsize=(12, 7.5), facecolor="white")

    ax.bar(x[0], direct, width=width, color=OBSERVED, zorder=3)
    ax.bar(x[1], ridge_gain, bottom=ridge, width=width, color=RIDGE, zorder=3)
    ax.bar(x[2], residual_gain, bottom=residual, width=width, color=RESIDUAL, zorder=3)
    ax.bar(x[3], residual, width=width, color=OBSERVED, zorder=3)

    levels = [direct, ridge, residual]
    for index, level in enumerate(levels):
        ax.plot(
            [x[index] + width / 2, x[index + 1] - width / 2],
            [level, level],
            color=CONNECTOR,
            linewidth=1.6,
            zorder=2,
        )

    ax.text(x[0], direct + 0.0014, f"{direct:.4f}", ha="center", va="bottom", fontweight="bold", color=INK)
    ax.text(
        x[1],
        ridge + ridge_gain / 2,
        f"−{ridge_gain:.4f}\n−{ridge_percent:.1f}%",
        ha="center",
        va="center",
        fontweight="bold",
        color="white",
        linespacing=1.35,
    )
    ax.text(
        x[2],
        ridge + 0.0011,
        f"−{residual_gain:.4f}  (−{residual_percent:.1f}%)",
        ha="center",
        va="bottom",
        fontweight="bold",
        color=RESIDUAL,
    )
    ax.text(x[3], residual + 0.0014, f"{residual:.4f}", ha="center", va="bottom", fontweight="bold", color=INK)

    ax.set_title(f"KV-cache adapter reduces trajectory error by {total_percent:.1f}%", pad=24)
    ax.set_xlabel("Transfer pipeline", labelpad=18)
    ax.set_ylabel("Mean 32-step trajectory KL", labelpad=18)
    ax.set_xticks(x, ["Direct reuse", "Ridge reduction", "Residual reduction", "Final adapter"])
    ax.set_ylim(0, 0.069)
    ax.set_yticks([value / 100 for value in range(0, 7)])
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.tick_params(axis="y", length=0)

    legend = [
        Patch(facecolor=OBSERVED, label="Observed trajectory error"),
        Patch(facecolor=RIDGE, label="Removed by ridge"),
        Patch(facecolor=RESIDUAL, label="Removed by residual"),
    ]
    ax.legend(handles=legend, loc="upper right", frameon=False, ncol=1)

    fig.tight_layout(pad=2.2)
    fig.savefig(
        HERE / "best-kv-cache-results.png",
        dpi=200,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    fig.savefig(
        HERE / "best-kv-cache-results.svg",
        facecolor="white",
        metadata={"Date": None},
    )
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    (HERE / "data.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(summary)
    print(f"Wrote {HERE / 'best-kv-cache-results.png'}")
    print(f"Wrote {HERE / 'best-kv-cache-results.svg'}")


if __name__ == "__main__":
    main()
