#!/usr/bin/env python3
"""Render the measured live 4B-prefill to 32B-decode phase breakdown."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "4b-to-32b-live-phase-breakdown.json"
OUTPUT = ROOT / "4b-to-32b-ttft-components-horizontal.png"


def main() -> None:
    payload = json.loads(DATA.read_text())
    phases = list(reversed(list(payload["phases_ms"].items())))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": 650,
            "axes.titlesize": 20,
            "axes.labelsize": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=200)
    fig.patch.set_facecolor("#F7F8FA")
    ax.set_facecolor("#F7F8FA")
    fig.subplots_adjust(left=0.31, right=0.94, top=0.74, bottom=0.17)

    accent = "#F59E0B"
    target = "#315B8A"
    transfer = "#64748B"
    for index, (name, value) in enumerate(phases):
        if name == "4B prompt prefill":
            color = accent
        elif "32B" in name:
            color = target
        else:
            color = transfer
        ax.hlines(index, 0, value, color=color, linewidth=3.0, alpha=0.9, zorder=2)
        ax.scatter(value, index, s=85, color=color, edgecolor="white", linewidth=1.1, zorder=3)
        ax.text(
            value + 2.6,
            index,
            f"{value:.1f} ms",
            va="center",
            ha="left",
            fontsize=10.5,
            color=color,
            fontweight=650,
        )

    ttft = float(payload["ttft_ms"])
    small_setup = (
        payload["phases_ms"]["4B prompt prefill"]
        + payload["phases_ms"]["KV transfer and mapping"]
    )
    large_steps = ttft - small_setup
    ax.set_yticks(range(len(phases)), [name for name, _ in phases])
    ax.set_xlim(0, 102)
    ax.set_ylim(-0.7, len(phases) - 0.3)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.grid(axis="x", color="#D8DEE8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9AA7B8")
    ax.tick_params(axis="y", length=0, colors="#233044", pad=8)
    ax.tick_params(axis="x", colors="#667085")
    ax.set_xlabel("Measured phase time (milliseconds)", color="#475467", labelpad=11)
    fig.text(
        0.31,
        0.925,
        "Where 4B-prefill → 32B-decode first-token time goes",
        ha="left",
        va="top",
        color="#101828",
        fontsize=20,
        fontweight=650,
    )
    fig.text(
        0.31,
        0.872,
        f"Mapped Qwen3 4B → Qwen3 32B · TTFT {ttft:.1f} ms\n"
        f"4B prefill + mapping {small_setup:.1f} ms vs. downstream 32B work {large_steps:.1f} ms",
        fontsize=10.3,
        color="#667085",
        ha="left",
        va="top",
        linespacing=1.35,
    )
    fig.text(
        0.31,
        0.055,
        "Source: one warm live /v1/compare request on 2026-09-10, max_new_tokens=1. "
        "Single-request timing, not a latency distribution.",
        fontsize=8.8,
        color="#7A8699",
        ha="left",
    )
    fig.savefig(OUTPUT, facecolor=fig.get_facecolor(), metadata={"Software": "matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()
