"""Plot the frozen confirmation panel from verified scored three-arm records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = (
    ("arc_chat@off", "ARC-C"),
    ("bcb@off", "BigCodeBench"),
    ("math500@off", "MATH-500"),
    ("zebralogic@off", "ZebraLogic"),
    ("locomo@off", "LoCoMo"),
    ("longbench2_chat@off", "LongBench v2"),
    ("quality_chat@off", "QuALITY"),
    ("ruler@off", "RULER"),
)
ARMS = (
    ("small", "Native Mini", "#3B82B6"),
    ("mapped", "Routed Mini → Small", "#60876C"),
    ("big", "Native Small", "#202020"),
)


def read_data(source):
    receipt = json.loads((source / "verified.json").read_text())
    if not receipt["readback_verified"] or receipt["n"] != 64:
        raise ValueError("Require complete R2-verified confirmation evidence")
    hashes = {}
    for name in ("paired.jsonl", "summary.json"):
        hashes[name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if hashes[name] != receipt["files"]["quality/" + name]:
            raise ValueError("Source differs from published receipt")
    summary = json.loads((source / "summary.json").read_text())
    paired = [json.loads(line) for line in (source / "paired.jsonl").read_text().splitlines()]
    if len(paired) != 64 or len({r["uid"] for r in paired}) != 64:
        raise ValueError("Require exactly 64 unique questions")
    grouped = defaultdict(list)
    for row in paired:
        grouped[row["answers"]["big"]["benchmark"]].append(row)
    if set(grouped) != {task for task, _ in TASKS} or any(len(rows) != 8 for rows in grouped.values()):
        raise ValueError("Require eight questions from each of eight benchmark tasks")
    records = []
    for task, label in TASKS:
        rows = grouped[task]
        transfer = sum(r["answers"]["mapped"]["candidate_kind"] == "cache_transfer" for r in rows)
        for arm, display, _ in ARMS:
            records.append(
                dict(
                    benchmark=task,
                    label=label,
                    arm=arm,
                    series=display,
                    n=8,
                    mean_score=mean(r["answers"][arm]["score"] for r in rows),
                    transfer_n=transfer,
                    native_fallback_n=8 - transfer,
                    unique_documents=len({r["answers"]["big"]["doc"] for r in rows}),
                    paired_sha256=hashes["paired.jsonl"],
                )
            )
    for arm, _, _ in ARMS:
        actual = mean(r["mean_score"] for r in records if r["arm"] == arm)
        if abs(actual - summary["macro_mean_score"][arm]) > 1e-12:
            raise ValueError("Plotted means differ from official summary")
    if sum(r["transfer_n"] for r in records if r["arm"] == "mapped") != 14:
        raise ValueError("Unexpected transfer coverage")
    return records, summary


def render(records, summary, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "quality-by-benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(figsize=(16, 7.6), facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.77, bottom=0.25)
    fig.text(0.065, 0.955, "Inkling 2 quality by benchmark", fontsize=23, weight="bold", color="#202020")
    fig.text(
        0.065,
        0.910,
        "Frozen confirmation panel · 64 questions · 8 per benchmark · original task scorers",
        fontsize=13,
        color="#555555",
    )
    width = 0.19
    xs = np.arange(8)
    for offset, (arm, display, color) in enumerate(ARMS):
        scores = [r["mean_score"] for r in records if r["arm"] == arm]
        bars = ax.bar(
            xs + (offset - 1) * 0.27,
            scores,
            width,
            color=color,
            edgecolor=color,
            zorder=3,
            label=f"{display}  {summary['macro_mean_score'][arm]:.3f}",
        )
        for bar, value in zip(bars, scores, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.013,
                "1" if value == 1 else f"{value:.2f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=9.6,
                color="#333333",
            )
    fig.legend(
        loc="upper left",
        bbox_to_anchor=(0.06, 0.873),
        ncol=3,
        frameon=False,
        fontsize=13,
        handlelength=1.3,
        columnspacing=2.7,
    )
    ax.set_ylim(0, 1.09)
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylabel("Mean task score", labelpad=13, color="#555555")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="both", length=0, labelcolor="#555555", pad=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for _, label in TASKS], fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#E8E6E1", linewidth=1.1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#BCBAB4")
    ax.axvline(4.5, color="#B4B3AE", linestyle=(0, (4, 4)), linewidth=1)
    ax.axvline(6.5, color="#B4B3AE", linestyle=(0, (4, 4)), linewidth=1)
    for x, text in ((2, "Native route"), (5.5, "Mixed routes"), (7, "Transfer route")):
        ax.text(x, 1.075, text, ha="center", fontsize=11.5, weight="bold", color="#555555")
    for x, row in zip(xs, [r for r in records if r["arm"] == "mapped"], strict=True):
        ax.text(
            x,
            -0.105,
            f"{row['transfer_n']}/8 transferred",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=10.7,
            color="#666666",
        )
    fig.text(
        0.065,
        0.130,
        "Routed system used transfer for 14 questions and native Small for 50. It retained 48 of Small’s 49 full-credit answers.",
        fontsize=11.5,
        color="#333333",
    )
    fig.text(
        0.065,
        0.092,
        "Eight LoCoMo questions share one conversation. Scores use task-specific metrics; n = 8 per task gives a small diagnostic sample.",
        fontsize=10.5,
        color="#666666",
    )
    fig.text(
        0.065,
        0.055,
        "Equal-task means shown in the legend. Mini and Small each answered all 64 original prompts. Recorded December 8, 2026.",
        fontsize=10.5,
        color="#666666",
    )
    fig.savefig(output / "quality-by-benchmark.png", dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/inkling/figures"))
    args = parser.parse_args()
    records, summary = read_data(args.source)
    render(records, summary, args.output)
    print(
        json.dumps(
            dict(
                questions=64,
                tasks=8,
                transfer=14,
                fallback=50,
                means=summary["macro_mean_score"],
                output=str(args.output),
            )
        )
    )


if __name__ == "__main__":
    main()
