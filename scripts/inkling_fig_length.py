"""Render observed quality versus original input length from paired Inkling scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("mini", "transfer", "small")
STYLE = {
    "mini": ("#347eb8", "--", "o", "Native Mini"),
    "transfer": ("#58896b", "-", "s", "Mini → Small transfer"),
    "small": ("#222222", ":", "D", "Native Small"),
}
PANELS = [
    ("quality_chat@off", "QuALITY", "Development · repeated-phrase selector · 2,048 output tokens"),
    ("locomo@off", "LoCoMo", "Development · repeated-phrase selector · 2,048 output tokens"),
    ("longbench2_chat@off", "LongBench2", "Development · repeated-phrase selector · 2,048 output tokens"),
    ("ruler@off", "RULER retrieval", "Development · repeated-phrase selector · 2,048 output tokens"),
    ("ruler-long", "RULER long-context diagnostic", "Repeated-phrase selector · 128 output tokens"),
    ("natural-six", "LongBench2 natural-document diagnostic", "Mini-ranked passages + 32 slots · 2,048 output tokens"),
]
FIELDS = [
    "panel",
    "uid",
    "document",
    "original_input_tokens",
    "bucket_upper_tokens",
    "arm",
    "score",
    "output_budget",
    "cohort",
    "source_file",
    "source_sha256",
]


def read_rows(path):
    return [json.loads(line) for line in path.open()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_records(results):
    records = []

    def add(panel, row, tokens, document, scores, budget, cohort, sources, bucket=None):
        if tokens <= 0 or set(scores) != set(ARMS):
            raise ValueError("incomplete three-arm original-input observation")
        upper = bucket or next(b for b in (4096, 8192, 16384, 32768) if tokens <= b)
        for arm, score in scores.items():
            if not 0 <= score <= 1:
                raise ValueError("invalid official score")
            records.append(
                dict(
                    panel=panel,
                    uid=row["uid"],
                    document=document,
                    original_input_tokens=tokens,
                    bucket_upper_tokens=upper,
                    arm=arm,
                    score=score,
                    output_budget=budget,
                    cohort=cohort,
                    source_file="|".join(str(p.relative_to(results)) for p in sources),
                    source_sha256="|".join(sha(p) for p in sources),
                )
            )

    source = results / "anchor-development-long32/mapped/paired.jsonl"
    dev = read_rows(source)
    if len(dev) != 32:
        raise ValueError("require complete development long32")
    for row in dev:
        answers = row["answers"]
        big = answers["big"]
        if (
            big["prompt_tokens"] != answers["small"]["prompt_tokens"]
            or answers["mapped"]["candidate_kind"] != "cache_transfer"
            or answers["mapped"]["original_input_ids_sha256"] != big["raw_response"]["input_ids_sha256"]
        ):
            raise ValueError("original input or genuine-transfer proof differs")
        add(
            big["benchmark"],
            row,
            big["prompt_tokens"],
            big["doc"],
            {arm: answers[key]["score"] for arm, key in zip(ARMS, ("small", "mapped", "big"), strict=True)},
            big["generation"]["max_tokens"],
            "development32-forced-transfer",
            [source],
        )

    for label, window in (("128k", 131072), ("256k", 262144)):
        source = results / f"anchor-ruler/{label}/paired.jsonl"
        native_source = results / f"ruler-{label}/paired.jsonl"
        original = {r["uid"]: r for r in read_rows(native_source)}
        for row in read_rows(source):
            native = original[row["uid"]]
            answers = row["answers"]
            if (
                row["original_input_ids_sha256"] != native["original_input_ids_sha256"]
                or answers["native_small"]["score"] != native["answers"]["small"]["score"]
            ):
                raise ValueError("long-window native reference differs")
            length = len(answers["native_small"]["raw_request"]["actual_input_ids"])
            if length != row["timing"]["prompt_tokens"]:
                raise ValueError("long-window actual prompt length differs")
            add(
                "ruler-long",
                row,
                length,
                row["uid"],
                {
                    "mini": native["answers"]["mini"]["score"],
                    "transfer": answers["mapped"]["score"],
                    "small": answers["native_small"]["score"],
                },
                128,
                "three-distinct-generated-tasks-per-window",
                [source, native_source],
                window,
            )

    source = results / "natural-budget-diagnostics/query-four-slots/five-arm-quality/paired.jsonl"
    for row in read_rows(source):
        answers = row["answers"]
        small_ids = answers["small"]["raw_request"]["actual_input_ids"]
        mini_ids = answers["mini"]["raw_request"]["actual_input_ids"]
        if small_ids != mini_ids:
            raise ValueError("natural native prompts differ")
        add(
            "natural-six",
            row,
            len(small_ids),
            row["uid"],
            {arm: answers[key]["score"] for arm, key in zip(ARMS, ("mini", "mapped32", "small"), strict=True)},
            2048,
            "same-six-posthoc-forced-transfer",
            [source],
            row["declared_window"],
        )
    if len(records) != 44 * 3 or len({(r["panel"], r["uid"], r["arm"]) for r in records}) != len(records):
        raise ValueError("expected exactly 44 complete paired cases")
    return records


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["panel"], int(r["bucket_upper_tokens"]), r["arm"]].append(r)
    summaries = {}
    for key, rows in groups.items():
        docs = defaultdict(list)
        for row in rows:
            docs[row["document"]].append(float(row["score"]))
        values = [np.array(v) for v in docs.values()]
        mean = np.mean([float(r["score"]) for r in rows])
        low = high = None
        if len(values) >= 2:
            rng = np.random.default_rng(20261208)
            draws = rng.integers(0, len(values), size=(10000, len(values)))
            totals = np.array([a.sum() for a in values])
            counts = np.array([len(a) for a in values])
            samples = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            low, high = np.quantile(samples, [0.025, 0.975])
        summaries[key] = dict(
            mean=mean,
            low=low,
            high=high,
            n=len(rows),
            documents=len(docs),
            tokens=float(np.median([int(r["original_input_tokens"]) for r in rows])),
        )
    return summaries


def render(records, output):
    summary = summarize(records)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelcolor": "#393b3c",
            "xtick.color": "#5d6264",
            "ytick.color": "#5d6264",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.80, bottom=0.16, hspace=0.62, wspace=0.20)
    fig.suptitle(
        "How answer quality changes with input length",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=23,
        fontweight="bold",
        color="#252929",
    )
    fig.text(
        0.055,
        0.932,
        "Inkling 2 Mini → Small · original input tokens · every plotted mapped answer used transfer",
        fontsize=12,
        color="#555d60",
    )
    handles = [
        Line2D(
            [0],
            [0],
            color=STYLE[a][0],
            linestyle=STYLE[a][1],
            marker=STYLE[a][2],
            linewidth=2.5,
            markersize=7,
            label=STYLE[a][3],
        )
        for a in ARMS
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.904),
        frameon=False,
        ncol=3,
        fontsize=12,
        handlelength=3,
        columnspacing=2.5,
    )
    for ax, (panel, title, subtitle) in zip(axes.flat, PANELS, strict=True):
        buckets = sorted({b for p, b, _ in summary if p == panel})
        for arm, offset in zip(ARMS, (-0.025, 0, 0.025), strict=True):
            points = [summary[panel, b, arm] for b in buckets]
            x = [p["tokens"] * 2**offset for p in points]
            y = [p["mean"] for p in points]
            color, line, marker, _ = STYLE[arm]
            ax.plot(
                x,
                y,
                color=color,
                linestyle=line,
                marker=marker,
                linewidth=2.2,
                markersize=7,
                markerfacecolor="white" if arm != "transfer" else color,
                markeredgewidth=1.7,
                zorder=5,
            )
            for xp, point in zip(x, points, strict=True):
                if point["low"] is not None:
                    ax.errorbar(
                        xp,
                        point["mean"],
                        yerr=[[point["mean"] - point["low"]], [point["high"] - point["mean"]]],
                        fmt="none",
                        color=color,
                        alpha=0.25,
                        linewidth=1.7,
                        capsize=3,
                        zorder=2,
                    )
        ax.set_title(title, loc="left", pad=36, fontweight="bold", color="#303638")
        ax.text(0, 1.10, subtitle, transform=ax.transAxes, fontsize=9, color="#60696c")
        previous_x = None
        for b in buckets:
            p = summary[panel, b, "transfer"]
            close = previous_x is not None and p["tokens"] / previous_x < 1.35
            y = 1.06 if not close else 0.86
            ax.text(
                p["tokens"],
                y,
                f"n={p['n']}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#707777",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1),
            )
            previous_x = p["tokens"]
        ax.set_xscale("log", base=2)
        if panel in ("ruler-long", "natural-six"):
            ticks = [65536, 131072, 262144]
            ax.set_xlim(45000, 310000)
        else:
            ticks = [2048, 4096, 8192, 16384, 32768]
            ax.set_xlim(2400, 35000)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{int(t / 1024)}K" for t in ticks])
        ax.set_ylim(-0.04, 1.14)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", ".25", ".50", ".75", "1.00"])
        ax.grid(axis="y", color="#e5e8e7", linewidth=0.8)
        ax.grid(axis="x", color="#f0f2f1", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#c6cdca")
        ax.tick_params(axis="both", length=0, pad=6)
    axes[0, 0].set_ylabel("Mean official score", labelpad=12)
    axes[1, 0].set_ylabel("Mean official score", labelpad=12)
    fig.text(
        0.50,
        0.105,
        "Original full input length in Small tokens · each point is the median length of its bucket",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.055,
        0.060,
        "Faint whiskers show 95% document-bootstrap intervals where ≥2 document groups exist. "
        "LoCoMo’s 8 questions share one conversation.",
        fontsize=10,
        color="#60696c",
    )
    fig.text(
        0.055,
        0.032,
        "Tiny diagnostic buckets (n=2 or 3) have limited uncertainty estimates. "
        "Panels use the labeled selectors and output budgets; curves describe different questions at each length.",
        fontsize=10,
        color="#60696c",
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"quality-by-context.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Rebuild the plotted CSV from archived paired results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/inkling/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "quality-by-context.csv"
    if args.results:
        records = export_records(args.results)
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    else:
        with csv_path.open() as stream:
            records = list(csv.DictReader(stream))
    render(records, args.output)
    print(json.dumps(dict(unique_questions=len(records) // 3, plotted_rows=len(records), output=str(args.output))))


if __name__ == "__main__":
    main()
