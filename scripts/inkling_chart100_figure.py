"""Plot the eleven benchmark summaries once every planned question has been scored."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.inkling_fig_length import summarize

TASKS = [
    ("arc_chat", "ARC-Challenge"),
    ("hellaswag", "HellaSwag"),
    ("piqa", "PIQA"),
    ("zebralogic", "ZebraLogic"),
    ("quality_chat", "QuALITY"),
    ("contractnli", "ContractNLI"),
    ("bamboo", "BAMBOO PaperQA"),
    ("longbench2_chat", "LongBench v2"),
    ("ruler", "RULER"),
    ("mrcr", "MRCR"),
    ("locomo", "LoCoMo"),
]
ARMS = [
    ("small", "Native Mini", "#547b9e"),
    ("mapped", "Mini → Small", "#36845f"),
    ("big", "Native Small", "#262932"),
    ("evidence_only", "Same passages only", "#bd8543"),
]


def render_lengths(root, out, *, merged=None):
    panels = ["ruler", "mrcr", "locomo", "quality_chat", "longbench2_chat"]
    bounds = [2**power for power in range(10, 17)]
    records = []
    arms = ARMS if merged is None else ARMS[:3]
    seen = {name: set() for name in panels}
    files = [merged] if merged else [root / (n + "@off") / "scored" / "questions-and-answers.jsonl" for n in panels]
    for path in files:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                name = row["benchmark"].removesuffix("@off")
                if name not in seen:
                    continue
                if row["uid"] in seen[name]:
                    raise ValueError(f"Duplicate question in {path}")
                seen[name].add(row["uid"])
                tokens = row["answers"]["big"]["original_context_tokens"]
                if not 0 < tokens <= bounds[-1]:
                    raise ValueError(f"Unexpected original context length {tokens}")
                upper = next(b for b in bounds if tokens <= b)
                for arm, _, _ in arms:
                    records.append(
                        dict(
                            panel=name,
                            document=row["doc"],
                            arm=arm,
                            original_input_tokens=tokens,
                            bucket_upper_tokens=upper,
                            score=row["answers"][arm]["score"],
                        )
                    )
    if any(len(ids) != 100 for ids in seen.values()):
        raise ValueError("Incomplete context panel")
    summary = summarize(records)
    with (out / "chart100-quality-by-context.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "benchmark",
                "bucket_upper_tokens",
                "arm",
                "median_context_tokens",
                "n",
                "documents",
                "mean",
                "ci95_low",
                "ci95_high",
            ]
        )
        for (name, upper, arm), row in sorted(summary.items()):
            w.writerow([name, upper, arm, *[row[key] for key in ("tokens", "n", "documents", "mean", "low", "high")]])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.12, wspace=0.20, hspace=0.40)
    for ax, name in zip(axes.flat[:-1], panels, strict=True):
        for index, (arm, label, color) in enumerate(arms):
            style, marker = ["--", "-", ":", "-."][index], ["o", "s", "D", "^"][index]
            rows = [summary[name, upper, arm] for upper in bounds if (name, upper, arm) in summary]
            x = [r["tokens"] for r in rows]
            y = [r["mean"] for r in rows]
            ax.plot(x, y, color=color, ls=style, marker=marker, lw=1.6, ms=5, label=label)
            if arm == "mapped":
                for idx, (xx, r) in enumerate(zip(x, rows, strict=True)):
                    if r["low"] is not None:
                        ax.vlines(xx, r["low"], r["high"], color=color, alpha=0.5, lw=1.5)
                    y_count = 0.085 if idx and xx / x[idx - 1] < 1.3 else 0.035
                    ax.text(xx, y_count, str(r["n"]), color="#464646", ha="center", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xlim(500, 70000)
        ax.set_ylim(-0.02, 1.04)
        ticks = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
        ax.set_xticks(ticks, [f"{tick // 1024}K" for tick in ticks])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(dict(TASKS)[name], loc="left")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), frameon=False, loc="center left", fontsize=12)
    fig.suptitle(
        "Inkling 2 Mini → Small  ·  quality by original context length", x=0.035, ha="left", fontsize=20, weight="bold"
    )
    fig.text(
        0.035,
        0.033,
        "Each point is the mean at its bucket’s median receiver-token length. Counts appear below each series. Bars show 95% document-bootstrap intervals for transfer where estimable.",
        fontsize=10,
    )
    fig.savefig(out / "chart100-quality-by-context.png", dpi=180)
    plt.close(fig)


def render(root, out):
    by_task = {}
    bamboo_docs = []
    for p in root.glob("*/scored/summary.json"):
        row = json.loads(p.read_text())
        name = row["benchmark"].removesuffix("@off")
        if name in by_task or not row["complete"] or row["n"] != {"bamboo": 84, "bamboo4k": 16}.get(name, 100):
            raise ValueError(f"Unexpected denominator, duplicate or unfinished benchmark: {name}")
        by_task[name] = row
        if name in ("bamboo", "bamboo4k"):
            grouped = defaultdict(list)
            with (p.parent / "questions-and-answers.jsonl").open() as stream:
                for line in stream:
                    q = json.loads(line)
                    grouped[q["doc"]].append(q["answers"]["mapped"]["score"] - q["answers"]["big"]["score"])
            bamboo_docs.append((row["n"], list(grouped.values())))
    if len(bamboo_docs) != 2:
        raise ValueError("Missing one BAMBOO length split")
    canonical, supplemental = by_task["bamboo"], by_task.pop("bamboo4k")
    scores = {a: (84 * canonical["mean_score"][a] + 16 * supplemental["mean_score"][a]) / 100 for a, _, _ in ARMS}
    rng = np.random.default_rng(20261209)
    boot = np.zeros(10000)
    for count, docs in bamboo_docs:
        ix = rng.integers(0, len(docs), size=(len(boot), len(docs)))
        sums = np.array([sum(d) for d in docs])
        sizes = np.array([len(d) for d in docs])
        boot += count * sums[ix].sum(axis=1) / sizes[ix].sum(axis=1)
    by_task["bamboo"] = dict(
        n=100,
        mean_score=scores,
        metrics=dict(
            mapped=dict(
                candidate_minus_small_pp=100 * (scores["mapped"] - scores["big"]),
                gap_cluster_bootstrap_95_pp=np.percentile(boot, [2.5, 97.5]),
            )
        ),
    )
    if set(by_task) != {n for n, _ in TASKS}:
        raise ValueError("All eleven complete benchmark summaries are required")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "chart100-quality.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "benchmark",
                "n",
                "native_mini",
                "mapped",
                "native_small",
                "passages_only",
                "mapped_minus_native_small_pp",
                "ci95_low_pp",
                "ci95_high_pp",
            ]
        )
        for name, label in TASKS:
            row = by_task[name]
            metric = row["metrics"]["mapped"]
            writer.writerow(
                [
                    label,
                    row["n"],
                    *[row["mean_score"][a] for a, _, _ in ARMS],
                    metric["candidate_minus_small_pp"],
                    *metric["gap_cluster_bootstrap_95_pp"],
                ]
            )
    render_bars(by_task, out / "chart100-quality.png")


def render_bars(by_task, path):
    fig, ax = plt.subplots(figsize=(19, 6.8), facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.15, top=0.80)
    ink, muted = "#393833", "#827f75"
    positions = np.arange(len(TASKS))
    spacing, width = 0.27, 0.235
    series = [
        ("small", "Native Mini", "#9fc9da", "#607e8b"),
        ("mapped", "Mini → Small", "#4c93b2", "#336d85"),
        ("big", "Native Small", "#16567e", "#183e55"),
    ]
    for i, (arm, label, fill, edge) in enumerate(series):
        scores = [by_task[name]["mean_score"][arm] for name, _ in TASKS]
        bars = ax.bar(
            positions + (i - 1) * spacing,
            scores,
            width,
            label=label,
            color=fill,
            edgecolor=edge,
            linewidth=0.9,
            zorder=2,
        )
        labels = [f"{score:.3f}".removesuffix("0").removeprefix("0") for score in scores]
        ax.bar_label(bars, labels, padding=4, color=ink, fontsize=9.8, weight="semibold")

    # Counts of answer options in this frozen panel (ZebraLogic varies by question).
    option_counts = {
        "arc_chat": {4: 100},
        "hellaswag": {4: 100},
        "piqa": {2: 100},
        "zebralogic": {2: 21, 3: 22, 4: 15, 5: 14, 6: 28},
        "quality_chat": {4: 100},
        "contractnli": {3: 100},
        "bamboo": {4: 100},
        "longbench2_chat": {4: 100},
    }
    for i, (name, _) in enumerate(TASKS):
        if name in option_counts:
            counts = option_counts[name]
            chance = sum(n / k for k, n in counts.items()) / sum(counts.values())
            ax.hlines(chance, i - 0.44, i + 0.44, color="#97948b", lw=1.4, zorder=3)

    ax.set(xlim=(-0.52, len(TASKS) - 0.48), ylim=(0, 1.035))
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.1f}" for v in np.linspace(0, 1, 6)])
    ax.set_xticks(positions, [label for _, label in TASKS], fontsize=10.5, weight="semibold", color=ink)
    ax.tick_params(axis="x", length=0, pad=9)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=11, colors=muted)
    for i, (name, _) in enumerate(TASKS):
        ax.text(
            i,
            -0.095,
            f"n={by_task[name]['n']}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            color=muted,
            fontsize=9.5,
        )
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#e9e7e1", linewidth=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#b8b5ac")
    divider = next(i for i, (name, _) in enumerate(TASKS) if name == "quality_chat") - 0.5
    ax.axvline(divider, color="#a7a499", lw=0.9, dashes=(4, 4))
    for x, title in [(ax.get_xlim()[0] + 0.04, "Short context"), (divider + 0.08, "Long context")]:
        ax.text(x, 1.045, title, transform=ax.get_xaxis_transform(), ha="left", fontsize=12, weight="bold", color=ink)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#97948b", linewidth=1.4))
    ax.legend(
        handles,
        [*labels, "Random choice"],
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.205),
        frameon=False,
        borderaxespad=0,
        labelcolor=ink,
        fontsize=12,
        columnspacing=2,
        handlelength=1.5,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fixed-tail", action="store_true", help="Read a finalized 1,100-question full-state result")
    a = p.parse_args()
    if a.fixed_tail:
        result = json.loads((a.root / "summary.json").read_text())
        by_task = {key.removesuffix("@off"): row for key, row in result["benchmarks"].items()}
        if (
            not result["complete"]
            or result["questions"] != 1100
            or result["answers"] != 3300
            or set(by_task) != {name for name, _ in TASKS}
            or any(row["n"] != 100 for row in by_task.values())
        ):
            raise ValueError("Expected 100 completed results per benchmark")
        a.output.mkdir(parents=True, exist_ok=True)
        render_bars(by_task, a.output / "chart100-quality.png")
        render_lengths(a.root, a.output, merged=a.root / "questions-and-answers.jsonl")
    else:
        render(a.root, a.output)
        render_lengths(a.root, a.output)
