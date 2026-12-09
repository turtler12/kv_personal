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
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), width_ratios=[2.0, 1.0])
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.13, top=0.82, wspace=0.35)
    ax, delta = axes
    for j, (arm, title, color) in enumerate(ARMS):
        scores = [by_task[n]["mean_score"][arm] for n, _ in TASKS]
        ax.scatter(scores, [i + (j - 1.5) * 0.14 for i in range(len(TASKS))], s=46, label=title, color=color, zorder=3)
    for i, (name, _) in enumerate(TASKS):
        row = by_task[name]["metrics"]["mapped"]
        center = row["candidate_minus_small_pp"]
        low, high = row["gap_cluster_bootstrap_95_pp"]
        delta.plot([low, high], [i, i], color="#77a390", lw=2.2)
        delta.scatter(center, i, s=48, color="#36845f", zorder=3)
    for panel in axes:
        panel.set_ylim(len(TASKS) - 0.45, -0.55)
        panel.grid(axis="x", alpha=0.2)
        panel.spines[["right", "top", "left"]].set_visible(False)
        panel.tick_params(axis="y", length=0)
    ax.set_yticks(range(len(TASKS)), [label for _, label in TASKS])
    delta.set_yticks([])
    ax.set(xlim=(-0.02, 1.02), xlabel="Official benchmark score")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    delta.axvline(0, color="#838383", ls="--", lw=1)
    delta.set_xlabel("Mapped minus native Small (percentage points)")
    ax.set_title("Quality by benchmark", loc="left")
    delta.set_title("Paired score gap and 95% interval", loc="left")
    fig.suptitle("Inkling 2 Mini → Small  ·  forced cache transfer", x=0.03, ha="left", fontsize=20, weight="bold")
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, loc="upper left", bbox_to_anchor=(0.025, 0.95), frameon=False)
    fig.text(
        0.03,
        0.03,
        "100 questions per benchmark. BAMBOO combines 84 canonical 16K and 16 supplemental 4K questions. Intervals resample source documents.",
        fontsize=10,
    )
    fig.savefig(out / "chart100-quality.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    render(a.root, a.output)
