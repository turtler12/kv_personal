#!/usr/bin/env python3
"""Render the measured Qwen2.5 drift-mitigation smoke result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LABELS = {
    "baseline-eval.json": "Frozen map\nrefresh 128",
    "anchor-eval.json": "Anchor-aware\nsmoke map",
    "rollout-eval.json": "Rollout/value-only\nsmoke map",
    "baseline-win512-eval.json": "Frozen map\nrefresh 512",
    "baseline-win2048-eval.json": "Frozen map\nrefresh 2,048",
}
COLORS = ["#8d949b", "#d95f59", "#e58b45", "#7f8c8d", "#4f8a63"]
BENCHMARK_LABELS = {
    "arc_challenge_abcd": "ARC-Challenge",
    "quality_abcd": "QuALITY",
    "contractnli_abcd": "ContractNLI",
    "longhealth_abcd": "LongHealth",
}
PROFILE_SERIES = (
    ("3B native", "#9aa1a7"),
    ("7B native", "#4c78a8"),
    ("3B→72B transfer\n+ 2,048-token refresh", "#e45756"),
    ("72B native", "#202124"),
)


def transfer_mean(path: Path) -> float:
    rows = json.loads(path.read_text())["rows"]
    scores: list[float] = []
    for row in rows:
        keys = [key for key in row if key.startswith("A->B") and not key.endswith("_ci")]
        if len(keys) != 1:
            raise ValueError(f"expected one transfer score in {path}: {keys}")
        scores.append(float(row[keys[0]]))
    if not scores:
        raise ValueError(f"no scored rows in {path}")
    return sum(scores) / len(scores)


def measured_means(results_dir: Path) -> dict[str, float]:
    return {name: transfer_mean(results_dir / name) for name in LABELS}


def benchmark_profiles(
    results_dir: Path,
    *,
    paired_filename: str = "baseline-win2048-eval.json",
    native7_filename: str = "native7-eval.json",
    expected_examples: int | None = 20,
) -> tuple[dict[str, dict[str, float]], int]:
    """Return exact paired scores for all four model arms and benchmarks."""
    paired = json.loads((results_dir / paired_filename).read_text())
    native7 = json.loads((results_dir / native7_filename).read_text())
    seven_by_benchmark = {row["benchmark"]: float(row["score"]) for row in native7["rows"]}
    profiles: dict[str, dict[str, float]] = {}
    sample_counts: set[int] = set()
    for row in paired["rows"]:
        benchmark = row["benchmark"]
        transfer_keys = [key for key in row if key.startswith("A->B") and not key.endswith("_ci")]
        if len(transfer_keys) != 1:
            raise ValueError(f"expected one transfer score for {benchmark}: {transfer_keys}")
        if benchmark not in seven_by_benchmark:
            raise ValueError(f"native 7B result missing benchmark {benchmark}")
        row_n = int(row["n"])
        native7_n = int(next(item["n"] for item in native7["rows"] if item["benchmark"] == benchmark))
        if row_n != native7_n:
            raise ValueError(f"paired/native 7B sample mismatch for {benchmark}: {row_n} != {native7_n}")
        if expected_examples is not None and row_n != expected_examples:
            raise ValueError(f"expected {expected_examples} paired examples for {benchmark}, got {row_n}")
        sample_counts.add(row_n)
        profiles[benchmark] = {
            "3B native": float(row["A->A"]),
            "7B native": seven_by_benchmark[benchmark],
            "3B→72B transfer\n+ 2,048-token refresh": float(row[transfer_keys[0]]),
            "72B native": float(row["B->B"]),
        }
    if set(profiles) != set(BENCHMARK_LABELS):
        raise ValueError(f"unexpected benchmark set: {sorted(profiles)}")
    if len(sample_counts) != 1:
        raise ValueError(f"inconsistent sample counts: {sorted(sample_counts)}")
    return profiles, sample_counts.pop()


def render_benchmark_profile(
    results_dir: Path,
    output: Path,
    *,
    paired_filename: str = "baseline-win2048-eval.json",
    native7_filename: str = "native7-eval.json",
    expected_examples: int | None = 20,
) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    profiles, sample_count = benchmark_profiles(
        results_dir,
        paired_filename=paired_filename,
        native7_filename=native7_filename,
        expected_examples=expected_examples,
    )
    benchmarks = list(BENCHMARK_LABELS)
    x = np.arange(len(benchmarks))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12.2, 6.3))
    for index, (series, color) in enumerate(PROFILE_SERIES):
        values = [profiles[benchmark][series] for benchmark in benchmarks]
        offset = (index - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=series, color=color,
                      edgecolor="#303030", linewidth=0.55)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + .018, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold" if "transfer" in series else "normal")
    ax.set_xticks(x, [BENCHMARK_LABELS[name] for name in benchmarks])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Qwen2.5 3B→72B: quality by benchmark with 2,048-token refresh", pad=58)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=4)
    fig.text(.99, .018, f"Exact paired smoke set · letters scoring · n={sample_count} per benchmark and model",
             ha="right", va="bottom", fontsize=9, color="#666")
    fig.tight_layout(rect=(0, .04, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    if output.suffix.lower() == ".png":
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"profiles": profiles, "examples_per_benchmark": sample_count, "output": str(output)}


NINE_BENCHMARK_LABELS = {
    "arc_challenge_abcd": "ARC-C",
    "hellaswag_abcd": "HellaSwag",
    "piqa_abcd": "PIQA",
    "zebralogic": "ZebraLogic",
    "quality_abcd": "QuALITY",
    "contractnli_abcd": "ContractNLI",
    "longhealth_abcd": "LongHealth",
    "bamboo_paperqa_16k_abcd": "BAMBOO\nPaperQA",
    "longbench2_28k_abcd": "LongBench v2",
}
NINE_SERIES = (
    ("native_3b", "3B native", "#9aa1a7"),
    ("native_7b", "7B native", "#4c78a8"),
    ("routed_system", "Routed 3B\u219272B system", "#e45756"),
    ("native_72b", "72B native", "#202124"),
)


def render_nine_benchmark(summary_path: Path, output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    summary = json.loads(summary_path.read_text())
    benchmarks = [name for name in summary["protocol"]["benchmarks"]]
    if set(benchmarks) != set(NINE_BENCHMARK_LABELS):
        raise ValueError(f"unexpected nine-benchmark set: {sorted(benchmarks)}")
    x = np.arange(len(benchmarks))
    width = 0.2
    fig, ax = plt.subplots(figsize=(15.5, 6.6))
    for index, (key, label, color) in enumerate(NINE_SERIES):
        values = [summary["benchmarks"][name][key] for name in benchmarks]
        offset = (index - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=f"{label} (mean {summary['means'][key]:.3f})",
                      color=color, edgecolor="#303030", linewidth=0.5)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + .014, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold" if key == "routed_system" else "normal")
    for index, name in enumerate(benchmarks):
        route = summary["benchmarks"][name]["route"]
        ax.text(index, -0.085, "native route" if route == "native-decode" else "transfer route",
                ha="center", va="top", fontsize=8,
                color="#57606a" if route == "native-decode" else "#b4231f", transform=ax.get_xaxis_transform())
    ax.set_xticks(x, [NINE_BENCHMARK_LABELS[name] for name in benchmarks])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy / score")
    ax.set_title("Qwen2.5 3B\u219272B routed transfer system: nine benchmarks, n\u2248100 each", pad=56)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=4)
    fig.text(.99, .015,
             "Routing: contexts <1,024 tokens decode natively on 72B; long contexts use frozen "
             "3B\u219272B transfer with sink splice + 2,048-token refresh \u00b7 letters scoring",
             ha="right", va="bottom", fontsize=8.6, color="#666")
    fig.tight_layout(rect=(0, .05, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    if output.suffix.lower() == ".png":
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"means": summary["means"], "output": str(output)}


def render(results_dir: Path, output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    means = measured_means(results_dir)
    names = list(LABELS)
    values = [means[name] for name in names]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    bars = ax.bar(range(len(names)), values, color=COLORS, edgecolor="#303030", linewidth=.6)
    ax.axhline(.6875, color="#4C78A8", linestyle="--", linewidth=1.2, label="3B native mean (0.6875)")
    ax.axhline(.9125, color="#202124", linestyle=":", linewidth=1.2, label="72B native mean (0.9125)")
    ax.annotate("+0.150 absolute\n+38.7% relative", xy=(4, values[4]), xytext=(3.35, .76),
                arrowprops={"arrowstyle": "->", "color": "#356b48"}, color="#356b48",
                ha="center", va="bottom", fontweight="bold")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + .018, f"{value:.4f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), [LABELS[name] for name in names])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean benchmark score")
    ax.set_title("Qwen2.5 3B→72B drift mitigation: paired smoke screen", pad=52)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
    fig.text(.98, .015, "ARC-Challenge, QuALITY, ContractNLI, LongHealth · n=20 each",
             ha="right", va="bottom", fontsize=8, color="#666")
    fig.tight_layout(rect=(0, .035, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    if output.suffix.lower() == ".png":
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"means": means, "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results") / "drift_mitigation.png")
    parser.add_argument("--benchmark-output", type=Path,
                        default=Path(__file__).with_name("results") / "drift_mitigation_by_benchmark.png")
    parser.add_argument("--paired-file", default="baseline-win2048-eval.json")
    parser.add_argument("--native7-file", default="native7-eval.json")
    parser.add_argument("--expected-examples", type=int, default=20,
                        help="Required examples per benchmark; use 0 to infer from artifacts")
    parser.add_argument("--nine-summary", type=Path, default=None,
                        help="Optional nine-benchmark summary JSON to render")
    parser.add_argument("--nine-output", type=Path,
                        default=Path(__file__).with_name("results") / "nine_benchmark_routed.png")
    args = parser.parse_args()
    report = {
        "summary": render(args.results_dir, args.output),
        "by_benchmark": render_benchmark_profile(
            args.results_dir,
            args.benchmark_output,
            paired_filename=args.paired_file,
            native7_filename=args.native7_file,
            expected_examples=args.expected_examples or None,
        ),
    }
    if args.nine_summary:
        report["nine_benchmark"] = render_nine_benchmark(args.nine_summary, args.nine_output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
