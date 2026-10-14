"""Recompute a completed improvement round and render its scientific results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import benchmark_qa as qa

LABELS = {"base": "Unchanged transfer", "anchor32": "32-token anchor",
          "anchor128": "128-token anchor", "replay64": "64-token replay",
          "replay256": "256-token replay", "anchor32_replay64": "32-token anchor + 64-token replay"}


def stratified_ci(groups, left, right, seed=17, repetitions=10000):
    rng = random.Random(seed)
    values = []
    for _ in range(repetitions):
        means = []
        for rows in groups:
            differences = [r["scores"][left] - r["scores"][right] for r in rows]
            means.append(sum(rng.choice(differences) for _ in differences) / len(differences))
        values.append(100 * sum(means) / len(means))
    return [qa._percentile(values, .025), qa._percentile(values, .975)]


def summarize_quality(confirm, dev, cases_path):
    report = json.loads((confirm / "report.json").read_text())
    selection = json.loads((dev / "selection.json").read_text())
    if not report["complete"]:
        raise ValueError("quality round incomplete")
    selected = selection["selected"]
    selection_hash = qa.file_metadata(dev / "selection.json")["sha256"]
    if (report["selected"] != selected
            or report["binding"]["selection"]["sha256"] != selection_hash):
        raise ValueError("development and confirmation selections differ")
    if qa.file_metadata(dev / "report.json")["sha256"] != selection["development_report"]["sha256"]:
        raise ValueError("development report hash mismatch")
    if qa.file_metadata(cases_path)["sha256"] != report["binding"]["cases"]["sha256"]:
        raise ValueError("frozen confirmation case hash mismatch")
    cases = {r["id"]: r for r in qa.read_jsonl(cases_path)}
    rows = qa.read_jsonl(confirm / "predictions.jsonl")
    if len(rows) != report["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate confirmation rows")
    if set(cases) != {r["id"] for r in rows}:
        raise ValueError("confirmation IDs differ from frozen cases")
    for row in rows:
        if any(row[key] != cases[row["id"]][key] for key in ("case_sha256", "answers", "dataset", "group")):
            raise ValueError("prediction identity or references differ from frozen case")
        for arm, text in row["outputs"].items():
            if qa.max_reference_f1(text, row["answers"]) != row["scores"][arm]:
                raise ValueError("raw answer rescoring differs")
    groups = [[r for r in rows if r["dataset"] == task] for task in qa.DATASETS]
    if any(len({r["group"] for r in group}) != len(group) for group in groups):
        raise ValueError("multiple questions/group require cluster bootstrap")
    macro = report["macro_f1"]
    for arm in macro:
        measured = []
        for task, group in zip(qa.DATASETS, groups, strict=True):
            value = 100 * sum(r["scores"][arm] for r in group) / len(group)
            if abs(value - report["by_dataset"][task]["f1"][arm]) > 1e-10:
                raise ValueError("reported task F1 does not reproduce from raw answers")
            measured.append(value)
        if abs(sum(measured) / len(measured) - macro[arm]) > 1e-10:
            raise ValueError("reported macro F1 does not reproduce from raw answers")
    summary = {"selected": selected, "selected_label": LABELS[selected],
               "backend": report["binding"]["backend"],
               "checkpoint_sha256": report["binding"]["checkpoint"]["sha256"],
               "selection_sha256": selection_hash,
               "cases_sha256": report["binding"]["cases"]["sha256"],
               "source_sha256": report["binding"]["source"],
               "confirmation_count": len(rows), "macro_f1": macro,
               "by_dataset": report["by_dataset"],
               "delta_vs_base": macro[selected] - macro["base"],
               "delta_vs_native": macro[selected] - macro["native"],
               "delta_vs_base_ci": stratified_ci(groups, selected, "base"),
               "delta_vs_native_ci": stratified_ci(groups, selected, "native"),
               "bootstrap": "10,000 paired resamples within each task; equal task weighting; one Qasper article per case",
               "raw_scores_recomputed": True}
    return summary


def summarize(root, version, cases_path, timing_version=None, backend_confirmation=None):
    dev = root / f"development-{version}"
    summary = summarize_quality(root / f"confirmation-{version}", dev, cases_path)
    timing = json.loads((root / f"latency-{timing_version or version}" / "timing.json").read_text())
    if not timing["complete"]:
        raise ValueError("timing round incomplete")
    if (timing["selected"] != summary["selected"]
            or timing["selection"]["sha256"] != summary["selection_sha256"]
            or timing["checkpoint"]["sha256"] != summary["checkpoint_sha256"]):
        raise ValueError("quality and timing identities differ")
    if backend_confirmation is not None:
        backend = summarize_quality(backend_confirmation, dev, cases_path)
        if backend["backend"] != "flash_attention_2":
            raise ValueError("backend confirmation must use FlashAttention-2")
        for key in ("checkpoint_sha256", "selection_sha256", "cases_sha256"):
            if summary[key] != backend[key]:
                raise ValueError(f"backend confirmation identity differs: {key}")
        summary["backend_confirmation"] = backend
    summary["latency"] = []
    for item in timing["lengths"]:
        medians = item["medians"]
        values = {name: m["total_ms"] for name, m in medians.items()}
        summary["latency"].append({"context_tokens": item["context_tokens"], "median_ms": values,
            "selected_speedup_vs_native": values["native"] / values["selected"],
            "selected_latency_reduction_vs_original_pct": 100 * (1 - values["selected"] / values["original_transfer"]),
            "fresh_selected_speedup_vs_native": values["native"] / values["fresh_selected"],
            "optimized_base_exact_cache_and_logits": item["control"]["exact_cache"] and item["control"]["exact_logits"],
            "native_control_passed": item["native_control"]["passed"],
            "selected_receiver_peak_gib": max(r["peak_allocated_bytes"]["cuda:1"] for r in item["runs"]["selected"]) / 1024**3})
    qa._atomic_json(root / "metrics.json", summary)
    return summary


def plot(root, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.2]})
    selected = result["selected"]
    colors = {"native": "#8693a5", "base": "#4472c4", selected: "#c56a18"}
    comparisons = [("SDPA (primary)", result)]
    if "backend_confirmation" in result:
        comparisons.append(("FlashAttention-2", result["backend_confirmation"]))
    x = np.arange(len(comparisons))
    arms = list(dict.fromkeys(["native", "base", selected]))
    width = .23
    for i, arm in enumerate(arms):
        values = [item["macro_f1"][arm] for _label, item in comparisons]
        labels = {"native": "Native receiver", "base": "Unchanged transfer", selected: result["selected_label"]}
        bars = axes[0].bar(x + (i - (len(arms) - 1) / 2) * width, values, width,
                           label=labels[arm], color=colors[arm])
        axes[0].bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    axes[0].set_xticks(x, [label for label, _item in comparisons])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Macro answer F1 (0–100; higher is better)")
    axes[0].set_title("Accuracy on 128 held-out questions")
    axes[0].set_xlabel("Attention backend")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    lengths = [r["context_tokens"] / 1024 for r in result["latency"]]
    for name, label, color, style in [
        ("original_transfer", "Original transfer", "#4472c4", "o--"),
        ("optimized_base", "Optimized transfer, no repair", "#298570", "s-"),
        ("selected", result["selected_label"], "#c56a18", "o-")]:
        values = [r["median_ms"][name] for r in result["latency"]]
        axes[1].plot(lengths, values, style, label=label, color=color, linewidth=2)
        for at, value in zip(lengths, values, strict=True):
            if name == "selected":
                axes[1].annotate(f"{value:.0f}", (at, value), xytext=(0, 8), textcoords="offset points", ha="center")
    axes[1].set_xticks(lengths, ["4K", "16K", "32K"])
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("Receiver context length (tokens)")
    axes[1].set_ylabel("Handoff to first logits (ms; lower is better)")
    axes[1].set_title("Existing source cache · batch 2 · 2× H100")
    axes[1].legend(frameon=False, loc="upper left", fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Qwen3-4B → Ministral-3-14B: accuracy and latency improvement round", y=.98)
    intervals = "; ".join(f"{label}: {item['delta_vs_base']:+.2f} [{item['delta_vs_base_ci'][0]:+.2f}, {item['delta_vs_base_ci'][1]:+.2f}]"
                          for label, item in comparisons)
    fig.text(.02, .025, "F1 gain vs unchanged transfer, paired 95% CI: " + intervals + ".\n"
             "Quality: same 64 Qasper + 64 HotpotQA cases in both backends; selected on 64 other questions; sampling seed 17.\n"
             "Timing: FlashAttention-2, median of 3, matched warm-ups; fresh-source cost reported separately. Quality and timing use different inputs.", fontsize=9)
    fig.tight_layout(rect=(0, .16, 1, .94))
    fig.savefig(root / "round1-results.png", dpi=180)
    fig.savefig(root / "round1-results.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--version", default="v002")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--timing-version")
    parser.add_argument("--backend-confirmation", type=Path)
    args = parser.parse_args()
    results = summarize(args.root, args.version, args.cases, args.timing_version, args.backend_confirmation)
    plot(args.root, results)
    print(json.dumps(results, indent=2))
