#!/usr/bin/env python3
"""Rebuild publication-friendly figures from recorded GPU API measurements."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"source_native": "#9298a1", "target_native": "#141b22", "mapped": "#317f6b"}
LABELS = {
    "source_native": "8B native",
    "target_native": "32B native",
    "mapped": "8B → 32B transfer",
}
CATEGORY_LABELS = {
    "exact_identifier_copy": "Identifier",
    "service_owner_lookup": "Owner",
    "two_hop_route_to_runbook": "Route → runbook",
    "grounded_capacity_arithmetic": "Capacity addition",
}
LEGACY_DATASET_LABELS = {
    # Frozen v3 benchmark predates explicit dataset_schema provenance.
    "5400c0290bbf727e547c3c8d4a138158034eb3a38dc6bad2c2b5e9b24d80ba71": "V3",
}


def finish(fig, path, caption):
    fig.text(0.06, 0.01, caption, fontsize=8, color="#616975", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=180, facecolor="white")
    fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def dataset_label(provenance):
    schema = provenance.get("dataset_schema")
    if isinstance(schema, str) and schema:
        return schema.rsplit(".", 1)[-1].upper()
    digest = provenance.get("dataset_sha256", "unknown")
    if digest in LEGACY_DATASET_LABELS:
        return LEGACY_DATASET_LABELS[digest]
    return f"dataset {digest[:12]}"


def completed_date(provenance):
    timestamp = provenance.get("completed")
    if not isinstance(timestamp, (int, float)):
        return "recorded run"
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d UTC")


def require_matching_mapper(benchmark_provenance, extension):
    extension_mapper = (extension.get("provenance") or {}).get("mapper_sha256")
    benchmark_mapper = benchmark_provenance.get("mapper_sha256")
    if not extension_mapper or extension_mapper != benchmark_mapper:
        raise ValueError(
            "refusing to combine compositional results from a different mapper"
        )


def category_label(category):
    return CATEGORY_LABELS.get(category, category.replace("_", " ").title())


def run(root, compositional=None, compositional_label=None):
    data = json.loads((root / "benchmark.json").read_text())
    if data.get("status") != "complete":
        raise ValueError(
            f"refusing to publish benchmark with status {data.get('status')!r}"
        )
    s = data["summary"]
    provenance = data.get("provenance") or {}
    run_label = dataset_label(provenance)
    run_date = completed_date(provenance)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.grid": False,
        }
    )
    q = s["quality"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, row in enumerate(q):
        p = row["accuracy"]
        lo, hi = row["confidence_low"], row["confidence_high"]
        if row.get("confidence_method") != "document-cluster bootstrap":
            raise ValueError(
                "quality summary is missing document-cluster confidence intervals"
            )
        ax.bar(i, p * 100, color=COLORS[row["arm"]], width=0.6)
        ax.errorbar(
            i,
            p * 100,
            yerr=[[100 * (p - lo)], [100 * (hi - p)]],
            fmt="none",
            ecolor="#111",
            capsize=5,
        )
        ax.text(
            i,
            min(p * 100 + 5, 106),
            f"{row['passed']}/{row['total']}",
            ha="center",
            fontsize=11,
        )
    ax.set(
        xticks=range(len(q)),
        xticklabels=[LABELS[r["arm"]] for r in q],
        ylim=(0, 112),
        ylabel="Whitespace-normalized exact + EOS (%)",
        xlabel="Inference path",
        title=f"Can the larger model use the transferred document? · {run_label}",
    )
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, alpha=0.18)
    ax.set_axisbelow(True)
    finish(
        fig,
        root / "quality.png",
        f"Source: fresh GPU API benchmark, {run_date}; {run_label}. Synthetic operational documents; deterministic 95% document-cluster bootstrap intervals.\nPrimary accuracy is whitespace-normalized exact match plus EOS; strict raw-text match remains in benchmark.json.",
    )
    if s["categories"]:
        category_order = [
            category
            for category in CATEGORY_LABELS
            if any(row["category"] == category for row in s["categories"])
        ]
        category_order.extend(
            sorted(
                {
                    row["category"]
                    for row in s["categories"]
                    if row["category"] not in category_order
                }
            )
        )
        arms = ["source_native", "target_native", "mapped"]
        lookup = {(row["category"], row["arm"]): row for row in s["categories"]}
        missing = [
            (category, arm)
            for category in category_order
            for arm in arms
            if (category, arm) not in lookup
        ]
        if missing:
            raise ValueError(f"category summary is missing arm rows: {missing}")
        fig, ax = plt.subplots(figsize=(11, 5.2))
        width = 0.24
        centers = list(range(len(category_order)))
        for arm_index, arm in enumerate(arms):
            offsets = [center + (arm_index - 1) * width for center in centers]
            rows = [lookup[(category, arm)] for category in category_order]
            values = [100 * row["accuracy"] for row in rows]
            bars = ax.bar(
                offsets,
                values,
                width=width,
                color=COLORS[arm],
                label=LABELS[arm],
            )
            for bar, row in zip(bars, rows, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    min(bar.get_height() + 2, 103),
                    f"{row['passed']}/{row['total']}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=90 if len(category_order) > 4 else 0,
                )
        ax.set(
            xticks=centers,
            xticklabels=[category_label(category) for category in category_order],
            ylim=(0, 112),
            ylabel="Whitespace-normalized exact + EOS (%)",
            xlabel="Synthetic operational question type",
            title=f"Held-out quality by task · {run_label}",
        )
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.grid(True, alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=3, loc="upper left")
        finish(
            fig,
            root / "category-quality.png",
            f"Source: fresh GPU API benchmark, {run_date}; {run_label}. Bars report recorded per-category accuracy for each inference path.\nLabels are raw correct/total counts; no cross-category or general-quality inference is implied.",
        )
    if s["latency"]:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for arm in ["source_native", "mapped", "target_native"]:
            rows = sorted(
                [r for r in s["latency"] if r["arm"] == arm],
                key=lambda r: r["context_tokens"],
            )
            ax.plot(
                [r["context_tokens"] for r in rows],
                [r["full_first_token_ms"] for r in rows],
                color=COLORS[arm],
                marker="o",
                linewidth=2.4,
                label=LABELS[arm],
            )
        ax.set(
            xlabel="Actual context length (Qwen tokens)",
            ylabel="Median time to first token (ms)",
            title="Full prefill cost: small model + transfer + large-model first token",
        )
        ax.grid(True, alpha=0.16)
        ax.legend(frameon=False)
        accuracy_text = []
        for arm, label in [
            ("source_native", "8B"),
            ("target_native", "32B"),
            ("mapped", "transfer"),
        ]:
            points = sorted(
                [r for r in s["latency"] if r["arm"] == arm],
                key=lambda r: r["context_tokens"],
            )
            accuracy_text.append(
                label + " " + "/".join(f"{r['accuracy'] * 100:g}" for r in points) + "%"
            )
        finish(
            fig,
            root / "latency.png",
            f"Source: H100 API, {run_date}; {run_label}. {provenance['latency_documents']} documents × {provenance['repetitions']} repeats per length; neutral repeated filler; exploratory.\n"
            + "Identifier accuracy, short → long: "
            + "; ".join(accuracy_text)
            + ".\n"
            + "Warmed TTFT includes source prefill, mapping/copy and receiver first token. Loading/HTTP excluded.",
        )
    if s["fanout"]:
        maxlen = max(r["nominal_length"] for r in s["fanout"])
        rows = sorted(
            [r for r in s["fanout"] if r["nominal_length"] == maxlen],
            key=lambda r: r["queries"],
        )
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for field, arm in [("reuse_ms", "mapped"), ("native_ms", "target_native")]:
            ax.plot(
                [r["queries"] for r in rows],
                [r[field] / 1000 for r in rows],
                marker="o",
                color=COLORS[arm],
                linewidth=2.4,
                label=LABELS[arm],
            )
        ax.set(
            xlabel="Questions asked of one immutable document cache (count)",
            ylabel="Total prefill + all responses (seconds)",
            title=f"Cache reuse on both paths · {int(rows[0]['context_tokens']):,}-token document",
        )
        ax.set_xticks([r["queries"] for r in rows])
        ax.grid(True, alpha=0.16)
        ax.legend(frameon=False)
        finish(
            fig,
            root / "fanout.png",
            f"Source: measured sequential fanout, {run_date}; {run_label}. One document with four questions repeated cyclically.\nBoth paths reuse their cache; per-arm accuracy and every decode are retained in benchmark.json. Exploratory trace.",
        )
    extension_path = compositional or (root / "compositional.json")
    skipped_extensions = []
    if extension_path.is_file():
        extension = json.loads(extension_path.read_text())
        if extension.get("status") == "complete":
            same_mapper = True
            try:
                require_matching_mapper(provenance, extension)
            except ValueError as error:
                same_mapper = False
                if compositional is None:
                    skipped_extensions.append(str(error))
            if not same_mapper and compositional is None:
                extension = None
            if extension is not None and not same_mapper and not compositional_label:
                raise ValueError(
                    "--compositional-label is required when plotting a probe from a different mapper"
                )
        if extension and extension.get("status") == "complete":
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
            for ax, category, title in zip(
                axes,
                ["multi_service_capacity_sum", "largest_total_capacity_owner"],
                ["Sum across services", "Owner of largest service"],
                strict=True,
            ):
                metrics = {
                    r["arm"]: r
                    for r in extension["summary"]["categories"]
                    if r["category"] == category
                }
                for index, arm in enumerate(
                    ["source_native", "target_native", "mapped"]
                ):
                    row = metrics[arm]
                    ax.bar(index, row["accuracy"] * 100, color=COLORS[arm], width=0.6)
                    ax.text(
                        index,
                        row["accuracy"] * 100 + 4,
                        f"{row['passed']}/{row['total']}",
                        ha="center",
                    )
                ax.set(
                    xticks=[0, 1, 2],
                    xticklabels=["8B", "32B", "8B → 32B"],
                    title=title,
                    ylim=(0, 105),
                )
                ax.yaxis.grid(True, alpha=0.18)
                ax.set_axisbelow(True)
            axes[0].set_ylabel("Whitespace-normalized exact + EOS (%)")
            fig.suptitle("Unseen question types remain a limitation", fontweight="bold")
            if same_mapper:
                output_name = "compositional.png"
                provenance_caption = (
                    f"the same frozen mapper as this {run_label} benchmark"
                )
            else:
                safe_label = re.sub(
                    r"[^a-z0-9]+", "-", compositional_label.lower()
                ).strip("-")
                if not safe_label:
                    raise ValueError(
                        "--compositional-label must contain letters or digits"
                    )
                output_name = f"compositional-{safe_label}.png"
                provenance_caption = f"the separately labeled {compositional_label} mapper; it is not part of this {run_label} benchmark"
            finish(
                fig,
                root / output_name,
                f"Fresh {extension['provenance']['documents']}-document probe using {provenance_caption}. The mapper was never trained on these question types. Closed-thinking greedy output.\nDifferent questions/documents from the main suite. Low scores include answer-format failures; all raw outputs are retained in {extension_path.name}.",
            )
    print(
        json.dumps(
            {
                "figures": [p.name for p in root.glob("*.png")],
                "skipped_extensions": skipped_extensions,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--compositional", type=Path)
    p.add_argument("--compositional-label")
    args = p.parse_args()
    run(args.results, args.compositional, args.compositional_label)
