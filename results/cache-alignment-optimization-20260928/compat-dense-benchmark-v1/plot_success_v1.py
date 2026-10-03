#!/usr/bin/env python3
"""Render the independently verified compatibility benchmark summary."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any


HERE = Path(__file__).resolve().parent
RUN = HERE / "mps-v1"
RAW = RUN / "raw-rows.jsonl"
SCORE = RUN / "score.json"
REVIEW = HERE / "independent-review-mps-v1.json"
PNG = HERE / "optimization-results-v1.png"
SVG = HERE / "optimization-results-v1.svg"

DENSE_COLD = "dense-construction-dense-gemm-sequential-cold"
OPTIMIZED_COLD = "sparse-construction-dense-gemm-overlap-cold"
SPEED_BUCKETS = (256, 512, 1024)
ACCURACY_BUCKETS = (90, 256, 512, 1024)
EXPECTED_MEDIANS = {
    256: 0.9227493996532645,
    512: 0.9423271190342764,
    1024: 0.7809060671339775,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected an object: {path}")
    return value


def load_rows() -> list[dict[str, Any]]:
    rows = []
    with RAW.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"raw row {line_number} is not an object")
            rows.append(value)
    return rows


def derive() -> tuple[
    dict[int, list[float]],
    dict[str, dict[int, tuple[int, int]]],
    dict[str, Any],
]:
    rows = load_rows()
    score = read_json(SCORE)
    review = read_json(REVIEW)
    if (
        review.get("independent_review") is not True
        or review.get("evaluation_valid") is not True
        or review.get("compatibility_accepted") is not True
        or review.get("quality_certified") is not False
        or review.get("latency_certified") is not False
    ):
        raise ValueError("independent review does not accept the bounded result")
    outputs = review.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("review output bindings missing")
    if outputs.get("raw-rows.jsonl") != file_sha256(RAW):
        raise ValueError("raw rows differ from independent review")
    if outputs.get("score.json") != file_sha256(SCORE):
        raise ValueError("score differs from independent review")
    if len(rows) != review["execution"]["rows"] or len(rows) != 10_240:
        raise ValueError("raw row inventory changed")

    indexed = {
        (str(row["case_id"]), str(row["control"]), str(row["arm"])): row
        for row in rows
    }
    if len(indexed) != len(rows):
        raise ValueError("raw row keys are not unique")

    ratios: dict[int, list[float]] = {}
    for bucket in SPEED_BUCKETS:
        current = []
        for row in rows:
            if (
                row["bucket"] == bucket
                and row["control"] == "mapped"
                and row["arm"] == OPTIMIZED_COLD
            ):
                dense = indexed[(row["case_id"], "mapped", DENSE_COLD)]
                current.append(float(row["pipeline_ms"]) / float(dense["pipeline_ms"]))
        if len(current) != 16:
            raise ValueError(f"speed pair count changed for {bucket}")
        median = statistics.median(current)
        if median != EXPECTED_MEDIANS[bucket]:
            raise ValueError(f"speed median changed for {bucket}: {median}")
        if score["speed"][str(bucket)]["median_paired_ratio"] != median:
            raise ValueError(f"saved score speed mismatch for {bucket}")
        if review["speed"][str(bucket)]["median_paired_ratio"] != median:
            raise ValueError(f"independent speed mismatch for {bucket}")
        if score["speed"][str(bucket)]["passed"] is not True or median >= 0.95:
            raise ValueError(f"frozen 5% latency gate failed for {bucket}")
        ratios[bucket] = current

    accuracy: dict[str, dict[int, tuple[int, int]]] = {
        "native": {},
        "mapped": {},
    }
    for control in accuracy:
        for bucket in ACCURACY_BUCKETS:
            selected = [
                row
                for row in rows
                if row["bucket"] == bucket
                and row["control"] == control
                and row["arm"] == OPTIMIZED_COLD
            ]
            if len(selected) != 16:
                raise ValueError(f"accuracy row count changed for {control}/{bucket}")
            correct = sum(row["normalized"] == row["gold"] for row in selected)
            accuracy[control][bucket] = (correct, len(selected))
    expected_accuracy = {
        "native": {bucket: (16, 16) for bucket in ACCURACY_BUCKETS},
        "mapped": {90: (16, 16), 256: (11, 16), 512: (11, 16), 1024: (11, 16)},
    }
    if accuracy != expected_accuracy:
        raise ValueError(f"answer accuracy changed: {accuracy}")
    history = review["historical_baselines_preserved"]
    if (
        history["short_native_correct"] != "192/192"
        or history["short_mapped_correct"] != "187/192"
        or history["length_90_mapped"] != "16/16"
        or history["length_256_512_1024_mapped_each"] != "11/16"
        or history["long_qualified"] is not False
    ):
        raise ValueError("historical accuracy summary changed")

    independent = review["independent_validation"]
    if (
        independent["optimized_vs_dense_full_logit_comparisons"] != 8192
        or independent["maximum_first_logit_abs"] != 0.0
        or independent["maximum_kl_dense_to_optimized"] != 0.0
        or score["compatibility_preservation_passed"] is not True
        or score["frozen_range_latency_gates_passed"] is not True
    ):
        raise ValueError("exact compatibility evidence changed")
    return ratios, accuracy, review


def render() -> None:
    ratios, accuracy, _review = derive()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "compat-dense-matplotlib")
    )
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "compat-dense-benchmark-v1",
        }
    )
    colors = {256: "#3A7CA5", 512: "#7353BA", 1024: "#D1495B"}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5), constrained_layout=False)

    left = axes[0]
    for position, bucket in enumerate(SPEED_BUCKETS, start=1):
        values = ratios[bucket]
        jitter = [position + (index - 7.5) * 0.018 for index in range(16)]
        left.scatter(
            jitter,
            values,
            s=25,
            color=colors[bucket],
            alpha=0.67,
            edgecolors="white",
            linewidths=0.35,
            zorder=2,
        )
        median = statistics.median(values)
        left.scatter(
            [position],
            [median],
            marker="D",
            s=66,
            color="#111827",
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
        )
        left.text(
            position,
            median - 0.075,
            f"median {median:.3f}",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
        )
    left.axhline(0.95, color="#C0392B", linestyle="--", linewidth=1.4, label="5% gate (0.95)")
    left.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.0, label="dense cold parity")
    left.set_xticks([1, 2, 3], [str(value) for value in SPEED_BUCKETS])
    left.set_ylim(0.35, 1.55)
    left.set_xlabel("Frozen prefix-length bucket")
    left.set_ylabel("Paired first-logit latency ratio\noptimized overlap cold / dense cold")
    left.set_title("A  Cold overlap clears the frozen latency gate", loc="left")
    left.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.65)
    left.legend(loc="upper left", frameon=False, fontsize=8.5)
    left.text(3.28, 0.42, "lower is faster ↓", ha="right", color="#374151", fontsize=8.5)

    right = axes[1]
    x = list(range(len(ACCURACY_BUCKETS)))
    width = 0.35
    native = [accuracy["native"][bucket][0] for bucket in ACCURACY_BUCKETS]
    mapped = [accuracy["mapped"][bucket][0] for bucket in ACCURACY_BUCKETS]
    native_bars = right.bar(
        [value - width / 2 for value in x],
        native,
        width,
        label="native",
        color="#486A8C",
    )
    mapped_bars = right.bar(
        [value + width / 2 for value in x],
        mapped,
        width,
        label="optimized mapped",
        color="#E07A5F",
    )
    right.bar_label(native_bars, labels=[f"{value}/16" for value in native], padding=2, fontsize=8.5)
    right.bar_label(mapped_bars, labels=[f"{value}/16" for value in mapped], padding=2, fontsize=8.5)
    right.set_xticks(x, [str(value) for value in ACCURACY_BUCKETS])
    right.set_ylim(0, 18.2)
    right.set_yticks([0, 4, 8, 12, 16])
    right.set_xlabel("Prefix-length bucket")
    right.set_ylabel("Correct answers (of 16)")
    right.set_title("B  Mapping accuracy is preserved, not recovered", loc="left")
    right.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.65)
    right.legend(loc="lower left", frameon=False, fontsize=8.5)
    right.text(
        0.98,
        0.14,
        "Short held-out: mapped 187/192\nnative 192/192",
        transform=right.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#374151",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F3F4F6", "edgecolor": "#D1D5DB"},
    )

    fig.suptitle(
        "Sparse construction + dense GEMM: exact compatibility on the frozen MPS benchmark",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    caption = (
        "Verified local MPS, same frozen checkpoint, resident-model first-logit timing; no network or model loading in the timed region.  "
        "All 8,192 optimized comparisons were bitwise identical to dense (max |Δlogit| = 0; KL = 0).  "
        "Optimization preserves the prior answer profile but does not recover long-context mapping (11/16 at 256–1024; 0/48 mesh paths qualified)."
    )
    fig.text(0.055, 0.018, caption, ha="left", va="bottom", fontsize=8.5, color="#374151", wrap=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.22, wspace=0.27)
    fig.savefig(PNG, dpi=220, facecolor="white", metadata={"Software": "matplotlib"})
    fig.savefig(SVG, facecolor="white", metadata={"Creator": "matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    render()
