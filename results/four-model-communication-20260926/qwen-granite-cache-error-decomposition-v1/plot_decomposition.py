from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "summary-v1.json"
PNG = HERE / "decomposition-v1.png"
PDF = HERE / "decomposition-v1.pdf"
SOURCE_SHA256 = "50dce2b44aaf169bd534839eaf5aeb3162fe23f846b748f5e5e791aa9b33f50e"
ENDPOINTS = (
    "pure_kl_control_endpoint_03456",
    "direct_map_endpoint_03456",
)
BUCKETS = ("approximately-256", "approximately-512")
COMPONENTS = ("key", "value")
LABELS = {
    ENDPOINTS[0]: "Pure-KL control endpoint",
    ENDPOINTS[1]: "Direct-map endpoint",
}
COLORS = {ENDPOINTS[0]: "#0072B2", ENDPOINTS[1]: "#D55E00"}
MARKERS = {ENDPOINTS[0]: "o", ENDPOINTS[1]: "s"}


def _load_summary() -> dict[str, Any]:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("summary-v1.json SHA-256 changed")
    value = json.loads(raw)
    if (
        value.get("schema") != "qwen-granite-cache-error-decomposition-summary/v1"
        or value.get("candidate_order") != list(ENDPOINTS)
        or value.get("cases") != 64
        or value.get("metric_rows") != 10_240
        or value.get("ranking_performed") is not False
        or value.get("quality_claim_allowed") is not False
        or set(value.get("buckets", {})) != set(BUCKETS)
    ):
        raise ValueError("summary-v1.json contract changed")
    expected = [(layer, component) for layer in range(40) for component in COMPONENTS]
    for bucket in BUCKETS:
        rows = value["buckets"][bucket]
        if (
            len(rows) != 80
            or [(row.get("layer"), row.get("component")) for row in rows] != expected
        ):
            raise ValueError("summary layer/component inventory changed")
        for row in rows:
            if row.get("paired_cases") != 32 or set(row.get("endpoints", {})) != set(
                ENDPOINTS
            ):
                raise ValueError("summary endpoint inventory changed")
            for endpoint in ENDPOINTS:
                metric = row["endpoints"][endpoint].get("mean_normalized_error")
                if (
                    type(metric) not in (int, float)
                    or not math.isfinite(metric)
                    or metric <= 0
                ):
                    raise ValueError("summary normalized error changed")
    return value


def render() -> None:
    summary = _load_summary()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 240,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), sharex=True, sharey=True)
    layers = list(range(40))
    for column, bucket in enumerate(BUCKETS):
        indexed = {
            (row["layer"], row["component"]): row for row in summary["buckets"][bucket]
        }
        for row_index, component in enumerate(COMPONENTS):
            axis = axes[row_index, column]
            for endpoint in ENDPOINTS:
                values = [
                    indexed[(layer, component)]["endpoints"][endpoint][
                        "mean_normalized_error"
                    ]
                    for layer in layers
                ]
                axis.plot(
                    layers,
                    values,
                    color=COLORS[endpoint],
                    label=LABELS[endpoint],
                    linewidth=1.7,
                    marker=MARKERS[endpoint],
                    markersize=3.2,
                    markevery=2,
                )
            axis.set_yscale("log")
            axis.grid(True, which="both", color="#d9d9d9", linewidth=0.55, alpha=0.8)
            axis.set_title(
                f"{component.title()} cache · {bucket.replace('approximately-', '≈')} prefix tokens"
            )
            axis.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 39])
            axis.set_xlim(-0.5, 39.5)
            if row_index == 1:
                axis.set_xlabel("Granite target layer")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.925),
    )
    figure.suptitle(
        "Pre-RoPE cache reconstruction error across all 40 target layers",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.947,
        "Lower is better · 64 already-exposed cases · 32 cases per fixed prefix bucket",
        ha="center",
        fontsize=10,
    )
    figure.text(
        0.5,
        0.015,
        "Diagnostic only: no accuracy or qualification claim. Endpoints differ in trained weights and layer map; differences are not causal attribution.\n"
        "Source: summary-v1.json · SHA-256 50dce2b4…9b33f50e",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )
    figure.supylabel("Mean normalized error (SSE / SST, log scale)", x=0.012)
    figure.tight_layout(rect=(0.045, 0.075, 0.985, 0.90), h_pad=1.8, w_pad=1.5)
    metadata = {
        "Title": "Qwen-to-Granite pre-RoPE cache error decomposition",
        "Subject": f"Source summary-v1.json SHA-256 {SOURCE_SHA256}",
        "Creator": "plot_decomposition.py",
    }
    figure.savefig(PNG, bbox_inches="tight", metadata=metadata)
    figure.savefig(
        PDF, bbox_inches="tight", metadata={**metadata, "CreationDate": None}
    )
    plt.close(figure)


if __name__ == "__main__":
    render()
