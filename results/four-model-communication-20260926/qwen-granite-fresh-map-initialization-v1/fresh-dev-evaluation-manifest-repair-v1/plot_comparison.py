"""Plot an independently accepted fresh-map DEV64 comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
BUCKETS = ("approximately-256", "approximately-512")
CONTROL = "fresh_normalized_depth_endpoint_00960"
DIRECT = "fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960"
CLASSIFICATIONS = {
    "FRESH_INITIALIZATION_DIRECT_MAP_RELATIVE_EVIDENCE_SUPPORTED",
    "FRESH_INITIALIZATION_DIRECT_MAP_HARMFUL_TRADEOFF",
    "FRESH_INITIALIZATION_DIRECT_MAP_NOT_SUPPORTED",
}
REVIEW_KEYS = {
    "schema",
    "verdict",
    "approved",
    "reviewed_by",
    "comparison",
    "evaluation_acceptance",
    "classification",
    "evaluation_rows",
    "exact_recomputation_matched",
    *FLAGS,
}
ACCEPTANCE_KEYS = {
    "schema",
    "verdict",
    "approved",
    "reviewed_by",
    "config",
    "collector",
    "raw_response",
    "physical_closure",
    "result",
    "counts",
    *FLAGS,
}
ACCEPTANCE_COUNTS = {
    "cases": 64,
    "evaluation_rows": 128,
    "resource_rows": 199,
    "metadata_files": 30,
    "source_files_statted": 64,
    "checkpoint_files_statted": 2,
    "tensor_files_transferred": 0,
    "tensor_files_hashed": 0,
    "native_tensor_files": 0,
}


def _read(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain an object")
    return raw, value


def _same(record: Any, raw: bytes) -> bool:
    return (
        isinstance(record, Mapping)
        and record.get("bytes") == len(raw)
        and record.get("sha256") == hashlib.sha256(raw).hexdigest()
    )


def _binding(record: Any) -> bool:
    return (
        isinstance(record, Mapping)
        and set(record) == {"path", "bytes", "sha256"}
        and isinstance(record.get("path"), str)
        and Path(record["path"]).is_absolute()
        and type(record.get("bytes")) is int
        and record["bytes"] >= 0
        and isinstance(record.get("sha256"), str)
        and len(record["sha256"]) == 64
        and all(character in "0123456789abcdef" for character in record["sha256"])
    )


def accepted_comparison(
    comparison_path: Path, review_path: Path, acceptance_path: Path
) -> dict[str, Any]:
    comparison_raw, comparison = _read(comparison_path)
    review_raw, review = _read(review_path)
    acceptance_raw, acceptance = _read(acceptance_path)
    del review_raw
    if (
        comparison.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-comparison/v1"
        or comparison.get("classification") not in CLASSIFICATIONS
        or comparison.get("baseline") != CONTROL
        or comparison.get("candidate") != DIRECT
        or comparison.get("evaluation_rows") != 128
        or comparison.get("baseline_cumulative_updates") != 960
        or comparison.get("candidate_cumulative_updates") != 960
        or comparison.get("new_training_arms") != 2
        or any(comparison.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("fresh-map comparison contract changed")
    if (
        set(review) != REVIEW_KEYS
        or review.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-comparison-independent-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_FRESH_MAP_INITIALIZATION_COMPARISON"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or not _same(review.get("comparison"), comparison_raw)
        or not _same(review.get("evaluation_acceptance"), acceptance_raw)
        or review.get("classification") != comparison.get("classification")
        or review.get("evaluation_rows") != 128
        or review.get("exact_recomputation_matched") is not True
        or any(review.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("independently accepted comparison binding changed")
    if (
        set(acceptance) != ACCEPTANCE_KEYS
        or acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_FRESH_DEV_EVALUATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("reviewed_by") != "/root/local_probe_review"
        or any(
            not _binding(acceptance.get(name))
            for name in (
                "config",
                "collector",
                "raw_response",
                "physical_closure",
                "result",
            )
        )
        or acceptance.get("counts") != ACCEPTANCE_COUNTS
        or any(acceptance.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("evaluation acceptance changed")
    for bucket in BUCKETS:
        value = comparison.get("buckets", {}).get(bucket)
        candidates = value.get("candidates") if isinstance(value, Mapping) else None
        if (
            not isinstance(candidates, Mapping)
            or set(candidates) != {CONTROL, DIRECT}
            or value.get("paired_cases") != 32
        ):
            raise ValueError("paired bucket inventory changed")
        for candidate in (CONTROL, DIRECT):
            row = candidates[candidate]
            kl = row.get("mean_mapped_native_kl")
            nll = row.get("mean_mapped_nll_delta")
            if (
                row.get("cases") != 32
                or row.get("native_parity_passes") != 32
                or any(
                    isinstance(metric, bool)
                    or not isinstance(metric, (int, float))
                    or not math.isfinite(metric)
                    for metric in (kl, nll)
                )
                or (
                    isinstance(kl, (int, float)) and not isinstance(kl, bool) and kl < 0
                )
            ):
                raise ValueError("comparison metric contract changed")
    return comparison


def make_figure(comparison: Mapping[str, Any]) -> Any:
    labels = ("~256", "~512")
    candidates = (CONTROL, DIRECT)
    candidate_labels = ("Fresh normalized-depth", "Fresh fixed direct map")
    colors = ("#2368A2", "#C44E52")
    x = np.arange(len(BUCKETS))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 5.2))
    for axis, metric, title, ylabel in zip(
        axes,
        ("mean_mapped_native_kl", "mean_mapped_nll_delta"),
        ("Distribution mismatch", "Continuation loss above native"),
        ("Mean mapped-native KL (nats)", "Mean native-relative NLL gap (nats/token)"),
        strict=True,
    ):
        all_values: list[float] = []
        for candidate, display, color, offset in zip(
            candidates, candidate_labels, colors, (-0.18, 0.18), strict=True
        ):
            values = [
                comparison["buckets"][bucket]["candidates"][candidate][metric]
                for bucket in BUCKETS
            ]
            all_values.extend(float(value) for value in values)
            bars = axis.bar(
                x + offset, values, width=0.32, color=color, label=display, zorder=3
            )
            axis.bar_label(
                bars,
                labels=[f"{value:.4f}" for value in values],
                padding=4,
                fontsize=10,
            )
        axis.axhline(
            0.02,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            label="Descriptive reference: 0.02",
        )
        axis.set_xticks(x, labels)
        axis.set_xlabel("Prefix token bucket")
        axis.set_ylabel(ylabel)
        axis.set_title(title, fontweight="bold", pad=12)
        upper = max(0.02, *all_values)
        if metric == "mean_mapped_native_kl":
            axis.set_ylim(0, upper * 1.2)
        else:
            lower = min(-0.01, min(all_values) * 1.2)
            axis.axhline(0, color="#222222", linewidth=0.9)
            axis.set_ylim(lower, upper * 1.2)
        axis.grid(axis="y", alpha=0.16)
        axis.set_axisbelow(True)
    figure.suptitle(
        "Qwen3 → Granite: fresh mapping comparison after matched 960-update training",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    figure.text(
        0.5,
        0.035,
        "GH200 • 64 fresh WikiText DEV cases • 32/bucket × 64 scored tokens • "
        "token-distribution diagnostics, not answer accuracy or latency • "
        f"qualification_allowed={str(comparison['qualification_allowed']).lower()} • "
        f"classification={comparison['classification']}",
        ha="center",
        fontsize=8.7,
        color="#555555",
    )
    figure.subplots_adjust(top=0.79, bottom=0.25, left=0.09, right=0.98, wspace=0.31)
    return figure


def plot(comparison: Mapping[str, Any], outputs: Sequence[Path]) -> None:
    figure = make_figure(comparison)
    for output in outputs:
        if output.exists():
            raise FileExistsError(output)
        figure.savefig(output, dpi=180, facecolor="white")
        print(output)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, default=ROOT / "comparison-v1.json")
    parser.add_argument(
        "--review", type=Path, default=ROOT / "comparison-independent-review-v1.json"
    )
    parser.add_argument(
        "--acceptance",
        type=Path,
        default=ROOT / "evaluation-independent-acceptance-v1.json",
    )
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "comparison-v1")
    args = parser.parse_args()
    comparison = accepted_comparison(args.comparison, args.review, args.acceptance)
    plot(
        comparison,
        (
            args.output_prefix.with_suffix(".png"),
            args.output_prefix.with_suffix(".pdf"),
        ),
    )


if __name__ == "__main__":
    main()
