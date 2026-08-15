#!/usr/bin/env python3
"""Render a provenance-backed overview for one sibling KV-transfer direction."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


DIRECT = "#577590"
MAPPED = "#277da1"
KEY = "#43aa8b"
VALUE = "#f8961e"
FAIL = "#f94144"
MUTED = "#90a4ae"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def label_from_slug(value: str) -> str:
    return " ".join(part.capitalize() for part in value.split("-"))


def extract_metrics(run_dir: Path, direction: str) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    layer_scores_path = (
        run_dir / "artifacts" / direction / "fit" / "layer_scores.json"
    )
    strict_gate_path = (
        run_dir / "artifacts" / direction / "diagnostics" / "strict-kl32-gate.json"
    )
    summary = read_json(summary_path)
    strict_gate_artifact = read_json(strict_gate_path)
    arm = summary["arms"][direction]
    exact_layers = sorted(
        (
            record
            for record in read_json(layer_scores_path)
            if record["source_layer"] == record["target_layer"]
        ),
        key=lambda record: record["target_layer"],
    )
    if len(exact_layers) != arm["fit"]["target_layer_count"]:
        raise ValueError(
            "Expected one exact-layer score per target layer, found "
            f"{len(exact_layers)}"
        )

    gate = arm["strict_kl32_gate"]
    direct_kl = gate["direct_kl32_mean"]
    exact_key_r2 = np.asarray([record["key_r2"] for record in exact_layers])
    exact_value_r2 = np.asarray([record["value_r2"] for record in exact_layers])
    if gate["mode"] == "absolute_mapped_kl32":
        required_mapped_kl = gate["guard_kl32"]
    else:
        required_mapped_kl = direct_kl * (1.0 - gate["recovery_threshold"])
    result = {
        "schema_version": "sibling-direction-figure/v1",
        "direction": direction,
        "source_model_label": label_from_slug(direction.split("-to-")[0]),
        "target_model_label": label_from_slug(direction.split("-to-")[1]),
        "provenance": {
            "summary": {
                "path": str(summary_path.relative_to(run_dir)),
                "sha256": sha256(summary_path),
            },
            "layer_scores": {
                "path": str(layer_scores_path.relative_to(run_dir)),
                "sha256": sha256(layer_scores_path),
            },
            "strict_kl32_gate": {
                "path": str(strict_gate_path.relative_to(run_dir)),
                "sha256": sha256(strict_gate_path),
            },
        },
        "representation": {
            "exact_source_layer_ranked_first_count": arm["fit"][
                "exact_source_layer_ranked_first_count"
            ],
            "target_layer_count": arm["fit"]["target_layer_count"],
            "mean_r2": arm["fit"]["exact_layer_mean_r2"],
            "mean_key_r2": arm["fit"]["exact_layer_key_r2"],
            "mean_value_r2": arm["fit"]["exact_layer_value_r2"],
            "key_value_r2_correlation": float(
                np.corrcoef(exact_key_r2, exact_value_r2)[0, 1]
            ),
            "exact_layers": exact_layers,
        },
        "trajectory": {
            "sample_count": strict_gate_artifact["aggregate"]["sample_count"],
            "direct_kl32_mean": direct_kl,
            "direct_kl32_standard_error": gate["direct_kl32_standard_error"],
            "mapped_kl32_mean": gate["mapped_kl32_mean"],
            "mapped_kl32_standard_error": gate["mapped_kl32_standard_error"],
            "mapper_k": gate["mapper_k"],
            "mode": gate["mode"],
            "gap_recovery": gate["gap_recovery"],
            "guard_kl32": gate["guard_kl32"],
            "recovery_threshold": gate["recovery_threshold"],
            "required_mapped_kl32": required_mapped_kl,
            "mapping_improves": gate["mapped_kl32_mean"] < direct_kl,
            "passed": gate["passed"],
        },
        "judged_quality": {
            "target_model_label": label_from_slug(direction.split("-to-")[1])
        },
    }
    for variant in ("direct", "mapped"):
        judged = arm["judged_quality"][variant]
        result["judged_quality"][variant] = {
            "attempted": judged["attempted"],
            "parsed": judged["parsed"],
            "preference_rate_excluding_ties": judged[
                "candidate_preference_rate_excluding_ties"
            ],
            "preference_wilson_ci95_excluding_ties": judged[
                "candidate_preference_wilson_ci95_excluding_ties"
            ],
        }
    return result


def draw_representation(ax: Axes, data: dict[str, Any]) -> None:
    records = data["exact_layers"]
    layers = np.asarray([record["target_layer"] + 1 for record in records])
    key_r2 = np.asarray([record["key_r2"] for record in records])
    value_r2 = np.asarray([record["value_r2"] for record in records])
    ax.plot(layers, key_r2, color=KEY, linewidth=2, label="Key cache")
    ax.plot(layers, value_r2, color=VALUE, linewidth=2, label="Value cache")
    ax.scatter(layers, key_r2, color=KEY, s=14)
    ax.scatter(layers, value_r2, color=VALUE, s=14)
    ax.axhline(data["mean_r2"], color=MUTED, linestyle="--", linewidth=1.5)
    ax.set_xlim(1, data["target_layer_count"])
    ax.set_ylim(0.81, 1.005)
    ax.set_xlabel("Target layer")
    ax.set_ylabel("Linear $R^2$ on exact source layer")
    ax.set_title("A. Sibling representations look aligned", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="lower left")
    ax.text(
        0.98,
        0.04,
        f"Exact layer ranks first: {data['exact_source_layer_ranked_first_count']}/"
        f"{data['target_layer_count']}\n"
        f"Mean $R^2$: K {data['mean_key_r2']:.3f} · V {data['mean_value_r2']:.3f}\n"
        f"K/V layer trend: r={data['key_value_r2_correlation']:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 3},
    )


def draw_trajectory(ax: Axes, data: dict[str, Any]) -> None:
    labels = ["Direct reuse", f"Mapped (k={data['mapper_k']})"]
    means = np.asarray([data["direct_kl32_mean"], data["mapped_kl32_mean"]])
    errors = 1.96 * np.asarray(
        [data["direct_kl32_standard_error"], data["mapped_kl32_standard_error"]]
    )
    y = np.arange(2)
    for index, color in enumerate((DIRECT, MAPPED)):
        ax.errorbar(
            means[index],
            y[index],
            xerr=errors[index],
            fmt="none",
            capsize=4,
            linewidth=2,
            ecolor=color,
        )
    ax.scatter(means, y, s=80, color=[DIRECT, MAPPED], zorder=3)
    ax.axvline(
        data["required_mapped_kl32"],
        color=FAIL,
        linestyle="--",
        linewidth=2,
        label=(
            "KL32 guard"
            if data["mode"] == "absolute_mapped_kl32"
            else "80% recovery requirement"
        ),
    )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.08, float((means + errors).max()) * 1.08))
    ax.set_xlabel("32-token oracle-forced KL (lower is better; bars = 95% normal CI)")
    mapping_effect = "helps" if data["mapping_improves"] else "hurts"
    ax.set_title(
        f"B. Mapping {mapping_effect}, but the strict gate fails",
        loc="left",
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    if data["mode"] == "absolute_mapped_kl32":
        gate_annotation = (
            f"Mapped KL32: {data['mapped_kl32_mean']:.4f}\n"
            f"Required: ≤ {data['guard_kl32']:.2f}  →  NO-GO"
        )
    else:
        gate_annotation = (
            f"Gap recovered: {100 * data['gap_recovery']:.1f}%\n"
            f"Required: {100 * data['recovery_threshold']:.0f}%  →  NO-GO"
        )
    ax.text(
        0.98,
        0.08,
        gate_annotation,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=FAIL,
        fontsize=10,
        fontweight="bold",
    )


def draw_judged_quality(ax: Axes, data: dict[str, Any]) -> None:
    labels = ["Direct reuse", "Mapped"]
    variants = [data["direct"], data["mapped"]]
    means = np.asarray([variant["preference_rate_excluding_ties"] for variant in variants])
    intervals = np.asarray(
        [variant["preference_wilson_ci95_excluding_ties"] for variant in variants]
    )
    errors = np.vstack([means - intervals[:, 0], intervals[:, 1] - means])
    y = np.arange(2)
    for index, color in enumerate((DIRECT, MAPPED)):
        ax.errorbar(
            100 * means[index],
            y[index],
            xerr=100 * errors[:, index : index + 1],
            fmt="none",
            capsize=4,
            linewidth=2,
            ecolor=color,
        )
    ax.scatter(100 * means, y, s=80, color=[DIRECT, MAPPED], zorder=3)
    ax.axvline(50, color="#263238", linestyle="--", linewidth=1.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(30, 80)
    ax.set_xlabel(
        f"Candidate preferred over {data['target_model_label']} oracle "
        "(%, Wilson 95% CI)"
    )
    ax.set_title(
        "C. Judge preference moves toward neutral",
        loc="left",
        fontweight="bold",
    )
    for index, (mean, variant) in enumerate(zip(means, variants)):
        ax.text(
            100 * mean + 1.2,
            index,
            f"{100 * mean:.1f}%  (n={variant['parsed']})",
            va="center",
            fontsize=9,
        )
    ax.text(
        0.98,
        0.08,
        "One pinned Qwen3-4B judge\nPreference is not trajectory fidelity",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#455a64",
    )


def render(metrics: dict[str, Any], output_dir: Path) -> None:
    direction = metrics["direction"]
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{direction}-metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.hashsalt"] = f"sibling-{direction}-overview-v1"
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5), constrained_layout=True)
    draw_representation(axes[0], metrics["representation"])
    draw_trajectory(axes[1], metrics["trajectory"])
    draw_judged_quality(axes[2], metrics["judged_quality"])
    figure.suptitle(
        f"{metrics['source_model_label']} → {metrics['target_model_label']}: "
        "aligned caches are not equivalent trajectories",
        fontsize=17,
        fontweight="bold",
    )
    for suffix in ("png", "svg"):
        figure.savefig(
            output_dir / f"{direction}-overview.{suffix}",
            dpi=200,
            metadata={"Date": None},
        )
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--direction", default="instruct-to-thinking")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or (run_dir / "figures")).resolve()
    render(extract_metrics(run_dir, args.direction), output_dir)


if __name__ == "__main__":
    main()
