#!/usr/bin/env python3
"""Analyze the frozen Qwen3-4B residual-input ablation and render its result graph."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

ARMS = {
    "ridge-r8": {
        "label": r"$z_{ridge}$",
        "color": "#4C78A8",
        "rank": 8,
        "input_dim": 128,
        "deployable": True,
        "primary": True,
    },
    "source-r8": {
        "label": r"$z_{source}$",
        "color": "#F58518",
        "rank": 8,
        "input_dim": 128,
        "deployable": True,
        "primary": True,
    },
    "source-minus-ridge-r8": {
        "label": r"$z_{source}-z_{ridge}$",
        "color": "#54A24B",
        "rank": 8,
        "input_dim": 128,
        "deployable": True,
        "primary": True,
    },
    "source-ridge-r8": {
        "label": r"$[z_{source};z_{ridge}]$ (r8)",
        "color": "#E45756",
        "rank": 8,
        "input_dim": 256,
        "deployable": True,
        "primary": True,
    },
    "source-ridge-r5-param-control": {
        "label": r"$[z_{source};z_{ridge}]$ (r5)",
        "color": "#B279A2",
        "rank": 5,
        "input_dim": 256,
        "deployable": True,
        "primary": False,
    },
    "oracle-residual-r8": {
        "label": r"$z_{target}-z_{ridge}$ (oracle)",
        "color": "#9D9DA1",
        "rank": 8,
        "input_dim": 128,
        "deployable": False,
        "primary": False,
    },
}
FINAL_N = 40
SELECTION_N = 20
BASELINE_ABS_TOL = 5e-6
LAYERS = 36
HEADS = 8
HEAD_DIM = 128
CACHE_KINDS = 2


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def se(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = mean(values)
    return math.sqrt(
        sum((value - center) ** 2 for value in values) / (len(values) - 1) / len(values)
    )


def t_critical_975(df: int) -> float:
    """Accurate small-df Cornish-Fisher approximation, avoiding a SciPy dependency."""

    z = NormalDist().inv_cdf(0.975)
    inverse = 1.0 / df
    return (
        z
        + (z**3 + z) * inverse / 4
        + (5 * z**5 + 16 * z**3 + 3 * z) * inverse**2 / 96
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) * inverse**3 / 384
    )


def summary(values: list[float]) -> dict[str, float | int]:
    center = mean(values)
    standard_error = se(values)
    critical = t_critical_975(len(values) - 1) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": center,
        "standard_error": standard_error,
        "ci95_low": center - critical * standard_error,
        "ci95_high": center + critical * standard_error,
    }


def paired(left: list[float], right: list[float]) -> dict[str, float | int]:
    if len(left) != len(right):
        raise ValueError("paired arrays differ in length")
    return summary([a - b for a, b in zip(left, right, strict=True)])


def adapter_parameters(input_dim: int, rank: int) -> int:
    return CACHE_KINDS * LAYERS * HEADS * rank * (input_dim + HEAD_DIM)


def metric(rows: list[dict[str, Any]], name: str) -> list[float]:
    return [float(row[name]) for row in rows]


def load_arms(root: Path) -> dict[str, dict[str, Any]]:
    loaded = {}
    for arm_id, metadata in ARMS.items():
        arm_root = root / "arms" / arm_id
        rows = json.loads((arm_root / "final_samples.json").read_text(encoding="utf-8"))
        aggregate = json.loads(
            (arm_root / "final_summary.json").read_text(encoding="utf-8")
        )
        if len(rows) != FINAL_N:
            raise ValueError(f"{arm_id}: expected {FINAL_N} final rows, found {len(rows)}")
        if aggregate.get("feature_mode") is None:
            raise ValueError(f"{arm_id}: final summary lacks feature_mode provenance")
        loaded[arm_id] = {"metadata": metadata, "rows": rows, "aggregate": aggregate}

    reference_id = next(iter(loaded))
    reference_rows = loaded[reference_id]["rows"]
    reference_ids = [row["sample_id"] for row in reference_rows]
    for arm_id, payload in loaded.items():
        rows = payload["rows"]
        if [row["sample_id"] for row in rows] != reference_ids:
            raise ValueError(f"{arm_id}: final sample IDs differ")
        for index, (row, reference) in enumerate(zip(rows, reference_rows, strict=True)):
            for name in ("direct_kl32", "ridge_kl32"):
                if not math.isclose(
                    float(row[name]),
                    float(reference[name]),
                    rel_tol=0.0,
                    abs_tol=BASELINE_ABS_TOL,
                ):
                    raise ValueError(
                        f"{arm_id}: {name} differs from reference at sample {index} "
                        f"by {abs(float(row[name]) - float(reference[name])):.3g} "
                        f"(tolerance {BASELINE_ABS_TOL:g})"
                    )
    return loaded


def analyze(root: Path) -> dict[str, Any]:
    loaded = load_arms(root)
    reference_rows = loaded["ridge-r8"]["rows"]
    splits = {
        "selection": slice(0, SELECTION_N),
        "confirmation": slice(SELECTION_N, None),
        "full": slice(None),
    }
    analysis_arms: dict[str, Any] = {}
    for arm_id, payload in loaded.items():
        metadata = payload["metadata"]
        rows = payload["rows"]
        split_payload = {}
        for split_name, split in splits.items():
            selected_rows = rows[split]
            candidate = metric(selected_rows, "residual_kl32")
            ridge = metric(selected_rows, "ridge_kl32")
            split_payload[split_name] = {
                "candidate_kl32": summary(candidate),
                "ridge_kl32": summary(ridge),
                "candidate_minus_ridge": paired(candidate, ridge),
                "relative_reduction_vs_ridge": (mean(ridge) - mean(candidate))
                / mean(ridge),
                "wins": sum(a < b for a, b in zip(candidate, ridge, strict=True)),
                "losses": sum(a > b for a, b in zip(candidate, ridge, strict=True)),
                "ties": sum(a == b for a, b in zip(candidate, ridge, strict=True)),
            }
        analysis_arms[arm_id] = {
            "label": metadata["label"],
            "deployable": metadata["deployable"],
            "primary_same_rank_candidate": metadata["primary"],
            "rank": metadata["rank"],
            "input_dim": metadata["input_dim"],
            "adapter_parameters": adapter_parameters(
                metadata["input_dim"], metadata["rank"]
            ),
            "feature_mode": payload["aggregate"]["feature_mode"],
            "splits": split_payload,
        }

    primary_ids = [arm_id for arm_id, metadata in ARMS.items() if metadata["primary"]]
    selected_id = min(
        primary_ids,
        key=lambda arm_id: analysis_arms[arm_id]["splits"]["selection"][
            "candidate_kl32"
        ]["mean"],
    )
    confirm_rows = loaded[selected_id]["rows"][SELECTION_N:]
    selected_candidate = metric(confirm_rows, "residual_kl32")
    static_ridge = metric(confirm_rows, "ridge_kl32")
    selected_vs_static = paired(selected_candidate, static_ridge)

    ridge_input_rows = loaded["ridge-r8"]["rows"][SELECTION_N:]
    ridge_input_candidate = metric(ridge_input_rows, "residual_kl32")
    selected_vs_ridge_input = paired(selected_candidate, ridge_input_candidate)
    ridge_input_vs_static = paired(ridge_input_candidate, static_ridge)

    selected_beats_static = float(selected_vs_static["ci95_high"]) < 0.0
    selected_is_ridge_input = selected_id == "ridge-r8"
    selected_beats_ridge_input = (
        not selected_is_ridge_input
        and float(selected_vs_ridge_input["ci95_high"]) < 0.0
    )
    ridge_input_beats_static = float(ridge_input_vs_static["ci95_high"]) < 0.0
    if selected_beats_static and (
        selected_is_ridge_input or selected_beats_ridge_input
    ):
        recommendation = selected_id
        verdict = (
            "confirmed ridge input"
            if selected_is_ridge_input
            else "confirmed selected input"
        )
    elif ridge_input_beats_static:
        recommendation = "ridge-r8"
        verdict = "no confirmed new winner; retain simpler ridge input"
    else:
        recommendation = "static-ridge-no-residual"
        verdict = "no residual input confirmed better than static ridge"

    direct_full = metric(reference_rows, "direct_kl32")
    ridge_full = metric(reference_rows, "ridge_kl32")
    return {
        "schema_version": "kv-transfer-residual-feature-ablation-analysis/v1",
        "sample_ids": [row["sample_id"] for row in reference_rows],
        "baselines_full": {
            "direct_kl32": summary(direct_full),
            "ridge_kl32": summary(ridge_full),
        },
        "arms": analysis_arms,
        "selection": {
            "eligible": primary_ids,
            "selected": selected_id,
            "rule": (
                f"lowest first-{SELECTION_N} mean KL32 among deployable rank-8 candidates"
            ),
        },
        "confirmation": {
            "selected_minus_static_ridge": selected_vs_static,
            "selected_minus_ridge_input_nn": selected_vs_ridge_input,
            "ridge_input_nn_minus_static_ridge": ridge_input_vs_static,
            "selected_beats_static_ridge": selected_beats_static,
            "selected_is_ridge_input_nn": selected_is_ridge_input,
            "selected_beats_ridge_input_nn": selected_beats_ridge_input,
        },
        "recommendation": recommendation,
        "verdict": verdict,
    }


def render(root: Path, analysis: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    ordered = list(ARMS)
    labels = [ARMS[arm_id]["label"] for arm_id in ordered]
    colors = [ARMS[arm_id]["color"] for arm_id in ordered]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    fig.suptitle(
        "Qwen3-4B Instruct → Thinking: what should drive the residual NN?",
        fontsize=17,
        fontweight="bold",
    )

    for axis, split_name, title in (
        (axes[0, 0], "selection", f"A. Frozen selection half (first {SELECTION_N})"),
        (
            axes[0, 1],
            "confirmation",
            f"B. Untouched confirmation half (last {FINAL_N - SELECTION_N})",
        ),
    ):
        values = [
            float(
                analysis["arms"][arm_id]["splits"][split_name]["candidate_kl32"][
                    "mean"
                ]
            )
            for arm_id in ordered
        ]
        errors = [
            float(
                analysis["arms"][arm_id]["splits"][split_name]["candidate_kl32"][
                    "standard_error"
                ]
            )
            for arm_id in ordered
        ]
        ridge = float(
            analysis["arms"]["ridge-r8"]["splits"][split_name]["ridge_kl32"][
                "mean"
            ]
        )
        bars = axis.bar(range(len(ordered)), values, yerr=errors, capsize=3, color=colors)
        bars[-1].set_hatch("//")
        bars[-1].set_alpha(0.65)
        axis.axhline(ridge, color="#555555", linestyle="--", label="static ridge")
        axis.set_xticks(range(len(ordered)), labels, rotation=24, ha="right")
        axis.set_ylabel("KL32 ↓")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axis = axes[1, 0]
    improvements = []
    lower = []
    upper = []
    for arm_id in ordered:
        delta = analysis["arms"][arm_id]["splits"]["confirmation"][
            "candidate_minus_ridge"
        ]
        center = -float(delta["mean"])
        improvements.append(center)
        lower.append(center + float(delta["ci95_high"]))
        upper.append(-float(delta["ci95_low"]) - center)
    for index, (value, low, high, color) in enumerate(
        zip(improvements, lower, upper, colors, strict=True)
    ):
        axis.errorbar(
            index,
            value,
            yerr=[[low], [high]],
            fmt="o",
            color=color,
            ecolor=color,
            markersize=7,
            elinewidth=2,
            capsize=4,
        )
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(range(len(ordered)), labels, rotation=24, ha="right")
    axis.set_ylabel("Static ridge − candidate KL32 (95% paired CI) ↑")
    axis.set_title("C. Confirmation improvement over static ridge", loc="left", fontweight="bold")
    axis.grid(axis="y", alpha=0.2)

    axis = axes[1, 1]
    selected_id = analysis["selection"]["selected"]
    selected_rows = load_arms(root)[selected_id]["rows"][SELECTION_N:]
    ridge_values = metric(selected_rows, "ridge_kl32")
    candidate_values = metric(selected_rows, "residual_kl32")
    axis.scatter(
        ridge_values,
        candidate_values,
        color=ARMS[selected_id]["color"],
        alpha=0.8,
        edgecolor="white",
        linewidth=0.5,
    )
    bounds = [min(ridge_values + candidate_values), max(ridge_values + candidate_values)]
    axis.plot(bounds, bounds, linestyle="--", color="#666666")
    axis.set_xlabel("Static ridge KL32")
    axis.set_ylabel(f"Selected {ARMS[selected_id]['label']} KL32")
    axis.set_title(
        f"D. Selected on first half: {ARMS[selected_id]['label']}\n"
        f"Recommendation: {analysis['recommendation']}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(alpha=0.2)

    fig.text(
        0.5,
        0.012,
        "All arms use ẑ = z_ridge + B(A(f)). Hatched oracle uses target cache and is not deployable. "
        "Error bars in A/B are SE; panel C uses paired 95% t intervals.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(root / "residual-feature-ablation.png", bbox_inches="tight")
    fig.savefig(root / "residual-feature-ablation.svg", bbox_inches="tight")
    plt.close(fig)


def write_results(root: Path, analysis: dict[str, Any]) -> None:
    selected = analysis["selection"]["selected"]
    recommendation = analysis["recommendation"]
    lines = [
        "# Qwen3-4B residual feature ablation",
        "",
        f"**Verdict:** {analysis['verdict']}.",
        f"**Selection-half winner:** `{selected}`.",
        f"**Recommendation:** `{recommendation}`.",
        "",
        "## Confirmation results",
        "",
        "| NN input | Deployable | Rank | Parameters | KL32 mean ± SE | Relative change vs static ridge |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_id in ARMS:
        arm = analysis["arms"][arm_id]
        split = arm["splits"]["confirmation"]
        candidate = split["candidate_kl32"]
        reduction = float(split["relative_reduction_vs_ridge"])
        lines.append(
            f"| {arm_id} | {'yes' if arm['deployable'] else 'no (oracle)'} | "
            f"{arm['rank']} | {arm['adapter_parameters']:,} | "
            f"{float(candidate['mean']):.6f} ± {float(candidate['standard_error']):.6f} | "
            f"{reduction:+.1%} |"
        )
    lines.extend(
        [
            "",
            "The true residual `z_target - z_ridge` is a valid label, but the corresponding "
            "input arm is an oracle because it requires target prefill. It is excluded from the "
            "deployable recommendation.",
            "",
            "![Residual feature ablation](residual-feature-ablation.png)",
            "",
        ]
    )
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    analysis = analyze(args.root)
    (args.root / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    render(args.root, analysis)
    write_results(args.root, analysis)
    print(json.dumps({"selected": analysis["selection"]["selected"], "recommendation": analysis["recommendation"], "verdict": analysis["verdict"]}, sort_keys=True))


if __name__ == "__main__":
    main()
