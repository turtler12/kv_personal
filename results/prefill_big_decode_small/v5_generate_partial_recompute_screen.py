from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/kv-transfer/qwen3-32b-to-8b-partial-recompute-v4-20260826/full"
REPORT = RUN / "report.json"
OUT_DIR = ROOT / "results/prefill_big_decode_small"
PNG = OUT_DIR / "v5_partial_recompute_causal_screen.png"
SUMMARY = OUT_DIR / "v5_partial_recompute_causal_screen.json"
RESAMPLES = 10_000
SEED = 20260826


def paired_ci(values: list[float]) -> list[float]:
    rng = random.Random(SEED)
    draws = [
        sum(values[rng.randrange(len(values))] for _ in values) / len(values)
        for _ in range(RESAMPLES)
    ]
    draws.sort()
    return [draws[249], draws[9749]]


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    per_case: dict[str, dict[str, float]] = defaultdict(dict)
    for row in report["per_example"]:
        per_case[row["case_id"]][row["variant"]] = float(row["f1"])

    names = [
        "Native 8B",
        "Ridge only",
        "Boundary 12",
        "Boundary 18",
        "Boundary 24",
        "Boundary 30",
    ]
    variants = [
        "native8",
        "ridge",
        "operational_causal_ceiling_b12",
        "operational_causal_ceiling_b18",
        "operational_causal_ceiling_b24",
        "operational_causal_ceiling_b30",
    ]
    colors = ["#4C78A8", "#F58518", "#59A14F", "#76B7B2", "#B279A2", "#E15759"]
    means = [np.mean([case[v] for case in per_case.values()]) for v in variants]

    deltas: dict[str, dict[str, object]] = {}
    for name, variant in zip(names[2:], variants[2:], strict=True):
        values = [case[variant] - case["native8"] for case in per_case.values()]
        deltas[name] = {
            "mean": float(np.mean(values)),
            "ci95": paired_ci(values),
            "wins": sum(value > 0 for value in values),
            "ties": sum(value == 0 for value in values),
            "losses": sum(value < 0 for value in values),
        }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    fig.suptitle(
        "Qwen3-32B mapped lower KV + exact 8B boundary hidden + upper-layer recompute\n"
        "24 paired 4K RULER selection cases, operational causal ceiling",
        fontsize=17,
        fontweight="bold",
    )

    x = np.arange(len(names))
    bars = axes[0].bar(x, np.array(means) * 100, color=colors)
    axes[0].set_title("Answer F1, higher is better")
    axes[0].set_ylabel("Macro F1 (%)")
    axes[0].set_xticks(x, names, rotation=35, ha="right")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, means, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value * 100 + 2,
            f"{value * 100:.1f}%",
            ha="center",
            fontsize=10,
        )

    boundary_names = names[2:]
    wins = [int(deltas[name]["wins"]) for name in boundary_names]
    ties = [int(deltas[name]["ties"]) for name in boundary_names]
    losses = [int(deltas[name]["losses"]) for name in boundary_names]
    bx = np.arange(len(boundary_names))
    axes[1].bar(bx, wins, color="#59A14F", label="Better than native 8B")
    axes[1].bar(bx, ties, bottom=wins, color="#BAB0AC", label="Tie")
    axes[1].bar(
        bx,
        losses,
        bottom=np.array(wins) + np.array(ties),
        color="#E15759",
        label="Worse",
    )
    axes[1].set_title("Paired case outcomes vs native 8B")
    axes[1].set_ylabel("Cases (24 total)")
    axes[1].set_xticks(bx, boundary_names, rotation=25, ha="right")
    axes[1].set_ylim(0, 25)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)

    boundaries = [12, 18, 24, 30]
    recomputed = [24, 18, 12, 6]
    theoretical_speedup = [36 / value for value in recomputed]
    f1s = means[2:]
    axes[2].plot(
        theoretical_speedup,
        np.array(f1s) * 100,
        marker="o",
        linewidth=2.5,
        color="#4C78A8",
    )
    for boundary, speedup, f1 in zip(boundaries, theoretical_speedup, f1s, strict=True):
        axes[2].annotate(
            f"B{boundary}",
            (speedup, f1 * 100),
            xytext=(5, 6),
            textcoords="offset points",
        )
    axes[2].axhline(
        means[0] * 100,
        color="#59A14F",
        linestyle="--",
        label=f"Native 8B: {means[0] * 100:.1f}%",
    )
    axes[2].set_title("Quality vs target-layer recompute ceiling")
    axes[2].set_xlabel("Theoretical target-layer speedup only")
    axes[2].set_ylabel("Macro F1 (%)")
    axes[2].set_ylim(0, 105)
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best")

    fig.text(
        0.5,
        -0.02,
        "Conclusion: boundary 12 matched native 8B in mean F1 (97.6%) but did not beat it "
        "(2 wins, 20 ties, 2 losses; paired delta 0.0 pp, 95% CI −2.38 to +2.38 pp), so the frozen gate failed.",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "schema_version": "kv-transfer-partial-recompute-screen-summary/v1",
        "source_report": str(REPORT.relative_to(ROOT)),
        "case_count": len(per_case),
        "means": dict(zip(names, means, strict=True)),
        "paired_vs_native8": deltas,
        "selected_boundary": report["selected_boundary"],
        "gate_passed": False,
        "gate_failure": "Boundary 12 paired F1 delta CI lower bound was -0.02381, below the frozen -0.02 minimum; no boundary improved mean F1 over native 8B.",
        "claim_boundary": report["interpretation"],
        "conclusion": "Boundary 12 recovered native 8B mean quality but provided no statistically supported improvement, so learned-bridge training remains closed.",
    }
    SUMMARY.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(PNG)
    print(SUMMARY)


if __name__ == "__main__":
    main()
