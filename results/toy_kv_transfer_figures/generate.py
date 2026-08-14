from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from router.research.kv_transfer import ProbeReport, run_probe  # noqa: E402

OUT = Path(__file__).resolve().parent
PERTURBATIONS = (0.05, 0.12, 0.30, 0.70, 1.00)
SEEDS = tuple(range(17, 27))
COLORS = {"direct": "#e45756", "mapped": "#2a9d8f", "oracle": "#334e68"}


def metrics(report: ProbeReport) -> dict[str, float]:
    return {
        "direct_agreement": report.transfer.direct_next_token_agreement,
        "mapped_agreement": report.transfer.mapped_next_token_agreement,
        "direct_cache_error": report.transfer.direct_cache_nrmse,
        "mapped_cache_error": report.transfer.mapped_cache_nrmse,
        "direct_logit_error": report.transfer.direct_logit_nrmse,
        "mapped_logit_error": report.transfer.mapped_logit_nrmse,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    default = run_probe(seed=17, perturbation=0.12)
    rows: list[dict[str, float | int]] = []
    reports: dict[tuple[float, int], ProbeReport] = {}
    for perturbation in PERTURBATIONS:
        for seed in SEEDS:
            report = run_probe(seed=seed, perturbation=perturbation)
            reports[(perturbation, seed)] = report
            rows.append({"perturbation": perturbation, "seed": seed, **metrics(report)})

    with (OUT / "toy_kv_transfer_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "default_report.json").write_text(
        json.dumps({
            "seed": default.seed,
            "perturbation": 0.12,
            "direct_cache_nrmse_by_layer": default.direct_cache_nrmse_by_layer,
            "mapped_cache_nrmse_by_layer": default.mapped_cache_nrmse_by_layer,
            **metrics(default),
        }, indent=2),
        encoding="utf-8",
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["svg.hashsalt"] = "toy-kv-transfer-performance-v1"
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle("Toy KV-Cache Transfer: Does Mapping Recover Target Behavior?", fontsize=20, weight="bold")

    # Panel A: layer reconstruction under the default setting.
    ax = axes[0, 0]
    layers = np.arange(4)
    width = 0.36
    ax.bar(layers - width / 2, default.direct_cache_nrmse_by_layer, width, label="Raw source cache", color=COLORS["direct"])
    ax.bar(layers + width / 2, default.mapped_cache_nrmse_by_layer, width, label="Mapped cache", color=COLORS["mapped"])
    ax.set_title("A. Mapping reconstructs each target layer", loc="left", weight="bold")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Relative cache L2 error ↓")
    ax.set_xticks(layers, ["0\n(shared)", "1", "2", "3"])
    ax.legend(frameon=False)
    ax.text(0, 0.012, "exact shared\ncontrol", ha="center", fontsize=9, color=COLORS["oracle"])

    # Panel B: agreement over perturbation, with ten-seed range.
    ax = axes[0, 1]
    for variant in ("direct", "mapped"):
        means, lows, highs = [], [], []
        for perturbation in PERTURBATIONS:
            vals = np.array([metrics(reports[(perturbation, seed)])[f"{variant}_agreement"] for seed in SEEDS]) * 100
            means.append(vals.mean())
            lows.append(vals.min())
            highs.append(vals.max())
        color = COLORS[variant]
        label = "Raw source cache" if variant == "direct" else "Mapped cache"
        ax.plot(PERTURBATIONS, means, marker="o", linewidth=2.5, color=color, label=label)
        ax.fill_between(PERTURBATIONS, lows, highs, color=color, alpha=0.14)
    ax.set_title("B. Mapping stays useful as models diverge", loc="left", weight="bold")
    ax.set_xlabel("Target weight perturbation α")
    ax.set_ylabel("Target-oracle top-1 agreement (%) ↑")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    ax.text(0.02, 0.03, "Lines: 10-seed mean\nBands: min–max", transform=ax.transAxes, fontsize=9)

    # Panel C: default end-to-end quality.
    ax = axes[1, 0]
    names = ["Cache error", "Logit error"]
    direct = [default.transfer.direct_cache_nrmse, default.transfer.direct_logit_nrmse]
    mapped = [default.transfer.mapped_cache_nrmse, default.transfer.mapped_logit_nrmse]
    x = np.arange(2)
    ax.bar(x - width / 2, direct, width, color=COLORS["direct"], label="Raw source cache")
    ax.bar(x + width / 2, mapped, width, color=COLORS["mapped"], label="Mapped cache")
    for i, (d, m) in enumerate(zip(direct, mapped, strict=True)):
        reduction = 100 * (1 - m / d)
        ax.text(i + width / 2, m + 0.006, f"{reduction:.0f}% lower", ha="center", weight="bold", color=COLORS["mapped"])
    ax.set_title("C. Default run: continuous errors fall sharply", loc="left", weight="bold")
    ax.set_xticks(x, names)
    ax.set_ylabel("Relative L2 error ↓")
    ax.set_ylim(0, max(direct) * 1.28)
    ax.legend(frameon=False)

    # Panel D: all held-out sweeps show error/agreement relationship.
    ax = axes[1, 1]
    for variant in ("direct", "mapped"):
        xs, ys = [], []
        for report in reports.values():
            m = metrics(report)
            xs.append(m[f"{variant}_logit_error"])
            ys.append(100 * m[f"{variant}_agreement"])
        ax.scatter(xs, ys, s=42, alpha=0.7, color=COLORS[variant], label="Raw" if variant == "direct" else "Mapped", edgecolors="white", linewidths=0.4)
    ax.set_title("D. Better logits usually preserve the target token", loc="left", weight="bold")
    ax.set_xlabel("Target-logit relative L2 error ↓")
    ax.set_ylabel("Target-oracle top-1 agreement (%) ↑")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)

    subtitle = "Default: seed 17, α=0.12, 192 train prompts, 48 held-out prompts | Sweep: 5 α values × 10 seeds"
    fig.text(0.5, 0.002, subtitle, ha="center", fontsize=10, color="#52616b")
    fig.savefig(
        OUT / "toy_kv_transfer_performance.png", dpi=200, bbox_inches="tight"
    )
    fig.savefig(
        OUT / "toy_kv_transfer_performance.svg",
        dpi=200,
        bbox_inches="tight",
        metadata={"Date": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
