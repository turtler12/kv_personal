#!/usr/bin/env python3
"""Independently recompute the frozen 30B result and render deterministic figures."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["svg.hashsalt"] = "qwen3-30b-sibling-20260816"

ROOT = Path(__file__).resolve().parent
ROWS_PATH = ROOT / "sequential-final" / "final_rows.jsonl"
VARIANTS = ("direct", "static_ridge", "direct_nn", "ridge_nn")
LABELS = ("Direct", "Static\nridge", "Direct +\nrollout NN", "Ridge +\nrollout NN")
COLORS = ("#9B9B9B", "#4C78A8", "#F2A541", "#54A24B")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_integrity(rows: list[dict[str, object]]) -> dict[str, object]:
    manifest_path = (
        ROOT / "sequential-final" / "source-cache" / "source_caches" / "manifest.json"
    )
    summary_path = ROOT / "sequential-final" / "final_summary.json"
    manifest = json.loads(manifest_path.read_text())
    final_summary = json.loads(summary_path.read_text())
    sums = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, relative_path = line.split(maxsplit=1)
        sums[relative_path] = digest

    cached = manifest["samples"]
    if [(row["sample_id"], row["input_sha256"]) for row in rows] != [
        (row["sample_id"], row["input_sha256"]) for row in cached
    ]:
        raise ValueError("final rows do not exactly match the frozen cache manifest")
    for row in cached:
        relative = (
            "sequential-final/source-cache/source_caches/" + Path(row["path"]).name
        )
        if sums.get(relative) != row["sha256"]:
            raise ValueError(f"remote cache checksum mismatch: {relative}")
    local_checks = {
        "sequential-final/final_rows.jsonl": sha256(ROWS_PATH),
        "sequential-final/final_summary.json": sha256(summary_path),
        "sequential-final/source-cache/source_caches/manifest.json": sha256(
            manifest_path
        ),
    }
    for relative, digest in local_checks.items():
        if sums.get(relative) != digest:
            raise ValueError(f"retrieved artifact checksum mismatch: {relative}")
    if (
        sums["direct-residual-r8/checkpoint-step-00005.pt"]
        != final_summary["direct_residual_sha256"]
    ):
        raise ValueError("direct checkpoint provenance mismatch")
    if (
        sums["ridge-residual-r8/checkpoint-step-00070.pt"]
        != final_summary["ridge_residual_sha256"]
    ):
        raise ValueError("ridge checkpoint provenance mismatch")
    if sums["ridge/fit/mapper-k1.safetensors"] != final_summary["mapper_digest"]:
        raise ValueError("ridge mapper provenance mismatch")
    return {
        "cache_shards_verified_from_remote_sha256": len(cached),
        "retrieved_lightweight_artifacts_sha256_verified": len(local_checks),
        "selected_checkpoint_provenance_verified": 2,
        "mapper_provenance_verified": True,
        "rows_match_frozen_manifest_in_order": True,
    }


def load_rows() -> list[dict[str, object]]:
    rows = [json.loads(line) for line in ROWS_PATH.read_text().splitlines()]
    if len(rows) != 28:
        raise ValueError(f"expected 28 frozen rows, found {len(rows)}")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate sample IDs")
    if len({row["input_sha256"] for row in rows}) != len(rows):
        raise ValueError("duplicate inputs")
    return rows


def values(rows: list[dict[str, object]], variant: str) -> np.ndarray:
    return np.asarray([float(row[f"{variant}_kl32"]) for row in rows])


def paired(
    rows: list[dict[str, object]], base: str, candidate: str
) -> dict[str, object]:
    base_values = values(rows, base)
    candidate_values = values(rows, candidate)
    delta = base_values - candidate_values
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    critical = float(stats.t.ppf(0.975, len(delta) - 1))
    low, high = float(delta.mean() - critical * se), float(delta.mean() + critical * se)
    return {
        "base": base,
        "candidate": candidate,
        "mean_improvement": float(delta.mean()),
        "relative_improvement_percent": float(100 * delta.mean() / base_values.mean()),
        "paired_95ci": [low, high],
        "paired_t_pvalue_two_sided": float(
            stats.ttest_rel(base_values, candidate_values).pvalue
        ),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "pearson_baseline_error_vs_improvement": float(
            stats.pearsonr(base_values, delta).statistic
        ),
    }


def recompute(rows: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {
        "n": len(rows),
        "unique_sample_ids": len({row["sample_id"] for row in rows}),
        "unique_input_sha256": len({row["input_sha256"] for row in rows}),
        "integrity": verify_integrity(rows),
        "variants": {},
    }
    variants = result["variants"]
    assert isinstance(variants, dict)
    for variant in VARIANTS:
        metric = values(rows, variant)
        top1 = np.asarray([float(row[f"{variant}_top1"]) for row in rows])
        variants[variant] = {
            "mean_kl32": float(metric.mean()),
            "kl32_se": float(metric.std(ddof=1) / np.sqrt(len(metric))),
            "mean_top1": float(top1.mean()),
        }
    result["paired_comparisons"] = {
        "ridge_vs_direct": paired(rows, "direct", "static_ridge"),
        "direct_nn_vs_direct": paired(rows, "direct", "direct_nn"),
        "ridge_nn_vs_ridge": paired(rows, "static_ridge", "ridge_nn"),
        "ridge_nn_vs_direct_nn": paired(rows, "direct_nn", "ridge_nn"),
    }
    return result


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(
        ROOT / f"{stem}.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    fig.savefig(
        ROOT / f"{stem}.svg",
        bbox_inches="tight",
        facecolor="white",
        metadata={"Date": None},
    )
    plt.close(fig)


def result_figure(rows: list[dict[str, object]], summary: dict[str, object]) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle(
        "What scales to 30B: behavior-aware correction helps, but stacking does not",
        fontsize=19,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.925,
        "Qwen3-30B-A3B Instruct → Thinking · frozen WikiText windows · n = 28 · lower KL32 is better",
        ha="center",
        color="#555555",
        fontsize=11,
    )

    variant_stats = summary["variants"]
    assert isinstance(variant_stats, dict)
    means = [float(variant_stats[name]["mean_kl32"]) for name in VARIANTS]
    ses = [float(variant_stats[name]["kl32_se"]) for name in VARIANTS]
    ax = axes[0]
    bars = ax.bar(range(4), means, yerr=ses, color=COLORS, capsize=4, width=0.72)
    ax.set_xticks(range(4), LABELS)
    ax.set_ylabel("Mean oracle-forced KL32")
    ax.set_title("1  Four-way held-out result", loc="left")
    ax.grid(axis="y", alpha=0.2)
    for bar, mean in zip(bars, means, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.0009,
            f"{mean:.5f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.text(
        0.03,
        0.10,
        "Best mean: static ridge\nRidge + NN is 2.1% worse than ridge",
        transform=ax.transAxes,
        va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    direct_gain = values(rows, "direct") - values(rows, "direct_nn")
    ridge_gain = values(rows, "static_ridge") - values(rows, "ridge_nn")
    order = np.argsort(direct_gain)[::-1]
    x = np.arange(len(rows))
    ax = axes[1]
    width = 0.39
    ax.bar(
        x - width / 2,
        direct_gain[order],
        width,
        color=COLORS[2],
        label="Direct → Direct + NN",
    )
    ax.bar(
        x + width / 2,
        ridge_gain[order],
        width,
        color=COLORS[3],
        label="Ridge → Ridge + NN",
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Frozen samples, sorted by direct-NN gain")
    ax.set_ylabel("Paired KL32 improvement")
    ax.set_title("2  The two NNs behave differently", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    ax.text(
        0.03,
        0.97,
        "Direct + NN: 20 wins / 8 losses\nRidge + NN: 11 wins / 17 losses",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    ax = axes[2]
    direct = values(rows, "direct")
    ridge = values(rows, "static_ridge")
    ax.scatter(direct, direct_gain, color=COLORS[2], alpha=0.8, label="Direct residual")
    ax.scatter(ridge, ridge_gain, color=COLORS[3], alpha=0.8, label="Ridge residual")
    for baseline, gain, color in (
        (direct, direct_gain, COLORS[2]),
        (ridge, ridge_gain, COLORS[3]),
    ):
        slope, intercept = np.polyfit(baseline, gain, 1)
        grid = np.linspace(baseline.min(), baseline.max(), 100)
        ax.plot(grid, slope * grid + intercept, color=color, linewidth=2)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Error left by the base cache (KL32)")
    ax.set_ylabel("Improvement from rollout NN")
    ax.set_title("3  Why stacking fails here", loc="left")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    ax.text(
        0.03,
        0.97,
        "Direct: r = 0.72 with remaining error\nOn ridge: r = 0.13 and mean gain < 0",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    fig.text(
        0.5,
        0.015,
        "Interpretation: the direct residual concentrates on hard direct-transfer cases. After ridge, little structured signal remains for this rank-8 NN; this is evidence, not causal proof.",
        ha="center",
        color="#555555",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.82, bottom=0.18, wspace=0.3)
    save_figure(fig, "30b-four-way-explanation")


def optimization_figure() -> None:
    def validation(path: Path) -> tuple[np.ndarray, np.ndarray]:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        selected = [row for row in records if row["split"] == "val"]
        return np.asarray([row["step"] for row in selected]), np.asarray(
            [row["kl32"] for row in selected]
        )

    direct_x, direct_y = validation(ROOT / "direct-residual-r8" / "metrics.jsonl")
    ridge_x, ridge_y = validation(ROOT / "ridge-residual-r8" / "metrics.jsonl")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(
        direct_x,
        direct_y,
        "o-",
        color=COLORS[2],
        label="Direct-base residual · LR 1e-3",
    )
    ax.plot(
        ridge_x,
        ridge_y,
        "o-",
        color=COLORS[3],
        label="Ridge-base residual · LR 3e-4 → 1e-4",
    )
    ax.scatter(
        [5],
        [direct_y[direct_x == 5][0]],
        s=130,
        facecolors="none",
        edgecolors="black",
        linewidth=2,
        zorder=5,
    )
    ax.scatter(
        [70],
        [ridge_y[ridge_x == 70][0]],
        s=130,
        facecolors="none",
        edgecolors="black",
        linewidth=2,
        zorder=5,
    )
    ax.annotate(
        "selected step 5",
        (5, direct_y[direct_x == 5][0]),
        xytext=(28, 18),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
    )
    ax.annotate(
        "selected step 70",
        (70, ridge_y[ridge_x == 70][0]),
        xytext=(-75, -28),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
    )
    ax.set_title(
        "Frozen four-sample checkpoint selection exposes small-data instability",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation KL32 (lower is better)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    ax.text(
        0.99,
        0.03,
        "Direct degrades after step 5; ridge changes are small and noisy.\nSelection was frozen before any successful final-set row.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#555555",
    )
    fig.tight_layout()
    save_figure(fig, "30b-optimization-curves")


def main() -> None:
    rows = load_rows()
    summary = recompute(rows)
    (ROOT / "independent_stats.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    result_figure(rows, summary)
    optimization_figure()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
