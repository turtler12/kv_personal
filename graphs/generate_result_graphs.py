#!/usr/bin/env python3
"""Render publication-ready summary graphs from verified KV-transfer artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIVE_DATA = (
    ROOT
    / "results/kv-transfer/qwen3-30b-ridge-nn-improved-20260816T190100Z"
    / "live-performance-data.json"
)
ABLATION_DATA = HERE / "qwen3-4b-feature-ablation-data.json"

COLORS = {
    "green": "#16a34a",
    "blue": "#3b82f6",
    "slate": "#64748b",
    "purple": "#9333ea",
    "orange": "#f97316",
    "red": "#dc2626",
    "ink": "#172033",
    "grid": "#cbd5e1",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    outputs: list[Path] = []
    for suffix, image_format in (("png", "png"), ("svg", "svg")):
        destination = HERE / f"{stem}.{suffix}"
        temporary = destination.with_name(f".{destination.name}.tmp")
        fig.savefig(
            temporary,
            format=image_format,
            dpi=190 if image_format == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
        os.replace(temporary, destination)
        outputs.append(destination)
    plt.close(fig)
    return outputs


def short_validation_label(candidate: dict[str, Any]) -> str:
    if candidate["kind"] == "legacy":
        return f"Legacy r{candidate['rank']}  α={candidate['scale']:g}  s{candidate['step']}"
    name = candidate["name"]
    learning_rate = name.split("-lr", 1)[1] if "-lr" in name else "?"
    return f"New r{candidate['rank']}  lr={learning_rate}  s{candidate['step']}"


def render_validation(live: dict[str, Any]) -> list[Path]:
    candidates = sorted(
        live["validation_candidates"], key=lambda row: float(row["kl32"])
    )
    if not candidates:
        raise ValueError("no completed validation candidates")

    labels = [short_validation_label(row) for row in candidates]
    improvements = [float(row["reduction_vs_ridge_percent"]) for row in candidates]
    positions = list(range(len(candidates)))
    colors = [
        COLORS["green"]
        if index == 0
        else COLORS["slate"]
        if row["kind"] == "legacy"
        else COLORS["blue"]
        for index, row in enumerate(candidates)
    ]

    fig, ax = plt.subplots(figsize=(12.8, 7.4))
    bars = ax.barh(positions, improvements, color=colors, height=0.68)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, color=COLORS["ink"], linewidth=1)
    ax.set_xlabel("KL32 reduction versus ridge-only baseline (%)  → better")
    ax.set_title(
        "Qwen3-30B Instruct → Thinking · Completed validation candidates",
        fontsize=17,
        fontweight="bold",
        color=COLORS["ink"],
        pad=20,
    )
    ax.text(
        0,
        1.015,
        "Same frozen validation split (n=32) · best checkpoint/scale per completed candidate · ridge KL32 = 0.011772",
        transform=ax.transAxes,
        color="#475569",
        fontsize=10.5,
    )
    ax.grid(axis="x", alpha=0.45, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    right = max(improvements) * 1.30
    ax.set_xlim(min(-0.15, min(improvements) - 0.2), right)
    for bar, row, improvement in zip(bars, candidates, improvements):
        ax.text(
            bar.get_width() + 0.10,
            bar.get_y() + bar.get_height() / 2,
            f"{improvement:.2f}%   KL={float(row['kl32']):.6f}",
            va="center",
            fontsize=10,
            fontweight="bold" if row is candidates[0] else "normal",
            color=COLORS["ink"],
        )
    ax.text(
        0.99,
        -0.12,
        f"Updated {live['updated_at_utc'].replace('+00:00', 'Z')}",
        transform=ax.transAxes,
        ha="right",
        color="#64748b",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.25, right=0.96, top=0.84, bottom=0.15)
    return save_figure(fig, "qwen3-30b-validation-results")


def ablation_label(row: dict[str, Any]) -> str:
    labels = {
        "ridge-r8": (
            "Ridge features · r8\n"
            r"$\widehat{Z}_{target}=Z_{ridge}+\mathrm{NN}_{r8}(Z_{ridge})$"
        ),
        "source-ridge-r8": (
            "Source + ridge · r8\n"
            r"$\widehat{Z}_{target}=Z_{ridge}+\mathrm{NN}_{r8}([Z_{source};Z_{ridge}])$"
        ),
        "source-r8": (
            "Source features · r8\n"
            r"$\widehat{Z}_{target}=Z_{ridge}+\mathrm{NN}_{r8}(Z_{source})$"
        ),
        "source-ridge-r5-param-control": (
            "Source + ridge · r5 control\n"
            r"$\widehat{Z}_{target}=Z_{ridge}+\mathrm{NN}_{r5}([Z_{source};Z_{ridge}])$"
        ),
        "source-minus-ridge-r8": (
            "Source − ridge · r8\n"
            r"$\widehat{Z}_{target}=Z_{ridge}+\mathrm{NN}_{r8}(Z_{source}-Z_{ridge})$"
        ),
        "oracle-residual-r8": (
            "Oracle residual · r8 (diagnostic)\n"
            r"$\widehat{Z}_{target}=Z_{ridge}+\mathrm{NN}_{r8}(Z_{target}-Z_{ridge})$"
        ),
    }
    return labels.get(row["name"], row["name"])


def render_ablation(ablation: dict[str, Any]) -> list[Path]:
    rows = sorted(ablation["arms"], key=lambda row: float(row["residual_kl32"]))
    labels = [ablation_label(row) for row in rows]
    positions = list(range(len(rows)))
    winner = min(rows, key=lambda row: float(row["residual_kl32"]))["name"]
    colors = [COLORS["green"] if row["name"] == winner else COLORS["blue"] for row in rows]
    ridge_kl = float(rows[0]["ridge_kl32"])

    fig, (kl_ax, recovery_ax) = plt.subplots(
        1, 2, figsize=(17.5, 7.8), gridspec_kw={"width_ratios": [1.15, 0.85]}
    )
    for position, row, color in zip(positions, rows, colors):
        value = float(row["residual_kl32"])
        kl_ax.errorbar(
            value,
            position,
            xerr=float(row["residual_kl32_se"]),
            fmt="o",
            color=color,
            ecolor=color,
            capsize=4,
            markersize=9,
            linewidth=2,
        )
        kl_ax.text(value + 0.00045, position - 0.16, f"{value:.5f}", fontsize=9)
    kl_ax.axvline(ridge_kl, color=COLORS["slate"], linestyle="--", linewidth=1.5)
    kl_ax.text(ridge_kl, -0.72, f"ridge baseline\n{ridge_kl:.5f}", ha="center", fontsize=9)
    kl_ax.set_yticks(positions, labels, fontsize=9.5)
    kl_ax.invert_yaxis()
    kl_ax.set_xlabel("Final KL32 ± SE  (lower is better)")
    kl_ax.set_title("A. Final cache fidelity", loc="left", fontweight="bold")
    kl_ax.grid(axis="x", alpha=0.4, color=COLORS["grid"])
    kl_ax.spines[["top", "right", "left"]].set_visible(False)
    kl_ax.tick_params(axis="y", length=0)

    recoveries = [100 * float(row["residual_gap_recovery"]) for row in rows]
    bars = recovery_ax.barh(positions, recoveries, color=colors, height=0.62)
    recovery_ax.invert_yaxis()
    recovery_ax.set_yticks(positions, [""] * len(rows))
    recovery_ax.set_xlabel("Direct→native gap recovered (%)  → better")
    recovery_ax.set_title("B. Gap recovery", loc="left", fontweight="bold")
    recovery_ax.grid(axis="x", alpha=0.4, color=COLORS["grid"])
    recovery_ax.spines[["top", "right", "left"]].set_visible(False)
    recovery_ax.tick_params(axis="y", length=0)
    recovery_ax.set_xlim(0, max(recoveries) * 1.18)
    for bar, value in zip(bars, recoveries):
        recovery_ax.text(
            value + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            fontsize=9.5,
        )

    fig.suptitle(
        "Qwen3-4B Instruct → Thinking · Residual-feature ablation",
        fontsize=17,
        fontweight="bold",
        color=COLORS["ink"],
        y=0.99,
    )
    fig.text(
        0.5,
        0.91,
        "Completed final evaluation · green is selected · uncertainty intervals overlap, so extra features show no established gain",
        ha="center",
        color="#475569",
        fontsize=10.5,
    )
    fig.subplots_adjust(left=0.34, right=0.97, top=0.82, bottom=0.14, wspace=0.17)
    return save_figure(fig, "qwen3-4b-feature-ablation-results")


def render_functional(live: dict[str, Any]) -> list[Path]:
    report = live["functional_host"].get("report")
    if not report:
        raise ValueError("functional report is not available")
    order = ["target_native", "ridge_nn", "direct", "mapped", "no_context"]
    labels = {
        "target_native": "Target-native cache",
        "ridge_nn": "Ridge + NN cache",
        "direct": "Direct source cache",
        "mapped": "Ridge-mapped cache",
        "no_context": "No context",
    }
    colors = {
        "target_native": COLORS["slate"],
        "ridge_nn": COLORS["green"],
        "direct": COLORS["orange"],
        "mapped": COLORS["blue"],
        "no_context": "#cbd5e1",
    }
    task = report["task_quality"]
    fidelity = report["native_cache_fidelity"]
    positions = list(range(len(order)))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 7.0), sharey=True)
    means = [100 * float(task[name]["overall"]["mean_score"]) for name in order]
    passes = [100 * float(task[name]["overall"]["pass_rate"]) for name in order]
    bars = axes[0].barh(positions, means, color=[colors[name] for name in order], height=0.62)
    axes[0].scatter(passes, positions, color=COLORS["ink"], marker="D", s=32, zorder=3, label="Pass rate")
    axes[0].set_yticks(positions, [labels[name] for name in order])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Percent")
    axes[0].set_title("A. Task quality", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, loc="lower right")
    for bar, mean in zip(bars, means):
        axes[0].text(mean + 0.25, bar.get_y() + bar.get_height() / 2, f"{mean:.1f}", va="center", fontsize=9)

    truncation = [100 * float(task[name]["overall"]["generation_truncation_rate"]) for name in order]
    bars = axes[1].barh(positions, truncation, color=[colors[name] for name in order], height=0.62)
    axes[1].set_xlabel("Generation truncation rate (%)  ← better")
    axes[1].set_title("B. Benchmark caveat", loc="left", fontweight="bold")
    axes[1].set_xlim(0, 100)
    for bar, value in zip(bars, truncation):
        axes[1].text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=9)

    first_token: list[float | None] = []
    for name in order:
        item = fidelity.get(name, {}).get("native_first_token_agreement")
        first_token.append(None if item is None else 100 * float(item["rate"]))
    for position, name, value in zip(positions, order, first_token):
        if value is None:
            axes[2].text(2, position, "reference", va="center", color="#64748b")
        else:
            axes[2].barh(position, value, color=colors[name], height=0.62)
            axes[2].text(value + 1, position, f"{value:.1f}", va="center", fontsize=9)
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("Agreement with target-native first token (%)")
    axes[2].set_title("C. Native-cache fidelity", loc="left", fontweight="bold")

    for ax in axes:
        ax.grid(axis="x", alpha=0.4, color=COLORS["grid"])
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    fig.suptitle(
        "Qwen3-30B prompt-memory benchmark · 40 cases × 5 variants",
        fontsize=17,
        fontweight="bold",
        color=COLORS["ink"],
        y=0.99,
    )
    fig.text(
        0.5,
        0.91,
        "Ridge + NN matches target-native aggregate task score, but high truncation and sparse task success make this weak evidence",
        ha="center",
        color="#475569",
        fontsize=10.5,
    )
    fig.subplots_adjust(left=0.18, right=0.98, top=0.82, bottom=0.14, wspace=0.13)
    return save_figure(fig, "qwen3-30b-functional-results")


def main() -> int:
    live = load_json(LIVE_DATA)
    ablation = load_json(ABLATION_DATA)
    outputs = []
    outputs.extend(render_validation(live))
    outputs.extend(render_ablation(ablation))
    outputs.extend(render_functional(live))
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
