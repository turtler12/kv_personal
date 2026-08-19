#!/usr/bin/env python3
"""Build the Qwen3 8B to 32B KV-transfer result package from raw artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "report" / "figures"
REPORT = ROOT / "report" / "RESULTS.md"
SUMMARY = ROOT / "report" / "campaign-summary.json"

LABELS = {
    "target_native": "Target (32B prefill)",
    "direct": "Direct layer copy",
    "ridge_mapped": "Ridge (k=1)",
    "optimized_mapped": "Ridge + NN",
}
COLORS = {
    "target_native": "#3569A8",
    "direct": "#7A7A7A",
    "ridge_mapped": "#E69F00",
    "optimized_mapped": "#009E73",
}
METHODS = tuple(LABELS)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def interpolate_break_even(cells: list[dict[str, Any]], method: str, key: str) -> float | None:
    prior: tuple[int, float] | None = None
    for cell in sorted(cells, key=lambda row: int(row["prefix_length"])):
        metrics = cell["methods"].get(method)
        if not metrics or metrics.get("status") == "oom" or key not in metrics:
            continue
        point = (int(cell["prefix_length"]), float(metrics[key]))
        if point[1] >= 0:
            if prior is None:
                return float(point[0])
            x0, y0 = prior
            x1, y1 = point
            return float(x0 + (-y0) * (x1 - x0) / (y1 - y0))
        prior = point
    return None


def build_summary() -> dict[str, Any]:
    provenance = load(ROOT / "setup" / "provenance.json")
    ridge = load(ROOT / "ridge" / "fit" / "selection.json")
    ridge_details = load(ROOT / "ridge" / "fit" / "selection_details.json")
    rank4 = load(ROOT / "residual" / "rank4" / "scale-sweep" / "selection_summary.json")
    rank8 = load(ROOT / "residual" / "rank8" / "scale-sweep" / "selection_summary.json")
    quality = load(ROOT / "quality" / "final" / "final_summary.json")
    partial_timing = load(ROOT / "timing" / "final" / "ttft-cost.json")
    timing16 = load(ROOT / "timing" / "16k-no-nn" / "ttft-cost.json")

    cells = list(partial_timing["cells"])
    cell16 = timing16["cells"][0]
    cell16["methods"]["optimized_mapped"] = {
        "status": "oom",
        "error": "CUDA OOM during residual application on target H100 at 16K",
        "observed_allocated_gib": 78.34,
        "device_capacity_gib": 79.18,
    }
    cells.append(cell16)

    quality_rows = [
        {"method": "target_native", "kl32": 0.0, "kl32_se": 0.0, "top1": 1.0},
        {
            "method": "direct",
            "kl32": quality["direct_kl32"],
            "kl32_se": quality["direct_kl32_se"],
            "top1": quality["direct_top1"],
        },
        {
            "method": "ridge_mapped",
            "kl32": quality["ridge_kl32"],
            "kl32_se": quality["ridge_kl32_se"],
            "top1": quality["ridge_top1"],
        },
        {
            "method": "optimized_mapped",
            "kl32": quality["residual_kl32"],
            "kl32_se": quality["residual_kl32_se"],
            "top1": quality["residual_top1"],
        },
    ]

    for cell in cells:
        native_mean_gpu = cell["methods"]["target_native"]["total_gpu_seconds_per_request_mean"]
        for metrics in cell["methods"].values():
            if metrics.get("status") == "oom":
                continue
            metrics["active_cost_saved_vs_target_native_mean"] = (
                native_mean_gpu - metrics["total_gpu_seconds_per_request_mean"]
            )

    selected_checkpoint = ROOT / "quality" / "final" / "selected-checkpoint.pt"
    mapper_candidate = next(
        item for item in ridge_details["candidates"] if item["k"] == ridge["selected_k"]
    )
    summary: dict[str, Any] = {
        "schema_version": "qwen3-8b-to-32b-kv-transfer-campaign/v1",
        "status": "complete_with_16k_ridge_nn_memory_limit",
        "conclusion": "reject",
        "conclusion_reason": (
            "All transfer arms fail frozen held-out quality gates. Ridge + NN is faster and "
            "cheaper beyond break-even, but it does not preserve enough 32B behavior."
        ),
        "scope": {
            "excluded": ["RULER", "LongBench v2", "LLM judging"],
            "quality": "12 frozen WikiText test chunks; target-greedy forced 32-token rollout",
            "timing": "cold split-H100 end-to-end TTFT; 10 warmups and 30 repetitions per completed cell",
        },
        "models": provenance["models"],
        "tokenizer_identity": provenance["tokenizer_identity"],
        "architecture": {
            role: {
                key: model[key]
                for key in (
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "rope_theta",
                    "max_position_embeddings",
                )
            }
            for role, model in provenance["models"].items()
        },
        "labels": {
            "target_native": "Directly prefill the 32B target",
            "direct": "Copy each 8B KV layer to the nearest normalized 32B layer; no learned map",
            "ridge_mapped": "Map the 8B cache with selected ridge k=1",
            "optimized_mapped": "Ridge k=1 base plus rank-8 linear residual NN at scale 0.75",
        },
        "ridge_selection": {
            **ridge,
            "selected_candidate": {key: value for key, value in mapper_candidate.items() if key != "samples"},
            "all_candidates": [
                {key: value for key, value in item.items() if key != "samples"}
                for item in ridge_details["candidates"]
            ],
        },
        "residual_selection": {
            "rank4": rank4,
            "rank8": rank8,
            "selected": {
                "base_mode": "ridge",
                "feature_mode": "base",
                "kind": "linear",
                "rank": 8,
                "step": 40,
                "scale": 0.75,
                "checkpoint": str(selected_checkpoint.relative_to(ROOT)),
                "checkpoint_sha256": sha256(selected_checkpoint),
            },
        },
        "quality": {
            "rows": quality_rows,
            "raw": quality,
            "thresholds": {"kl32_max": 0.20, "top1_min": 0.75},
            "checks": {
                row["method"]: {
                    "kl32_pass": row["kl32"] <= 0.20,
                    "top1_pass": row["top1"] >= 0.75,
                    "passed": row["kl32"] <= 0.20 and row["top1"] >= 0.75,
                }
                for row in quality_rows
                if row["method"] != "target_native"
            },
        },
        "timing_cost": {
            "cells": cells,
            "hourly_price_usd": 3.50,
            "break_even_latency_tokens": {
                method: interpolate_break_even(cells, method, "absolute_ms_saved_vs_target_native_p50")
                for method in METHODS
                if method != "target_native"
            },
            "break_even_active_cost_tokens": {
                method: interpolate_break_even(cells, method, "active_cost_saved_vs_target_native_mean")
                for method in METHODS
                if method != "target_native"
            },
            "optimized_16k_status": "oom",
        },
        "limitations": [
            "Quality is a 12-chunk teacher-forced behavior-retention test, not task accuracy.",
            "Only one model pair, dataset window, seed, H100 host, and ridge/residual protocol were tested.",
            "Ridge + NN exceeded one H100 80GB during residual application at 16K; other arms completed.",
            "Dollar costs are estimates from measured GPU-seconds at a configurable $3.50/H100-hour.",
            "Direct layer copy uses nearest normalized depth because 36 source layers cannot be copied one-to-one into 64 target layers.",
        ],
    }
    return summary


def configure_plots() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )


def save(fig: Any, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def draw_quality(summary: dict[str, Any]) -> None:
    rows = summary["quality"]["rows"]
    labels = [LABELS[row["method"]] for row in rows]
    colors = [COLORS[row["method"]] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    top1 = [row["top1"] for row in rows]
    bars = axes[0].bar(labels, top1, color=colors)
    axes[0].axhline(0.75, color="#C43C39", linestyle="--", label="Frozen minimum 75%")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Top-1 agreement with 32B target")
    axes[0].set_title("Behavior retained over 32 forced rollout tokens")
    axes[0].tick_params(axis="x", rotation=14)
    axes[0].legend()
    for bar, value in zip(bars, top1, strict=True):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.1%}", ha="center", fontweight="bold")

    transfer_rows = rows[1:]
    kl = [row["kl32"] for row in transfer_rows]
    errors = [row["kl32_se"] for row in transfer_rows]
    bars = axes[1].bar([LABELS[row["method"]] for row in transfer_rows], kl, yerr=errors, capsize=4, color=colors[1:])
    axes[1].axhline(0.20, color="#C43C39", linestyle="--", label="Frozen maximum 0.20")
    axes[1].set_ylabel("KL32 vs native 32B (lower is better)")
    axes[1].set_title("All transfer arms fail the quality gate")
    axes[1].tick_params(axis="x", rotation=14)
    axes[1].legend()
    for bar, value in zip(bars, kl, strict=True):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.15, f"{value:.2f}", ha="center", fontweight="bold")
    fig.suptitle("Qwen3 8B → 32B KV transfer: held-out quality", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "01-quality-retention")


def series(summary: dict[str, Any], method: str, extractor: Any) -> tuple[list[int], list[float]]:
    x: list[int] = []
    y: list[float] = []
    for cell in summary["timing_cost"]["cells"]:
        metrics = cell["methods"].get(method)
        if metrics and metrics.get("status") != "oom":
            x.append(int(cell["prefix_length"]))
            y.append(float(extractor(metrics)))
    return x, y


def draw_timing(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    markers = {"target_native": "o", "direct": "s", "ridge_mapped": "^", "optimized_mapped": "D"}
    for method in METHODS:
        x, y = series(summary, method, lambda m: m["e2e"]["p50_ms"])
        axes[0].plot(x, y, marker=markers[method], linewidth=2.4, color=COLORS[method], label=LABELS[method])
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([128, 512, 2048, 4096, 8192, 16384], ["128", "512", "2K", "4K", "8K", "16K"])
    axes[0].set_xlabel("Prefix tokens")
    axes[0].set_ylabel("Cold end-to-end TTFT p50 (ms)")
    axes[0].set_title("End-to-end time")
    axes[0].legend(ncol=2)
    axes[0].annotate("Ridge + NN: OOM", xy=(16384, 930), xytext=(10500, 1500), arrowprops={"arrowstyle": "->", "color": "#C43C39"}, color="#C43C39", fontweight="bold")

    for method in ("direct", "ridge_mapped", "optimized_mapped"):
        x, y = series(summary, method, lambda m: m["absolute_ms_saved_vs_target_native_p50"])
        axes[1].plot(x, y, marker=markers[method], linewidth=2.4, color=COLORS[method], label=LABELS[method])
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([128, 512, 2048, 4096, 8192, 16384], ["128", "512", "2K", "4K", "8K", "16K"])
    axes[1].set_xlabel("Prefix tokens")
    axes[1].set_ylabel("Milliseconds saved vs 32B prefill, p50")
    axes[1].set_title("Savings grow rapidly with prefix length")
    axes[1].legend()
    fig.suptitle("Qwen3 8B → 32B: split-H100 cold TTFT", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "02-time-saved")


def draw_cost(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    markers = {"target_native": "o", "direct": "s", "ridge_mapped": "^", "optimized_mapped": "D"}
    for method in METHODS:
        x, y = series(summary, method, lambda m: m["active_compute_cost"]["dollars_per_1000_requests_mean"])
        axes[0].plot(x, y, marker=markers[method], linewidth=2.4, color=COLORS[method], label=LABELS[method])
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([128, 512, 2048, 4096, 8192, 16384], ["128", "512", "2K", "4K", "8K", "16K"])
    axes[0].set_xlabel("Prefix tokens")
    axes[0].set_ylabel("Active compute USD / 1,000 requests")
    axes[0].set_title("Measured GPU-seconds × $3.50/H100-hour")
    axes[0].legend(ncol=2)

    cell8 = next(cell for cell in summary["timing_cost"]["cells"] if cell["prefix_length"] == 8192)
    active = [cell8["methods"][method]["active_compute_cost"]["dollars_per_1000_requests_mean"] for method in METHODS]
    reserved = [cell8["methods"][method]["reserved_capacity_cost"]["dollars_per_1000_requests_mean"] for method in METHODS]
    x = np.arange(len(METHODS))
    width = 0.36
    axes[1].bar(x - width / 2, active, width, label="Active compute", color=[COLORS[m] for m in METHODS])
    axes[1].bar(x + width / 2, reserved, width, label="Reserved capacity", color=[COLORS[m] for m in METHODS], alpha=0.45, hatch="//")
    axes[1].set_xticks(x, [LABELS[m] for m in METHODS], rotation=14)
    axes[1].set_ylabel("USD / 1,000 requests")
    axes[1].set_title("8K cost under two accounting views")
    axes[1].legend()
    fig.suptitle("Qwen3 8B → 32B: prefill cost", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "03-cost-saved")


def table_timing(summary: dict[str, Any]) -> str:
    lines = ["| Prefix | Method | p50 ms | p95 ms | Mean ms | Saved ms | Speedup |", "|---:|---|---:|---:|---:|---:|---:|"]
    for cell in summary["timing_cost"]["cells"]:
        for method in METHODS:
            metrics = cell["methods"].get(method)
            if not metrics:
                continue
            if metrics.get("status") == "oom":
                lines.append(f"| {cell['prefix_length']:,} | {LABELS[method]} | OOM | OOM | OOM | OOM | OOM |")
                continue
            e2e = metrics["e2e"]
            lines.append(
                f"| {cell['prefix_length']:,} | {LABELS[method]} | {e2e['p50_ms']:.1f} | {e2e['p95_ms']:.1f} | {e2e['mean_ms']:.1f} | "
                f"{metrics['absolute_ms_saved_vs_target_native_p50']:+.1f} | {metrics['speedup_vs_target_native_p50']:.2f}× |"
            )
    return "\n".join(lines)


def table_cost(summary: dict[str, Any]) -> str:
    lines = ["| Prefix | Method | Active $/1K | Reserved $/1K | Total GPU-s mean | Transferred GiB |", "|---:|---|---:|---:|---:|---:|"]
    for cell in summary["timing_cost"]["cells"]:
        for method in METHODS:
            metrics = cell["methods"].get(method)
            if not metrics or metrics.get("status") == "oom":
                continue
            lines.append(
                f"| {cell['prefix_length']:,} | {LABELS[method]} | {metrics['active_compute_cost']['dollars_per_1000_requests_mean']:.4f} | "
                f"{metrics['reserved_capacity_cost']['dollars_per_1000_requests_mean']:.4f} | {metrics['total_gpu_seconds_per_request_mean']:.4f} | "
                f"{metrics['transferred_bytes'] / 2**30:.3f} |"
            )
    return "\n".join(lines)


def write_report(summary: dict[str, Any]) -> None:
    quality_rows = summary["quality"]["rows"]
    qlines = ["| Method | KL32 ↓ | SE | Top-1 agreement ↑ | Gate |", "|---|---:|---:|---:|---|"]
    for row in quality_rows:
        gate = "reference" if row["method"] == "target_native" else ("PASS" if summary["quality"]["checks"][row["method"]]["passed"] else "FAIL")
        qlines.append(f"| {LABELS[row['method']]} | {row['kl32']:.3f} | {row['kl32_se']:.3f} | {row['top1']:.1%} | {gate} |")

    latency_be = summary["timing_cost"]["break_even_latency_tokens"]
    cost_be = summary["timing_cost"]["break_even_active_cost_tokens"]
    report = f"""# Qwen3 8B → 32B KV-cache transfer results

**Conclusion: REJECT for quality.** The experiment found large time and cost savings at long prefixes, but none of the transfer arms preserved enough target-model behavior under the frozen quality gates.

## What each label means

- **Target (32B prefill):** directly prefill the final 32B model. This is the quality reference.
- **Direct layer copy:** copy the 8B cache without a learned feature map. Because depth differs (36 → 64 layers), each target layer takes the nearest normalized source layer.
- **Ridge:** map the 8B cache with the selected ridge mapper, `k=1`.
- **Ridge + NN:** apply a rank-8 linear residual NN on top of ridge, checkpoint step 40, scale 0.75.

## Provenance

- Source: `Qwen/Qwen3-8B` at `{summary['models']['source']['revision']}`
- Target: `Qwen/Qwen3-32B` at `{summary['models']['target']['revision']}`
- Parameters: 8,190,735,360 → 32,762,123,264
- Layers: 36 → 64; KV heads: 8 → 8; head dimension: 128 → 128
- Both advertise 40,960-token context; tokenizer assets were byte-identical.
- Hardware: two NVIDIA H100 80GB GPUs; BF16; source on GPU 0 and target on GPU 1.

## Mapper selection

The frozen ridge sweep tested `k=1,2,4` on eight selection prompts. `k=1` won with mean next-token NLL 5.823 and attention-output cosine 0.281. `k=2` degraded to NLL 16.938 and cosine 0.020. `k=4` was invalid because its first selection sample produced non-finite NLL. The residual validation sweep selected rank 8 and scale 0.75 over rank 4.

## Quality retained

Quality uses 12 frozen WikiText test chunks and compares each transferred cache with native 32B behavior over a 32-token target-greedy forced rollout. Lower KL32 and higher top-1 agreement are better. Frozen acceptance required KL32 ≤ 0.20 and top-1 ≥ 75%.

{chr(10).join(qlines)}

![Held-out quality](figures/01-quality-retention.png)

The learned residual slightly improved ridge on final KL32 (3.803 → 3.719), but both were worse than direct layer copy (2.574). Direct preserved 41.7% top-1 behavior; ridge preserved 27.6%; ridge + NN preserved 28.1%. This is a decisive quality failure, not a borderline result.

## Time saved

These are cold end-to-end TTFT measurements. Transfer paths include 8B source prefill, device transfer, mapping where applicable, cache injection, synchronization, and the first 32B token. Every completed cell uses 10 warmups and 30 repetitions.

- Ridge + NN latency break-even: about **{latency_be['optimized_mapped']:.0f} tokens**.
- At 8K: target = 1,235.5 ms, ridge + NN = 472.5 ms, saving **763.0 ms ({1235.474 / 472.496:.2f}× speedup)**.
- At 16K: target = 2,864.4 ms, ridge = 919.9 ms; ridge + NN exceeded target-GPU memory during residual application.

{table_timing(summary)}

![Time saved](figures/02-time-saved.png)

## Cost saved

Dollar estimates use measured mean GPU-seconds and a configurable **$3.50 per H100-hour**. Active compute sums attributed source and target active time. Reserved capacity charges both GPUs for the full request wall time.

- Ridge + NN active-cost break-even: about **{cost_be['optimized_mapped']:.0f} tokens**.
- At 8K active compute: target = $1.1999/1K requests; ridge + NN = $0.4594/1K, saving about **61.7%**.
- At 16K active compute: target = $2.7848/1K; ridge = $0.8944/1K, saving about **67.9%**. Ridge + NN is unavailable at 16K on this 80GB target GPU.

{table_cost(summary)}

![Cost saved](figures/03-cost-saved.png)

## Decision

**Reject this 8B → 32B mapper for deployment.** The economics are attractive at long prefixes, but the transferred state does not preserve the 32B model's behavior. The larger size and depth gap makes the cache transformation substantially more underdetermined than the earlier width-pruned 4B → 8B sibling case. A future attempt should use architecture-aligned distillation, richer nonlinear maps, more calibration data, or a source model explicitly trained to export target-compatible KV state.

## Limitations

{chr(10).join(f'- {item}' for item in summary['limitations'])}

## Reproduction

See `../reproduction/COMMANDS.md`. Raw JSON, sample hashes, selection diagnostics, checkpoint hash, logs, figures, and a repository-wide `SHA256SUMS` are included in this directory.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")


def write_hashes() -> None:
    paths = sorted(path for path in ROOT.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    lines = [f"{sha256(path)}  {path.relative_to(ROOT)}" for path in paths]
    (ROOT / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_plots()
    summary = build_summary()
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    draw_quality(summary)
    draw_timing(summary)
    draw_cost(summary)
    write_report(summary)
    write_hashes()
    print(json.dumps({"summary": str(SUMMARY), "report": str(REPORT), "figures": 3, "conclusion": summary["conclusion"]}, sort_keys=True))


if __name__ == "__main__":
    main()
