#!/usr/bin/env python3
"""Recompute the final B1 acceptance summary and three paper-style figures."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "final-rank2t100-repair256-k32-4prompt-r3.json"
TARGET_NLL = ROOT / "rank2t100-target-nll.json"
PROVENANCE = ROOT / "provenance.json"
VALIDATION_LOG = ROOT / "validation.log"
FIGURES = ROOT / "figures"
SUMMARY = ROOT / "summary.json"

DISPLAY_NAMES = {
    "native_draft_greedy": "Native 8B",
    "mapped_cache_approximate_speculative": "Mapped 8B→32B",
    "native_target_greedy": "Native 32B-FP8",
}
COLORS = {
    "native_draft_greedy": "#377eb8",
    "mapped_cache_approximate_speculative": "#d95f02",
    "native_target_greedy": "#4d4d4d",
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def decode_compute_tps(row: dict[str, Any], token_count: int) -> float:
    phase = row["phase_timings_ms"]
    if row["arm"] in {"native_draft_greedy", "native_target_greedy"}:
        decode_ms = float(phase["target_decode"])
    else:
        initialization = sum(
            float(phase.get(name, 0.0))
            for name in (
                "cache_source_prefill_ms",
                "cache_transfer_and_map_ms",
                "repair_suffix_decode_ms",
                "boundary_decode_ms",
            )
        )
        decode_ms = float(row["total_latency_ms"]) - initialization
    return 1000.0 * token_count / decode_ms


def aggregate() -> dict[str, Any]:
    payload = load(FINAL)
    target_nll = load(TARGET_NLL)
    rows = payload["results"]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)

    native8 = {
        (row["prompt_index"], row["repetition"]): row["token_ids"]
        for row in by_arm["native_draft_greedy"]
    }
    arms: dict[str, Any] = {}
    for arm in DISPLAY_NAMES:
        arm_rows = by_arm[arm]
        metrics: dict[str, Any] = {
            "run_count": len(arm_rows),
            "ttft_ms_median": median([float(row["ttft_ms"]) for row in arm_rows]),
            "total_latency_ms_median": median(
                [float(row["total_latency_ms"]) for row in arm_rows]
            ),
            "effective_request_tps_median": median(
                [float(row["committed_tokens_per_second"]) for row in arm_rows]
            ),
            "decode_compute_tps_median": median(
                [decode_compute_tps(row, payload["max_new_tokens"]) for row in arm_rows]
            ),
            "native_32b_exact_runs": sum(
                bool(row["output_equal_native"]) for row in arm_rows
            ),
        }
        if arm == "mapped_cache_approximate_speculative":
            accepted = sum(int(row["draft_accepted"]) for row in arm_rows)
            proposed = sum(int(row["draft_proposed"]) for row in arm_rows)
            metrics.update(
                {
                    "native_8b_exact_runs": sum(
                        row["token_ids"]
                        == native8[(row["prompt_index"], row["repetition"])]
                        for row in arm_rows
                    ),
                    "accepted_proposals": accepted,
                    "proposed_tokens": proposed,
                    "proposal_acceptance": accepted / proposed,
                    "verifier_forward_calls": sum(
                        int(row["verifier_forward_calls"]) for row in arm_rows
                    ),
                    "bonus_tokens": sum(int(row["bonus_tokens"]) for row in arm_rows),
                }
            )
        arms[arm] = metrics

    nll_by_arm = target_nll["summary"]
    for arm in DISPLAY_NAMES:
        arms[arm]["target_nll"] = nll_by_arm[arm]["macro_mean_target_nll"]
        arms[arm]["target_perplexity"] = nll_by_arm[arm]["macro_mean_target_perplexity"]

    per_prompt = []
    for prompt_index in range(payload["prompt_count"]):
        prompt_rows = {
            arm: [row for row in by_arm[arm] if row["prompt_index"] == prompt_index]
            for arm in DISPLAY_NAMES
        }
        medians = {
            arm: median([float(row["total_latency_ms"]) for row in arm_rows])
            for arm, arm_rows in prompt_rows.items()
        }
        per_prompt.append(
            {
                "prompt_index": prompt_index,
                "mapped_speedup_vs_native_32b": medians["native_target_greedy"]
                / medians["mapped_cache_approximate_speculative"],
                "mapped_speed_ratio_vs_native_8b": medians["native_draft_greedy"]
                / medians["mapped_cache_approximate_speculative"],
            }
        )

    mapped = arms["mapped_cache_approximate_speculative"]
    native8_metrics = arms["native_draft_greedy"]
    native32_metrics = arms["native_target_greedy"]
    return {
        "schema_version": "kv-transfer-high-tps-b1-summary/v1",
        "status": "complete",
        "method": {
            "source_and_draft": "Qwen/Qwen3-8B",
            "mapped_verifier": "Qwen/Qwen3-32B-FP8",
            "mapping": "50/50 direct-plus-ridge KV with 256-token exact target suffix repair",
            "decoding": "k=32, mapped/draft confidence ratio 100, draft-top-2 override guard, known-mismatch bypass, bonus commits",
            "hardware": "2x NVIDIA H100 80GB",
        },
        "inputs": {
            "timing": {"path": FINAL.name, "sha256": sha256(FINAL)},
            "target_nll": {"path": TARGET_NLL.name, "sha256": sha256(TARGET_NLL)},
            "provenance": {
                "path": PROVENANCE.name,
                "sha256": sha256(PROVENANCE),
            },
            "validation": {
                "path": VALIDATION_LOG.name,
                "sha256": sha256(VALIDATION_LOG),
            },
        },
        "prompt_count": payload["prompt_count"],
        "repetitions": payload["repetitions"],
        "max_new_tokens": payload["max_new_tokens"],
        "arms": arms,
        "headline": {
            "decode_tps_ratio_vs_native_8b": mapped["decode_compute_tps_median"]
            / native8_metrics["decode_compute_tps_median"],
            "effective_tps_speedup_vs_native_32b": mapped[
                "effective_request_tps_median"
            ]
            / native32_metrics["effective_request_tps_median"],
            "total_latency_reduction_vs_native_32b": 1
            - mapped["total_latency_ms_median"]
            / native32_metrics["total_latency_ms_median"],
            "ttft_reduction_vs_native_32b": 1
            - mapped["ttft_ms_median"] / native32_metrics["ttft_ms_median"],
            "target_nll_reduction_vs_native_8b": 1
            - mapped["target_nll"] / native8_metrics["target_nll"],
        },
        "per_prompt": per_prompt,
        "metric_definitions": {
            "effective_request_tps": "generated tokens divided by complete request wall time, including cache initialization",
            "decode_compute_tps": "64 requested output tokens divided by post-initialization decode work; mapped decoding includes its first verified block, while each native arm performs 63 post-prefill decode advances",
            "target_nll": "mean per-token NLL of saved free-running continuations under the pinned native 32B-FP8 target; lower is better",
            "ttft": "wall time until the first k=32 proposal block is verified",
        },
        "limitations": [
            "The timing set contains four 8K-token prompts and three repetitions per prompt.",
            "Target NLL uses the four unique continuations from the single-repetition policy-selection run and is a model-relative proxy, not human evaluation.",
            "The mapped verifier is approximate and is not authoritative native-32B decoding.",
            "Two H100s are used by the mapped method versus one H100 for each native baseline.",
        ],
    }


def configure_plotting() -> Any:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    FIGURES.mkdir(exist_ok=True)
    return plt


def make_figures(summary: dict[str, Any]) -> None:
    plt = configure_plotting()
    arms = summary["arms"]

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    for arm in DISPLAY_NAMES:
        metrics = arms[arm]
        ax.scatter(
            metrics["ttft_ms_median"],
            metrics["decode_compute_tps_median"],
            s=58,
            color=COLORS[arm],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ax.annotate(
            DISPLAY_NAMES[arm],
            (metrics["ttft_ms_median"], metrics["decode_compute_tps_median"]),
            xytext=(6, 5),
            textcoords="offset points",
        )
    ax.set_title("Latency–throughput frontier")
    ax.set_xlabel("Time to first verified token (ms; lower is better)")
    ax.set_ylabel("Decode-compute throughput (tokens/s; higher is better)")
    ax.grid(True, color="#dddddd", linewidth=0.7)
    fig.subplots_adjust(bottom=0.22)
    fig.text(
        0.5,
        0.04,
        "Four 8K-token prompts, three repetitions; points show run medians.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(
        FIGURES / "figure_1_latency_throughput.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    for arm in DISPLAY_NAMES:
        metrics = arms[arm]
        ax.scatter(
            metrics["target_nll"],
            metrics["decode_compute_tps_median"],
            s=58,
            color=COLORS[arm],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ax.annotate(
            DISPLAY_NAMES[arm],
            (metrics["target_nll"], metrics["decode_compute_tps_median"]),
            xytext=(6, 5),
            textcoords="offset points",
        )
    ax.set_title("Quality–throughput frontier")
    ax.set_xlabel("Native-32B continuation NLL (lower is better)")
    ax.set_ylabel("Decode-compute throughput (tokens/s; higher is better)")
    ax.grid(True, color="#dddddd", linewidth=0.7)
    fig.subplots_adjust(bottom=0.22)
    fig.text(
        0.5,
        0.04,
        "Target NLL on four saved continuations; throughput is the 12-run median.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(
        FIGURES / "figure_2_quality_throughput.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    prompts = [row["prompt_index"] + 1 for row in summary["per_prompt"]]
    ax.plot(
        prompts,
        [row["mapped_speedup_vs_native_32b"] for row in summary["per_prompt"]],
        marker="o",
        color=COLORS["mapped_cache_approximate_speculative"],
        label="vs native 32B-FP8",
    )
    ax.plot(
        prompts,
        [row["mapped_speed_ratio_vs_native_8b"] for row in summary["per_prompt"]],
        marker="s",
        color=COLORS["native_draft_greedy"],
        label="vs native 8B",
    )
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_title("End-to-end speed by prompt")
    ax.set_xlabel("8K-token prompt")
    ax.set_ylabel("Baseline latency / mapped latency (>1 is faster)")
    ax.set_xticks(prompts)
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.legend(frameon=False)
    fig.subplots_adjust(bottom=0.22)
    fig.text(
        0.5,
        0.04,
        "Per-prompt ratios use median total latency over three repetitions.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(FIGURES / "figure_3_prompt_speedup.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    summary = aggregate()
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    make_figures(summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
