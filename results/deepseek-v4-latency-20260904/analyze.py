#!/usr/bin/env python3
"""Analyze the DeepSeek V4 DSpark confirmation and prefix-cache experiments."""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIRM = ROOT / "e04-confirmation-w3-vs-w7"
PREFIX = ROOT / "e06-prefix-cache-corrected-w7"
PREFIX_LOAD = ROOT / "e08-prefix-cache-load-w7"
PREFIX_PREWARM = ROOT / "e10-dp-rank-prefix-prewarm-w7"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def load(path: Path):
    return json.loads(path.read_text())


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[max(0, min(len(values) - 1, math.ceil(len(values) * q) - 1))]


def profile_row(payload: dict, profile: str, concurrency: int) -> dict:
    return next(x for x in payload["profiles"] if x["profile"] == profile and x["concurrency"] == concurrency)


def counter_delta(directory: Path) -> dict[str, float]:
    result = {}
    for metric in ("num_drafts_total", "num_draft_tokens_total", "num_accepted_tokens_total"):
        values = []
        for name in ("spec-before.txt", "spec-after.txt"):
            text = (directory / name).read_text()
            values.append(
                sum(
                    float(v)
                    for v in re.findall(
                        rf"vllm:spec_decode_{metric}\{{[^\n]*\}} ([0-9.e+-]+)", text
                    )
                )
            )
        result[metric] = values[1] - values[0]
    result["acceptance_ratio"] = result["num_accepted_tokens_total"] / result["num_draft_tokens_total"]
    result["accepted_per_cycle"] = result["num_accepted_tokens_total"] / result["num_drafts_total"]
    return result


profiles = [
    ("short", 1, "Short C1"),
    ("long", 1, "13K prefill C1"),
    ("long", 8, "13K prefill C8"),
    ("long", 16, "13K prefill C16"),
    ("decode", 8, "Decode C8"),
    ("decode", 16, "Decode C16"),
    ("mixed-long", 16, "Mixed long"),
    ("mixed-short", 16, "Mixed short"),
]
summary: dict = {"confirmation": {}, "prefix_cache": {}, "prefix_cache_load": {}}

for variant in ("w3", "w7"):
    rounds = [load(p) for p in sorted((CONFIRM / variant).glob("production-r*.json"))]
    variant_summary = {"profiles": {}, "fixed_decode": {}, "speculation": counter_delta(CONFIRM / variant)}
    for profile, concurrency, label in profiles:
        rows = [profile_row(d, profile, concurrency) for d in rounds]
        variant_summary["profiles"][label] = {
            "completion_tokens_per_s": [r["completion_tokens_per_s"] for r in rows],
            "completion_tokens_per_s_median": statistics.median(r["completion_tokens_per_s"] for r in rows),
            "ttft_p50_s": [r["ttft_p50_s"] for r in rows],
            "ttft_p50_s_median": statistics.median(r["ttft_p50_s"] for r in rows),
            "wall_p50_s": [r["wall_p50_s"] for r in rows],
            "wall_p50_s_median": statistics.median(r["wall_p50_s"] for r in rows),
        }
    for concurrency in (1, 8):
        files = sorted((CONFIRM / variant).glob(f"fixed-c{concurrency}-r*.json"))
        payloads = [load(p) for p in files]
        rows = [row for d in payloads for row in d["rows"] if row["ok"]]
        compliant = [
            row
            for row in rows
            if row["response_text"].split() == ["latency"] * 64
        ]
        variant_summary["fixed_decode"][f"c{concurrency}"] = {
            "round_wall_p50_ms": [d["summaries"]["wall_ms"]["p50"] for d in payloads],
            "round_decode_tps_p50": [d["summaries"]["decode_tokens_per_second_after_first"]["p50"] for d in payloads],
            "wall_p50_ms_median": statistics.median(d["summaries"]["wall_ms"]["p50"] for d in payloads),
            "decode_tps_p50_median": statistics.median(
                d["summaries"]["decode_tokens_per_second_after_first"]["p50"] for d in payloads
            ),
            "instruction_exact": len(compliant),
            "request_count": len(rows),
        }
    summary["confirmation"][variant] = variant_summary

for group, names in {"cold_unique_salt": ["bust-r1.json", "bust-r2.json"], "warm_shared_salt": ["reuse-r1.json", "reuse-r2.json"]}.items():
    rows = [row for name in names for row in load(PREFIX / name)["rows"] if row["ok"]]
    ttft = [float(row["ttft_ms"]) for row in rows]
    wall = [float(row["wall_ms"]) for row in rows]
    hashes = {(row["response_sha256"], row["reasoning_sha256"]) for row in rows}
    summary["prefix_cache"][group] = {
        "request_count": len(rows),
        "ttft_p50_ms": statistics.median(ttft),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "wall_p50_ms": statistics.median(wall),
        "wall_p95_ms": percentile(wall, 0.95),
        "exact_hash_groups": len(hashes),
    }

cold = summary["prefix_cache"]["cold_unique_salt"]
warm = summary["prefix_cache"]["warm_shared_salt"]
summary["prefix_cache"]["improvement"] = {
    "ttft_reduction_percent": 100 * (1 - warm["ttft_p50_ms"] / cold["ttft_p50_ms"]),
    "ttft_speedup": cold["ttft_p50_ms"] / warm["ttft_p50_ms"],
    "wall_reduction_percent": 100 * (1 - warm["wall_p50_ms"] / cold["wall_p50_ms"]),
    "wall_speedup": cold["wall_p50_ms"] / warm["wall_p50_ms"],
}


def successful_rows(paths: list[Path]) -> list[dict]:
    return [row for path in paths for row in load(path)["rows"] if row["ok"]]


for group, paths in {
    "cold_unique_salt_c8": sorted(PREFIX_LOAD.glob("long-c8-bust-r*.json")),
    "dp_rank_prewarmed_c8": sorted(PREFIX_PREWARM.glob("warm-c8-*.json")),
}.items():
    rows = successful_rows(paths)
    ttft = [float(row["ttft_ms"]) for row in rows]
    wall = [float(row["wall_ms"]) for row in rows]
    summary["prefix_cache_load"][group] = {
        "request_count": len(rows),
        "ttft_p50_ms": statistics.median(ttft),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "ttft_max_ms": max(ttft),
        "wall_p50_ms": statistics.median(wall),
        "exact_hash_groups": len(
            {(row["response_sha256"], row["reasoning_sha256"]) for row in rows}
        ),
    }

cold_load = summary["prefix_cache_load"]["cold_unique_salt_c8"]
warm_load = summary["prefix_cache_load"]["dp_rank_prewarmed_c8"]
summary["prefix_cache_load"]["improvement"] = {
    "ttft_reduction_percent": 100
    * (1 - warm_load["ttft_p50_ms"] / cold_load["ttft_p50_ms"]),
    "ttft_speedup": cold_load["ttft_p50_ms"] / warm_load["ttft_p50_ms"],
    "wall_reduction_percent": 100
    * (1 - warm_load["wall_p50_ms"] / cold_load["wall_p50_ms"]),
    "wall_speedup": cold_load["wall_p50_ms"] / warm_load["wall_p50_ms"],
}

(CONFIRM / "summary.json").write_text(json.dumps(summary["confirmation"], indent=2, sort_keys=True) + "\n")
(PREFIX / "summary.json").write_text(json.dumps(summary["prefix_cache"], indent=2, sort_keys=True) + "\n")
(PREFIX_PREWARM / "summary.json").write_text(
    json.dumps(summary["prefix_cache_load"], indent=2, sort_keys=True) + "\n"
)
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold", "figure.facecolor": "white"})
colors = {"w3": "#60a5fa", "w7": "#111827"}

# Throughput confirmation, split so decode-heavy bars do not flatten other profiles.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
for ax, selected, title in [
    (axes[0], profiles[:4] + profiles[6:], "Interactive, prefill, and mixed throughput"),
    (axes[1], profiles[4:6], "Decode-heavy aggregate throughput"),
]:
    labels = [x[2] for x in selected]
    x = np.arange(len(labels))
    width = 0.36
    for offset, variant in [(-width / 2, "w3"), (width / 2, "w7")]:
        vals = [summary["confirmation"][variant]["profiles"][label]["completion_tokens_per_s_median"] for label in labels]
        ax.bar(x + offset, vals, width, label=f"DSpark {variant}", color=colors[variant])
    ax.set_title(title)
    ax.set_ylabel("Output tokens / second (median of 3 rounds)")
    ax.set_xticks(x, labels, rotation=28, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
fig.suptitle("DeepSeek V4 Flash: held-out DSpark width confirmation")
fig.savefig(FIGURES / "dspark_confirmation_throughput.png", dpi=220)
plt.close(fig)

# Fixed-output wall latency with min/max round error bars.
fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
labels = ["Serial fixed decode", "Concurrency 8 fixed decode"]
x = np.arange(2)
width = 0.34
for offset, variant in [(-width / 2, "w3"), (width / 2, "w7")]:
    arrays = [summary["confirmation"][variant]["fixed_decode"][f"c{c}"]["round_wall_p50_ms"] for c in (1, 8)]
    vals = [statistics.median(a) for a in arrays]
    lower = [v - min(a) for v, a in zip(vals, arrays)]
    upper = [max(a) - v for v, a in zip(vals, arrays)]
    ax.bar(x + offset, vals, width, label=f"DSpark {variant}", color=colors[variant], yerr=[lower, upper], capsize=4)
ax.set_title("Fixed 64-word output latency, 3 repeated rounds")
ax.set_ylabel("Client wall time P50 (ms), lower is better")
ax.set_xticks(x, labels)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)
fig.savefig(FIGURES / "fixed_decode_latency.png", dpi=220)
plt.close(fig)

# Prefix-cache TTFT and wall latency.
fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
labels = ["Cold, unique cache salt", "Warm, shared cache salt"]
x = np.arange(2)
width = 0.34
p50s = [cold["ttft_p50_ms"], warm["ttft_p50_ms"]]
p95s = [cold["ttft_p95_ms"], warm["ttft_p95_ms"]]
ax.bar(x - width / 2, p50s, width, label="TTFT P50", color="#f97316")
ax.bar(x + width / 2, [cold["wall_p50_ms"], warm["wall_p50_ms"]], width, label="Wall P50", color="#0f766e")
ax.scatter(x - width / 2, p95s, marker="D", color="#7c2d12", label="TTFT P95", zorder=3)
ax.set_title("DeepSeek V4 Flash, 13,338-token repeated prefix")
ax.set_ylabel("Client latency (ms), lower is better")
ax.set_xticks(x, labels)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)
ax.text(0.5, 0.92, f"{summary['prefix_cache']['improvement']['ttft_speedup']:.2f}× faster TTFT", transform=ax.transAxes, ha="center", fontweight="bold")
fig.savefig(FIGURES / "prefix_cache_latency.png", dpi=220)
plt.close(fig)

# Prefix-cache latency under concurrent load after each DP rank is explicitly primed.
fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
labels = ["Cold, unique salts\nC8", "All 4 DP caches primed\nC8"]
x = np.arange(2)
width = 0.34
ax.bar(
    x - width / 2,
    [cold_load["ttft_p50_ms"], warm_load["ttft_p50_ms"]],
    width,
    label="TTFT P50",
    color="#f97316",
)
ax.bar(
    x + width / 2,
    [cold_load["wall_p50_ms"], warm_load["wall_p50_ms"]],
    width,
    label="Wall P50",
    color="#0f766e",
)
ax.scatter(
    x - width / 2,
    [cold_load["ttft_p95_ms"], warm_load["ttft_p95_ms"]],
    marker="D",
    color="#7c2d12",
    label="TTFT P95",
    zorder=3,
)
ax.set_title("DeepSeek V4 Flash, 13,338-token prefix at concurrency 8")
ax.set_ylabel("Client latency (ms), lower is better")
ax.set_xticks(x, labels)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)
ax.text(
    0.5,
    0.92,
    f"{summary['prefix_cache_load']['improvement']['ttft_speedup']:.2f}× faster TTFT",
    transform=ax.transAxes,
    ha="center",
    fontweight="bold",
)
fig.savefig(FIGURES / "prefix_cache_concurrent_latency.png", dpi=220)
plt.close(fig)

print(json.dumps(summary, indent=2, sort_keys=True))
