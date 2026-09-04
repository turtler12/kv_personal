#!/usr/bin/env python3
"""Analyze the DeepSeek V4 exact KV-transfer campaign and render figures."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def load_rows(directory: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((ROOT / directory).glob("*.json")):
        payload = json.loads(path.read_text())
        if "rows" not in payload or "configuration" not in payload:
            continue
        for row in payload["rows"]:
            item = dict(row)
            item["source_file"] = path.name
            item["configuration"] = payload["configuration"]
            rows.append(item)
    return rows


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(len(ordered) * q) - 1))]


def step_from_name(name: str) -> int:
    return int(name.split("step", 1)[1].split("-", 1)[0])


baseline = load_rows("e00-cross-rank-baseline")
heldout = load_rows("e05-lmcache-heldout-serial")
long_exact = load_rows("e03-lmcache-long-fixed-exactness")
c8_cold_warm = load_rows("e04-lmcache-c8-cold-warm")
c8_exact = load_rows("e06-lmcache-heldout-c8-exact")
restored_exact = load_rows("e09-restored-allrank")
timeout10_exact = load_rows("e10-timeout10-allrank")
failure30 = load_rows("e07-recompute-failure-recovery")
failure10 = load_rows("e11-timeout10-failure")
final_acceptance = load_rows("e12-final-acceptance")

baseline_other = [r["ttft_ms"] for r in baseline if step_from_name(r["source_file"]) in (1, 2, 3)]
baseline_local = [r["ttft_ms"] for r in baseline if step_from_name(r["source_file"]) == 4]
heldout_cold = [r["ttft_ms"] for r in heldout if step_from_name(r["source_file"]) == 0]
heldout_transfer = [r["ttft_ms"] for r in heldout if step_from_name(r["source_file"]) in (1, 2, 3)]

cold_wave = [
    r["ttft_ms"]
    for r in c8_cold_warm
    if "-cold-c8" in r["source_file"] and r["request_index"] < 8
]
warm_wave = [r["ttft_ms"] for r in c8_cold_warm if "-warm-c8" in r["source_file"]]

all_exact_rows = (
    heldout
    + long_exact
    + c8_exact
    + restored_exact
    + timeout10_exact
    + final_acceptance
)
response_pairs = {(r["response_sha256"], r["reasoning_sha256"]) for r in all_exact_rows}
profile_hash_groups: dict[str, set[tuple[str, str]]] = {}
for row in all_exact_rows:
    profile = row["configuration"]["profile"]
    profile_hash_groups.setdefault(profile, set()).add(
        (row["response_sha256"], row["reasoning_sha256"])
    )
long_tokens = [r["usage"]["completion_tokens"] for r in long_exact]
c8_long_rows = [r for r in c8_exact if "-load-c8" in r["source_file"]]
restored_transfer = [
    r["ttft_ms"] for r in restored_exact if "-r0.json" not in r["source_file"]
]
timeout10_transfer = [
    r["ttft_ms"] for r in timeout10_exact if "-r0.json" not in r["source_file"]
]
timeout10_cold = [
    r["ttft_ms"] for r in timeout10_exact if "-r0.json" in r["source_file"]
]
failure30_ttft = [
    r["ttft_ms"] for r in failure30 if r["source_file"] == "cache-down-recompute.json"
]
failure10_ttft = [r["ttft_ms"] for r in failure10]
final_serial_transfer = [
    r["ttft_ms"]
    for r in final_acceptance
    if r["source_file"] in {"final-r1.json", "final-r2.json", "final-r3.json"}
]
final_c8 = [r["ttft_ms"] for r in final_acceptance if r["source_file"] == "final-c8.json"]

summary = {
    "schema_version": 1,
    "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "runtime": "vLLM 0.25.0, DP4 x TP2, FP8 KV, DSpark width 7",
    "serial": {
        "baseline_other_dp_recompute_ms": {
            "n": len(baseline_other),
            "median": statistics.median(baseline_other),
            "p95": percentile(baseline_other, 0.95),
        },
        "lmcache_heldout_cold_ms": {
            "n": len(heldout_cold),
            "median": statistics.median(heldout_cold),
            "p95": percentile(heldout_cold, 0.95),
        },
        "lmcache_heldout_transfer_ms": {
            "n": len(heldout_transfer),
            "median": statistics.median(heldout_transfer),
            "p95": percentile(heldout_transfer, 0.95),
        },
        "baseline_local_hbm_hit_ms": {
            "n": len(baseline_local),
            "median": statistics.median(baseline_local),
            "p95": percentile(baseline_local, 0.95),
        },
        "transfer_speedup_vs_candidate_cold": statistics.median(heldout_cold)
        / statistics.median(heldout_transfer),
        "transfer_ttft_reduction_vs_candidate_cold": 1
        - statistics.median(heldout_transfer) / statistics.median(heldout_cold),
        "transfer_speedup_vs_baseline_other_dp": statistics.median(baseline_other)
        / statistics.median(heldout_transfer),
        "transfer_ttft_reduction_vs_baseline_other_dp": 1
        - statistics.median(heldout_transfer) / statistics.median(baseline_other),
    },
    "concurrency_8": {
        "cold_first_wave_ms": {
            "n": len(cold_wave),
            "median": statistics.median(cold_wave),
            "p95": percentile(cold_wave, 0.95),
        },
        "shared_cache_warm_ms": {
            "n": len(warm_wave),
            "median": statistics.median(warm_wave),
            "p95": percentile(warm_wave, 0.95),
        },
        "warm_speedup": statistics.median(cold_wave) / statistics.median(warm_wave),
        "warm_ttft_reduction": 1 - statistics.median(warm_wave) / statistics.median(cold_wave),
        "heldout_fixed_decode_ms": {
            "n": len(c8_long_rows),
            "median": statistics.median(r["ttft_ms"] for r in c8_long_rows),
            "p95": percentile([r["ttft_ms"] for r in c8_long_rows], 0.95),
        },
    },
    "exactness": {
        "checked_rows": len(all_exact_rows),
        "response_reasoning_hash_groups_total": len(response_pairs),
        "response_reasoning_hash_groups_by_profile": {
            profile: len(groups) for profile, groups in sorted(profile_hash_groups.items())
        },
        "all_rows_match_within_profile": all(len(groups) == 1 for groups in profile_hash_groups.values()),
        "long_fixed_decode_rows": len(long_exact),
        "long_fixed_decode_completion_tokens": sorted(set(long_tokens)),
        "heldout_c8_fixed_decode_rows": len(c8_long_rows),
    },
    "hardening": {
        "post_restart_all_rank_exact_rows": len(restored_exact),
        "post_restart_transfer_median_ms": statistics.median(restored_transfer),
        "timeout10_all_rank_exact_rows": len(timeout10_exact),
        "timeout10_transfer_median_ms": statistics.median(timeout10_transfer),
        "timeout10_cold_median_ms": statistics.median(timeout10_cold),
        "timeout30_cache_down_recompute_ms": failure30_ttft[0],
        "timeout10_cache_down_recompute_ms": failure10_ttft[0],
        "cache_down_fallback_speedup": failure30_ttft[0] / failure10_ttft[0],
        "final_acceptance_exact_rows": len(final_acceptance),
        "final_acceptance_transfer_median_ms": statistics.median(final_serial_transfer),
        "final_acceptance_c8_median_ms": statistics.median(final_c8),
    },
}
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

plt.style.use("seaborn-v0_8-whitegrid")
COLORS = ["#8c2d04", "#238b45", "#2b8cbe", "#756bb1"]

# Figure 1: distribution of the directly comparable serial paths.
fig, ax = plt.subplots(figsize=(10, 6))
groups = [baseline_other, heldout_cold, heldout_transfer, baseline_local]
labels = ["Other DP rank\nrecomputes", "LMCache service\ncold", "Shared CPU KV\ntransfer", "Local HBM\nhit"]
box = ax.boxplot(groups, patch_artist=True, widths=0.58, showfliers=True)
for patch, color in zip(box["boxes"], COLORS, strict=True):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
for index, values in enumerate(groups, start=1):
    offsets = [((i % 5) - 2) * 0.025 for i in range(len(values))]
    ax.scatter([index + x for x in offsets], values, color="black", s=24, alpha=0.65, zorder=3)
ax.set_xticks(range(1, 5), labels)
ax.set_ylabel("Client-observed TTFT (ms), lower is better")
ax.set_title("DeepSeek V4: exact 13,338-token prefix reuse across DP ranks")
ax.text(
    2.5,
    max(heldout_cold) * 0.96,
    f"{summary['serial']['transfer_speedup_vs_candidate_cold']:.2f}× faster\n"
    f"{100 * summary['serial']['transfer_ttft_reduction_vs_candidate_cold']:.1f}% lower median TTFT",
    ha="center",
    va="top",
    fontsize=12,
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(FIGURES / "serial_transfer_ttft.png", dpi=180)
plt.close(fig)

# Figure 2: paired held-out seeds.
by_seed: dict[int, dict[str, list[float]]] = {}
for row in heldout:
    seed = int(row["configuration"]["seed"])
    bucket = by_seed.setdefault(seed, {"cold": [], "transfer": []})
    bucket["cold" if step_from_name(row["source_file"]) == 0 else "transfer"].append(row["ttft_ms"])
fig, ax = plt.subplots(figsize=(8.5, 6))
for seed, values in sorted(by_seed.items()):
    y = [statistics.median(values["cold"]), statistics.median(values["transfer"])]
    ax.plot([0, 1], y, marker="o", linewidth=2, alpha=0.8, label=str(seed))
ax.set_xticks([0, 1], ["Fresh prefix on rank 0", "Same KV loaded on ranks 1–3"])
ax.set_ylabel("TTFT (ms), lower is better")
ax.set_title("Held-out paired repeats: every seed benefits from shared KV")
ax.legend(title="Seed", fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIGURES / "heldout_paired_rank_transfer.png", dpi=180)
plt.close(fig)

# Figure 3: C8 empirical CDF.
def ecdf(values: list[float]) -> tuple[list[float], list[float]]:
    x = sorted(values)
    return x, [(i + 1) / len(x) for i in range(len(x))]

fig, ax = plt.subplots(figsize=(9, 6))
for values, label, color in [
    (cold_wave, "Cold first wave", COLORS[0]),
    (warm_wave, "Shared KV available", COLORS[1]),
]:
    x, y = ecdf(values)
    ax.step(x, y, where="post", linewidth=3, label=label, color=color)
ax.axvline(statistics.median(cold_wave), color=COLORS[0], linestyle="--", alpha=0.7)
ax.axvline(statistics.median(warm_wave), color=COLORS[1], linestyle="--", alpha=0.7)
ax.set_xlabel("Client-observed TTFT (ms), lower is better")
ax.set_ylabel("Fraction of requests completed")
ax.set_title("DeepSeek V4 concurrency 8: TTFT distribution with shared KV")
ax.legend()
ax.text(
    0.98,
    0.08,
    f"Median speedup: {summary['concurrency_8']['warm_speedup']:.2f}×\n"
    f"P95: {summary['concurrency_8']['cold_first_wave_ms']['p95']:.0f} → "
    f"{summary['concurrency_8']['shared_cache_warm_ms']['p95']:.0f} ms",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(FIGURES / "concurrency8_ttft_ecdf.png", dpi=180)
plt.close(fig)

# Figure 4: failure-path latency after lowering the valid connector timeout.
fig, ax = plt.subplots(figsize=(8.5, 6))
failure_values = [failure30_ttft[0], failure10_ttft[0]]
bars = ax.bar(
    ["30-second connector timeout", "10-second connector timeout"],
    failure_values,
    color=[COLORS[0], COLORS[2]],
    width=0.58,
)
for bar, value in zip(bars, failure_values, strict=True):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + max(failure_values) * 0.025,
        f"{value / 1000:.2f} s",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
ax.set_ylabel("TTFT while external KV cache is down (ms), lower is better")
ax.set_title("Exact target recomputation remains available during cache failure")
ax.text(
    0.5,
    0.88,
    f"{summary['hardening']['cache_down_fallback_speedup']:.2f}× faster failure fallback",
    transform=ax.transAxes,
    ha="center",
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(FIGURES / "failure_fallback_ttft.png", dpi=180)
plt.close(fig)

# Hash the summary for easy provenance checks in the journal.
summary_bytes = (ROOT / "summary.json").read_bytes()
print(json.dumps(summary, indent=2))
print("summary_sha256", hashlib.sha256(summary_bytes).hexdigest())
