#!/usr/bin/env python3
"""Aggregate overlap-scaling campaign JSON and render decision visuals."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
FIGURES = ROOT / "figures"
SUMMARY = ROOT / "summary.json"


def load_campaigns() -> list[tuple[str, dict[str, Any]]]:
    campaigns = []
    for path in sorted(RAW.glob("*.json")):
        payload = json.loads(path.read_text())
        if payload.get("schema") != "overlap-scaling/v1":
            continue
        campaigns.append((path.name, payload))
    if not campaigns:
        raise SystemExit("no kvt-overlap-scaling-v1 JSON files under raw/")
    return campaigns


def successful(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("ok")]


def aggregate() -> dict[str, Any]:
    points: dict[tuple[str, int], dict[str, Any]] = {}
    identities: list[dict[str, Any]] = []
    failed_points: list[dict[str, Any]] = []
    for source_file, payload in load_campaigns():
        identities.append({"source_file": source_file, "identity": payload.get("identity"), "status": payload.get("status")})
        chunk_size = int(payload.get("identity", {}).get("chunk_size", 0))
        for variant, variant_entry in payload.get("variants", {}).items():
            for length_text, entry in variant_entry.get("lengths", {}).items():
                length = int(length_text)
                serial = entry.get("serial_summary", {})
                overlap = entry.get("overlap_summary", {})
                if serial.get("p50_ms") is None or overlap.get("p50_ms") is None:
                    errors = {
                        schedule: [row.get("error") for row in entry.get(schedule, []) if not row.get("ok")]
                        for schedule in ("serial_chunked", "overlap")
                    }
                    if any(errors.values()):
                        failed_points.append(
                            {
                                "variant": variant,
                                "context_tokens": length,
                                "chunk_size": chunk_size,
                                "errors": errors,
                                "source_file": source_file,
                            }
                        )
                    continue
                point = {
                    "variant": variant,
                    "context_tokens": length,
                    "chunk_size": chunk_size,
                    "serial_p50_ms": serial["p50_ms"],
                    "overlap_p50_ms": overlap["p50_ms"],
                    "speedup": entry.get("overlap_speedup"),
                    "serial_count": serial.get("count", 0),
                    "overlap_count": overlap.get("count", 0),
                    "equivalence": entry.get("equivalence"),
                    "source_file": source_file,
                }
                key = (variant, length)
                previous = points.get(key)
                preference = (min(point["serial_count"], point["overlap_count"]), point["chunk_size"])
                previous_preference = (
                    min(previous["serial_count"], previous["overlap_count"]),
                    previous["chunk_size"],
                ) if previous else (-1, -1)
                if previous is None or preference > previous_preference:
                    points[key] = point
    ordered = sorted(points.values(), key=lambda row: (row["variant"], row["context_tokens"]))
    equivalence_failures = [
        {"variant": row["variant"], "context_tokens": row["context_tokens"], "equivalence": row["equivalence"]}
        for row in ordered
        if not row.get("equivalence", {}).get("ok")
    ]
    return {
        "schema": "kvt-overlap-scaling-summary-v1",
        "points": ordered,
        "all_schedule_equivalence_checks_passed": not equivalence_failures and bool(ordered),
        "equivalence_failures": equivalence_failures,
        "failed_points": failed_points,
        "campaigns": identities,
        "quality_reference": {
            "source": "results/token-embedding-adapter-20261023/summary.json",
            "pooled_cache_only": 0.4767,
            "pooled_token_embeddings": 0.4800,
            "delta": 0.0033,
            "confidence_interval": [-0.0100, 0.0167],
            "interpretation": "effectively tied; scheduling equivalence means overlap does not alter adapter outputs",
        },
    }


def series(summary: dict[str, Any], variant: str) -> list[dict[str, Any]]:
    return [row for row in summary["points"] if row["variant"] == variant]


def render(summary: dict[str, Any]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4))
    colors = {"cache_only": "#6B7C93", "token_embeddings": "#2F67F6"}
    labels = {"cache_only": "Cache-only, 2K chunks", "token_embeddings": "+ token embeddings, 8K chunks"}

    ax = axes[0]
    for variant in ("cache_only", "token_embeddings"):
        rows = series(summary, variant)
        if not rows:
            continue
        x = [row["context_tokens"] for row in rows]
        ax.plot(x, [row["serial_p50_ms"] / 1000 for row in rows], marker="o", linestyle="--", color=colors[variant], alpha=0.65, label=f"{labels[variant]} serial")
        ax.plot(x, [row["overlap_p50_ms"] / 1000 for row in rows], marker="o", linewidth=2.7, color=colors[variant], label=f"{labels[variant]} overlapped")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Context tokens")
    ax.set_ylabel("TTFT, seconds")
    ax.set_title("TTFT scaling on 8×H100 80GB")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.axhline(1.0, color="#777777", linewidth=1)
    for variant in ("cache_only", "token_embeddings"):
        rows = series(summary, variant)
        if not rows:
            continue
        ax.plot([row["context_tokens"] for row in rows], [row["speedup"] for row in rows], marker="o", linewidth=2.7, color=colors[variant], label=labels[variant])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Context tokens")
    ax.set_ylabel("Serial TTFT / overlapped TTFT")
    ax.set_title("Speedup from overlapping mapping")
    ax.legend(fontsize=9)

    ax = axes[2]
    tuning: dict[int, dict[str, float]] = {}
    for _, payload in load_campaigns():
        chunk_size = int(payload.get("identity", {}).get("chunk_size", 0))
        entry = payload.get("variants", {}).get("token_embeddings", {}).get("lengths", {}).get("126976")
        if not entry or chunk_size not in (2048, 8192):
            continue
        serial = [row["total_ms"] / 1000 for row in successful(entry.get("serial_chunked", []))]
        overlap = [row["total_ms"] / 1000 for row in successful(entry.get("overlap", []))]
        if serial and overlap:
            tuning[chunk_size] = {"serial": median(serial), "overlap": median(overlap)}
    chunks = sorted(tuning)
    if chunks:
        positions = list(range(len(chunks)))
        width = 0.34
        ax.bar([x - width / 2 for x in positions], [tuning[c]["serial"] for c in chunks], width, color="#EF8354", label="Serial")
        ax.bar([x + width / 2 for x in positions], [tuning[c]["overlap"] for c in chunks], width, color="#15B982", label="Overlapped")
        ax.set_xticks(positions, [f"{c // 1024}K" for c in chunks])
        ax.legend(fontsize=9)
    ax.set_xlabel("Pipeline chunk size")
    ax.set_ylabel("127K TTFT, seconds")
    ax.set_title("Chunk size matters more than overlap")

    fig.suptitle("Qwen2.5 3B→72B: overlap KV mapping with source-cache prefill", fontsize=19, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "overlap-context-scaling.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIGURES / "overlap-context-scaling.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    summary = aggregate()
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    render(summary)
    print(json.dumps({"points": len(summary["points"]), "equivalence_ok": summary["all_schedule_equivalence_checks_passed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
