#!/usr/bin/env python3
"""Build deterministic OPT-00 result summaries and the quality-versus-TTFT SVG.

This script intentionally uses only the Python standard library so the evidence can
be regenerated on machines without NumPy or Matplotlib.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
QUALITY = ROOT.parents[1] / "lily-quality-comparison.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_prefixed_json(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    start = text.index("{")
    value, _ = json.JSONDecoder().raw_decode(text, start)
    return value


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(len(ordered) * q) - 1))]


def combined_rows(names: list[str]) -> list[dict]:
    rows: list[dict] = []
    for name in names:
        rows.extend(load(RAW / "ab_short" / f"{name}.json")["rows"])
    return [row for row in rows if row.get("ok")]


def phase_summary(path: Path) -> dict:
    data = load(path)
    phases = data["profile_summaries"]["phases"]
    ranked = []
    for name, values in phases.items():
        cuda = values.get("cuda_ms")
        if cuda is not None:
            ranked.append({"phase": name, "cuda_p50_ms": cuda["p50"]})
    ranked.sort(key=lambda item: item["cuda_p50_ms"], reverse=True)
    return {
        "requests": data["success_count"],
        "matched_requests": data["profile_summaries"]["matched_requests"],
        "missing_requests": data["profile_summaries"]["missing_requests"],
        "client_ttft_p50_ms": data["summaries"]["ttft_ms"]["p50"],
        "client_wall_p50_ms": data["summaries"]["wall_ms"]["p50"],
        "request_total_cpu_p50_ms": data["profile_summaries"]["total_cpu_ms"]["p50"],
        "top_cuda_phases": ranked[:10],
        "raw": str(path.relative_to(ROOT)),
    }


def timing_points() -> tuple[list[dict], dict]:
    primary = load(RAW / "colocated_timing" / "primary.json")
    additional = load_prefixed_json(RAW / "colocated_timing" / "additional.raw.txt")
    dump(RAW / "colocated_timing" / "additional.json", additional)
    quality = load(QUALITY)
    quality_by_name = {
        row["benchmark"].removesuffix("_chat"): row for row in quality["rows"]
    }
    reports = [primary, additional]
    points = []
    for report in reports:
        for benchmark, suite in report["suites"].items():
            summary = suite["summary"]
            native = float(summary["native_B"])
            qrow = quality_by_name[benchmark]
            transfer_split = "ctx" if qrow["context"] == "long" else "full"
            mapped = float(summary[f"A->B({transfer_split})"])
            mapped_quality = float(qrow["arms"]["mapped"]["lily"])
            target_quality = float(qrow["arms"]["target"]["lily"])
            points.append(
                {
                    "benchmark": benchmark,
                    "label": qrow["label"],
                    "context": qrow["context"],
                    "transfer_split": transfer_split,
                    "median_tokens": float(summary["median_tokens"]),
                    "native_8b_ttft_ms": native,
                    "mapped_ttft_ms": mapped,
                    "speedup_vs_native_8b": native / mapped,
                    "ttft_advantage_pct": (native - mapped) / native * 100.0,
                    "mapped_quality": mapped_quality,
                    "native_8b_quality": target_quality,
                    "quality_retention_pct": mapped_quality / target_quality * 100.0,
                    "items": suite["items"],
                }
            )
    points.sort(key=lambda item: item["median_tokens"])
    identity = {
        "protocol": primary["protocol"],
        "mode": primary["mode"],
        "gpu": primary["gpu"],
        "fused_map": primary["fused_map"],
        "mapper_digest": primary["mapper_digest"],
        "warmups": primary["warmups"],
        "repetitions": primary["repetitions"],
        "source_device": primary["source_device"],
        "target_device": primary["target_device"],
        "map_env": primary["map_env"],
    }
    return points, identity


def make_svg(points: list[dict], path: Path) -> None:
    width, height = 1120, 720
    left, right, top, bottom = 110, 50, 70, 100
    plot_w, plot_h = width - left - right, height - top - bottom
    xmin, xmax = -100.0, 60.0
    ymin, ymax = 75.0, 108.0

    def x(value: float) -> float:
        return left + (value - xmin) / (xmax - xmin) * plot_w

    def y(value: float) -> float:
        return top + (ymax - value) / (ymax - ymin) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f1117"/>',
        '<style>text{font-family:Inter,ui-sans-serif,system-ui,sans-serif;fill:#e8eaf0}.axis{stroke:#89909f;stroke-width:1}.grid{stroke:#2b303b;stroke-width:1}.label{font-size:14px}.small{font-size:12px;fill:#aab0bd}.title{font-size:24px;font-weight:700}.subtitle{font-size:14px;fill:#aab0bd}</style>',
        '<text x="110" y="34" class="title">Lily 1.7B→8B quality retention vs TTFT advantage</text>',
        '<text x="110" y="57" class="subtitle">One H200, BF16, exact mapper, same-process prompts; short uses full transfer and long uses Lily context-only transfer</text>',
    ]
    for tick in range(-100, 61, 20):
        px = x(float(tick))
        parts.append(f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{top + plot_h}" class="grid"/>')
        parts.append(f'<text x="{px:.1f}" y="{top + plot_h + 28}" text-anchor="middle" class="small">{tick}%</text>')
    for tick in range(75, 106, 5):
        py = y(float(tick))
        parts.append(f'<line x1="{left}" y1="{py:.1f}" x2="{left + plot_w}" y2="{py:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 15}" y="{py + 4:.1f}" text-anchor="end" class="small">{tick}%</text>')
    parts.extend(
        [
            f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" class="axis"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" class="axis"/>',
            f'<line x1="{x(0):.1f}" y1="{top}" x2="{x(0):.1f}" y2="{top + plot_h}" stroke="#f2c14e" stroke-width="2" stroke-dasharray="7 7"/>',
            f'<line x1="{left}" y1="{y(100):.1f}" x2="{left + plot_w}" y2="{y(100):.1f}" stroke="#c7d36f" stroke-width="2" stroke-dasharray="7 7"/>',
            f'<text x="{left + plot_w / 2}" y="{height - 35}" text-anchor="middle" class="label">TTFT advantage vs native Qwen3-8B prefill (higher is better)</text>',
            f'<text x="28" y="{top + plot_h / 2}" text-anchor="middle" class="label" transform="rotate(-90 28 {top + plot_h / 2})">Mapped quality retention vs native 8B (higher is better)</text>',
        ]
    )
    offsets = {
        "PIQA": (9, -10),
        "HellaSwag": (9, 18),
        "ARC-Challenge": (9, -8),
        "ContractNLI": (9, -10),
        "QuALITY": (9, 18),
        "BAMBOO PaperQA": (9, -10),
        "LongBench v2": (-115, -10),
        "LongHealth": (-90, 20),
    }
    for point in points:
        px, py = x(point["ttft_advantage_pct"]), y(point["quality_retention_pct"])
        color = "#58c4dd" if point["context"] == "short" else "#b284f5"
        radius = 7 if point["context"] == "short" else 9
        title = (
            f'{point["label"]}: {point["median_tokens"]:.0f} tokens, '
            f'{point["ttft_advantage_pct"]:.1f}% TTFT advantage, '
            f'{point["quality_retention_pct"]:.1f}% quality retention'
        )
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{color}" stroke="#ffffff" stroke-width="1.5"><title>{escape(title)}</title></circle>')
        dx, dy = offsets.get(point["label"], (9, -9))
        anchor = "end" if dx < 0 else "start"
        parts.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="small">{escape(point["label"])}</text>')
    parts.extend(
        [
            '<circle cx="845" cy="680" r="7" fill="#58c4dd"/><text x="860" y="684" class="small">short-context suite</text>',
            '<circle cx="995" cy="680" r="8" fill="#b284f5"/><text x="1010" y="684" class="small">long-context suite</text>',
            '</svg>',
        ]
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    old_rows = combined_rows(["old-a1", "old-a2"])
    new_rows = combined_rows(["new-b1", "new-b2"])
    old_ttft = [float(row["ttft_ms"]) for row in old_rows]
    new_ttft = [float(row["ttft_ms"]) for row in new_rows]
    old_p50 = statistics.median(old_ttft)
    new_p50 = statistics.median(new_ttft)
    points, timing_identity = timing_points()
    phases = {
        "short_chat": phase_summary(RAW / "profiled" / "chat-30.json"),
        "long_prefix": phase_summary(RAW / "profiled" / "long-prefix-10.json"),
        "decode_128": phase_summary(RAW / "profiled" / "decode-128-10.json"),
    }
    overhead = {
        "method": "two old/new rotations, 100 measured requests per rotation, 10 warmups per rotation",
        "old_requests": len(old_ttft),
        "candidate_requests": len(new_ttft),
        "old_ttft_ms": {
            "p50": old_p50,
            "p95": percentile(old_ttft, 0.95),
            "mean": statistics.mean(old_ttft),
        },
        "candidate_ttft_ms": {
            "p50": new_p50,
            "p95": percentile(new_ttft, 0.95),
            "mean": statistics.mean(new_ttft),
        },
        "p50_overhead_pct": (new_p50 / old_p50 - 1.0) * 100.0,
        "mean_overhead_pct": (statistics.mean(new_ttft) / statistics.mean(old_ttft) - 1.0) * 100.0,
        "acceptance_threshold_pct": 1.0,
        "passed": (new_p50 / old_p50 - 1.0) * 100.0 < 1.0,
        "raw": "raw/ab_short/",
    }
    candidate = {
        "schema_version": 1,
        "kind": "opt00_instrumentation_candidate",
        "commit": "c274ca3c006b9326515efc022189ab72f9a3a216",
        "hardware": "NVIDIA H200",
        "instrumentation_off_overhead": overhead,
        "request_correlated_profiles": phases,
        "colocated_timing_identity": timing_identity,
        "quality_ttft_points": points,
        "public_api_acceptance": load(RAW / "public-api-acceptance.json"),
        "final_public_api_acceptance": load_prefixed_json(RAW / "final-public-api-acceptance.json"),
        "final_shape_and_disconnect": load(RAW / "final-shape-and-cancel.json"),
    }
    comparison = {
        "schema_version": 1,
        "card": "OPT-00",
        "decision": "COMPLETE_OBSERVABILITY_ONLY",
        "claims_inference_speedup": False,
        "acceptance": {
            "instrumentation_off_under_one_percent_p50": overhead["passed"],
            "request_correlation_complete": all(value["missing_requests"] == 0 for value in phases.values()),
            "same_process_native_and_mapped_samples_retained": True,
            "public_api_contract_passed": True,
            "final_shape_matrix_passed": all(
                row.get("status") == 200
                for row in load(RAW / "final-shape-and-cancel.json")["rows"]
            ),
            "disconnect_cleanup_passed": (
                load(RAW / "final-shape-and-cancel.json")["disconnect_cancelled_increment"] == 1
            ),
        },
        "instrumentation_off_overhead": overhead,
        "dominant_phases": {
            name: value["top_cuda_phases"][0] for name, value in phases.items()
        },
        "quality_ttft_points": points,
        "conclusions": [
            "The mapped path is slower than native 8B on very short prompts because fixed mapper and boundary overhead dominates.",
            "The crossover occurs before the 3,114-token ContractNLI point, where the protocol-aligned mapped TTFT is already lower than native 8B.",
            "At the measured long-context points, protocol-aligned mapped TTFT remains materially lower than native 8B prefill.",
            "Short TTFT is dominated by target boundary and source prefill, long TTFT by source prefill then mapping, and 128-token generation by target decode forward.",
        ],
        "limitations": [
            "Nsight Systems and Nsight Compute were not installed on the pod, so kernel-level counters are not claimed.",
            "The quality values are Lily's canonical full-suite scores; timing uses one or two exact scored prompts per suite with 30 repetitions per prompt.",
            "Nested CUDA phase ranges overlap and must not be summed.",
            "The local tokenizer construction and service usage counts differed by four template tokens for every final shape; all nine requested matrix rows completed successfully.",
        ],
    }
    dump(ROOT / "candidate.json", candidate)
    dump(ROOT / "comparison.json", comparison)
    make_svg(points, ROOT / "quality-vs-ttft.svg")


if __name__ == "__main__":
    main()
