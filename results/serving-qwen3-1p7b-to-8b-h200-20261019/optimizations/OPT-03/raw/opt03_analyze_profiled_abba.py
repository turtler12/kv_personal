#!/usr/bin/env python3
"""Analyze paired OPT-03 H200 client results and request phase logs."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

WORKLOAD_ORDER = ("multilingual-128", "code-512", "count-1024")
ARM_ORDER = ("baseline", "candidate")
PHASES = ("text_sse", "sse_write", "decode_forward", "decode_total")


def load_client(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    marker = '{\n  "schema_version"'
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"could not find JSON payload in {path}")
    return json.loads(text[start:])


def load_profiles(path: Path) -> list[dict[str, Any]]:
    text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="replace")
    profiles: list[dict[str, Any]] = []
    for line in text.splitlines():
        if '"event": "kvt_request_complete"' not in line:
            continue
        start = line.find("{")
        if start < 0:
            continue
        profiles.append(json.loads(line[start:]))
    return profiles


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot take median of empty values")
    return float(statistics.median(values))


def percent_change(baseline: float, candidate: float) -> float:
    return ((candidate / baseline) - 1.0) * 100.0


def reduction(baseline: float, candidate: float) -> float:
    return (1.0 - candidate / baseline) * 100.0


def phase_sums(profile: dict[str, Any]) -> dict[str, float]:
    sums: dict[str, float] = defaultdict(float)
    for phase in profile.get("phases", []):
        name = phase.get("name")
        if isinstance(name, str):
            sums[name] += float(phase.get("cpu_ms", 0.0))
    return dict(sums)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--baseline-log", type=Path, required=True)
    parser.add_argument("--candidate-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    client = load_client(args.client)
    rows = client["rows"]
    by_arm = {arm: [row for row in rows if row["arm"] == arm] for arm in ARM_ORDER}
    profiles = {
        "baseline": load_profiles(args.baseline_log),
        "candidate": load_profiles(args.candidate_log),
    }
    for arm in ARM_ORDER:
        if len(by_arm[arm]) != len(profiles[arm]):
            raise ValueError(
                f"{arm} client/profile count mismatch: "
                f"{len(by_arm[arm])} != {len(profiles[arm])}"
            )
        for row, profile in zip(by_arm[arm], profiles[arm], strict=True):
            row["profile"] = {
                "request_id": profile.get("request_id"),
                "total_cpu_ms": float(profile.get("total_cpu_ms", 0.0)),
                "phases_cpu_ms": phase_sums(profile),
            }

    exact_pairs = True
    pair_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for workload in WORKLOAD_ORDER:
        measured = {
            arm: [
                row
                for row in by_arm[arm]
                if row["workload"] == workload and row["kind"] == "measure"
            ]
            for arm in ARM_ORDER
        }
        for rep in range(3):
            baseline = next(row for row in measured["baseline"] if row["rep"] == rep)
            candidate = next(row for row in measured["candidate"] if row["rep"] == rep)
            equal = all(
                baseline[key] == candidate[key]
                for key in ("status", "content_sha256", "event_sha256", "usage", "finish_reason")
            )
            exact_pairs = exact_pairs and equal
            pair_rows.append(
                {
                    "workload": workload,
                    "rep": rep,
                    "exact": equal,
                    "baseline_wall_ms": baseline["wall_ms"],
                    "candidate_wall_ms": candidate["wall_ms"],
                    "wall_change_pct": percent_change(baseline["wall_ms"], candidate["wall_ms"]),
                    "baseline_text_sse_cpu_ms": baseline["profile"]["phases_cpu_ms"].get("text_sse", 0.0),
                    "candidate_text_sse_cpu_ms": candidate["profile"]["phases_cpu_ms"].get("text_sse", 0.0),
                }
            )

        arm_summary: dict[str, Any] = {}
        for arm in ARM_ORDER:
            arm_rows = measured[arm]
            phase_medians = {
                phase: median(
                    [row["profile"]["phases_cpu_ms"].get(phase, 0.0) for row in arm_rows]
                )
                for phase in PHASES
            }
            arm_summary[arm] = {
                "requests": len(arm_rows),
                "wall_ms_p50": median([float(row["wall_ms"]) for row in arm_rows]),
                "total_cpu_ms_p50": median(
                    [float(row["profile"]["total_cpu_ms"]) for row in arm_rows]
                ),
                "phase_cpu_ms_p50": phase_medians,
            }
        baseline_summary = arm_summary["baseline"]
        candidate_summary = arm_summary["candidate"]
        summaries[workload] = {
            **arm_summary,
            "wall_change_pct": percent_change(
                baseline_summary["wall_ms_p50"], candidate_summary["wall_ms_p50"]
            ),
            "text_sse_cpu_reduction_pct": reduction(
                baseline_summary["phase_cpu_ms_p50"]["text_sse"],
                candidate_summary["phase_cpu_ms_p50"]["text_sse"],
            ),
            "sse_write_cpu_reduction_pct": reduction(
                baseline_summary["phase_cpu_ms_p50"]["sse_write"],
                candidate_summary["phase_cpu_ms_p50"]["sse_write"],
            ),
        }

    gates = {
        "exact_json_sse_all_pairs": exact_pairs,
        "text_sse_cpu_reduction_at_least_50pct_512": summaries["code-512"][
            "text_sse_cpu_reduction_pct"
        ]
        >= 50.0,
        "text_sse_cpu_reduction_at_least_50pct_1024": summaries["count-1024"][
            "text_sse_cpu_reduction_pct"
        ]
        >= 50.0,
        "wall_regression_at_most_1pct_128": summaries["multilingual-128"]["wall_change_pct"]
        <= 1.0,
    }
    output = {
        "schema_version": 1,
        "candidate_commit": client.get("candidate_commit"),
        "profile_counts": {arm: len(profiles[arm]) for arm in ARM_ORDER},
        "summaries": summaries,
        "paired_measurements": pair_rows,
        "gates": gates,
        "all_preregistered_gates_pass": all(gates.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
