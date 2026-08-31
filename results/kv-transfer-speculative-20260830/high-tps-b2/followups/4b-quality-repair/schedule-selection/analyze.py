#!/usr/bin/env python3
"""Analyze matched proposal schedules for the repair-32 policy."""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20260831
BOOTSTRAPS = 10_000
BASELINE = "min8-max32"
CANDIDATES = (
    "min8-max32",
    "min4-max32",
    "min2-max32",
    "min4-max16",
    "min2-max16",
    "min4-max24",
)


def load(name: str) -> tuple[Path, dict]:
    path = HERE / f"{name}.json"
    return path, json.loads(path.read_text())


def geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap_geometric(values: list[float]) -> dict:
    rng = random.Random(SEED)
    count = len(values)
    draws = [
        geometric_mean([values[rng.randrange(count)] for _ in range(count)])
        for _ in range(BOOTSTRAPS)
    ]
    return {
        "low": quantile(draws, 0.025),
        "high": quantile(draws, 0.975),
        "confidence": 0.95,
        "resamples": BOOTSTRAPS,
        "seed": SEED,
    }


def main() -> None:
    loaded = {name: load(name) for name in CANDIDATES}
    rows = {name: payload["results"] for name, (_, payload) in loaded.items()}
    baseline = {int(row["prompt_index"]): row for row in rows[BASELINE]}
    if sorted(baseline) != list(range(8)):
        raise ValueError("baseline must contain exactly eight prompts")

    results = []
    for name in CANDIDATES:
        path, payload = loaded[name]
        current = {int(row["prompt_index"]): row for row in rows[name]}
        if sorted(current) != sorted(baseline):
            raise ValueError(f"prompt identities differ for {name}")
        if any(current[index]["prompt_sha256"] != baseline[index]["prompt_sha256"] for index in baseline):
            raise ValueError(f"prompt hashes differ for {name}")
        ratios = [
            float(baseline[index]["total_latency_ms"])
            / float(current[index]["total_latency_ms"])
            for index in baseline
        ]
        exact = sum(current[index]["token_ids"] == baseline[index]["token_ids"] for index in baseline)
        accepted = sum(int(row["draft_accepted"]) for row in current.values())
        proposed = sum(int(row["draft_proposed"]) for row in current.values())
        results.append(
            {
                "name": name,
                "minimum_proposal_length": int(payload["configuration"]["minimum_proposal_length"]),
                "maximum_proposal_length": int(payload["configuration"]["proposal_length"]),
                "artifact": {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "bytes": path.stat().st_size,
                },
                "prompt_count": len(current),
                "median_ttft_ms": statistics.median(float(row["ttft_ms"]) for row in current.values()),
                "median_total_latency_ms": statistics.median(float(row["total_latency_ms"]) for row in current.values()),
                "median_effective_tps": statistics.median(float(row["committed_tokens_per_second"]) for row in current.values()),
                "mapped_verifier_acceptance": {"accepted": accepted, "proposed": proposed, "rate": accepted / proposed},
                "authoritative_verifier_calls": sum(int(row["authoritative_verifier_calls"]) for row in current.values()),
                "exact_token_arrays_vs_baseline": exact,
                "baseline_over_candidate_total_latency_ratio": {
                    "direction": "above one favors candidate",
                    "geometric_mean": geometric_mean(ratios),
                    "prompt_bootstrap_geometric_mean_ci": bootstrap_geometric(ratios),
                    "candidate_faster_prompts": sum(value > 1 for value in ratios),
                    "per_prompt": ratios,
                },
            }
        )

    behavior_preserving = [row for row in results if row["exact_token_arrays_vs_baseline"] == 8]
    selected = max(
        behavior_preserving,
        key=lambda row: row["baseline_over_candidate_total_latency_ratio"]["geometric_mean"],
    )
    summary = {
        "format": "qwen3-4b-to-32b-repair32-schedule-selection-v1",
        "status": "complete",
        "selection_data": "Previously opened eight-prompt policy-selection split; not confirmation evidence.",
        "baseline": BASELINE,
        "selection_rule": "Among candidates preserving all eight baseline token arrays, maximize the paired geometric mean total-latency ratio versus the matched baseline.",
        "selected_candidate": selected["name"],
        "selected_speed_ratio": selected["baseline_over_candidate_total_latency_ratio"],
        "results": results,
        "limitations": [
            "One timing repetition per prompt is a selection screen only.",
            "A selected candidate needs repeated confirmation on a disjoint prompt split.",
            "Acceptance is agreement with the approximate mapped-cache verifier, not native-32B acceptance.",
        ],
    }
    output = HERE / "summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "selected": selected["name"], "speed_ratio": selected["baseline_over_candidate_total_latency_ratio"]["geometric_mean"]}))


if __name__ == "__main__":
    main()
