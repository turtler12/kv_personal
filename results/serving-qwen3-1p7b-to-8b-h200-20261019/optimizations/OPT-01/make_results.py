#!/usr/bin/env python3
"""Build reproducible OPT-01 baseline, candidate, and comparison summaries."""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1))
    return ordered[index]


def summary(values: Iterable[float]) -> dict[str, float | int]:
    sample = list(values)
    return {
        "count": len(sample),
        "min": min(sample),
        "p50": statistics.median(sample),
        "p95": percentile(sample, 0.95),
        "mean": statistics.fmean(sample),
        "max": max(sample),
    }


def write_json(name: str, value: Any) -> None:
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


paired = load(RAW / "paired-dual-service.json")
rows_by_label = {
    label: [row for row in paired["rows"] if row["label"] == label]
    for label in ("baseline", "candidate")
}


def serving_summary(label: str) -> dict[str, Any]:
    rows = rows_by_label[label]
    return {
        "request_count": len(rows),
        "wall_ms": summary(float(row["wall_ms"]) for row in rows),
        "decode_wall_ms": summary(float(row["wall_ms"] - row["ttft_ms"]) for row in rows),
        "ttft_ms": summary(float(row["ttft_ms"]) for row in rows),
        "decode_tokens_per_second_after_first": summary(
            float(row["decode_tokens_per_second_after_first"]) for row in rows
        ),
        "response_sha256": sorted({row["response_sha256"] for row in rows}),
        "reasoning_sha256": sorted({row["reasoning_sha256"] for row in rows}),
        "sse_chunks": sorted({int(row["sse_chunks"]) for row in rows}),
        "usage": sorted(
            {
                (
                    int(row["usage"]["prompt_tokens"]),
                    int(row["usage"]["completion_tokens"]),
                    int(row["usage"]["total_tokens"]),
                )
                for row in rows
            }
        ),
    }


baseline = serving_summary("baseline")
candidate = serving_summary("candidate")
baseline.update({"commit": "c274ca3c006b9326515efc022189ab72f9a3a216", "mode": "per-step torch.tensor"})
candidate.update({"commit": "dcd00c21", "mode": "request-local in-place decode buffers"})

pairs: dict[int, dict[str, dict[str, Any]]] = {}
for row in paired["rows"]:
    pairs.setdefault(int(row["pair"]), {})[row["label"]] = row
paired_decode = [
    (
        float(value["baseline"]["wall_ms"] - value["baseline"]["ttft_ms"]),
        float(value["candidate"]["wall_ms"] - value["candidate"]["ttft_ms"]),
    )
    for _, value in sorted(pairs.items())
]
paired_wall = [
    (float(value["baseline"]["wall_ms"]), float(value["candidate"]["wall_ms"]))
    for _, value in sorted(pairs.items())
]

rng = random.Random(1)
bootstrap_improvement: list[float] = []
for _ in range(20_000):
    sample = [rng.choice(paired_decode) for _ in paired_decode]
    baseline_median = statistics.median(value[0] for value in sample)
    candidate_median = statistics.median(value[1] for value in sample)
    bootstrap_improvement.append((baseline_median - candidate_median) / baseline_median * 100.0)

baseline_decode_p50 = float(baseline["decode_wall_ms"]["p50"])
candidate_decode_p50 = float(candidate["decode_wall_ms"]["p50"])
decode_improvement_pct = (baseline_decode_p50 - candidate_decode_p50) / baseline_decode_p50 * 100.0

paired_ttft = load(RAW / "paired-ttft.json")
ttft_results: dict[str, Any] = {}
for profile, entry in paired_ttft["profiles"].items():
    groups = {
        label: [float(row["ttft_ms"]) for row in entry["rows"] if row["label"] == label]
        for label in ("baseline", "candidate")
    }
    baseline_p95 = percentile(groups["baseline"], 0.95)
    candidate_p95 = percentile(groups["candidate"], 0.95)
    ttft_results[profile] = {
        "baseline_ms": summary(groups["baseline"]),
        "candidate_ms": summary(groups["candidate"]),
        "p95_regression_pct": (candidate_p95 / baseline_p95 - 1.0) * 100.0,
    }

nonstream = load(RAW / "nonstream-golden.json")
cancellation = load(RAW / "cancellation.json")
public_api = load(RAW / "public-api-acceptance.json")
final_public_api = load(RAW / "final-restored-public-api.json")
soak = load(RAW / "soak-summary.json") if (RAW / "soak-summary.json").exists() else None

correctness = {
    "paired_sse_hash_equal": baseline["response_sha256"] == candidate["response_sha256"],
    "paired_reasoning_hash_equal": baseline["reasoning_sha256"] == candidate["reasoning_sha256"],
    "paired_sse_chunk_counts_equal": baseline["sse_chunks"] == candidate["sse_chunks"],
    "paired_usage_equal": baseline["usage"] == candidate["usage"],
    "nonstream_cases_exact": {name: bool(value["exact_equal"]) for name, value in nonstream.items()},
    "cancelled_request_delta": int(cancellation["after"]["cancelled_requests"])
    - int(cancellation["before"]["cancelled_requests"]),
    "post_cancel_busy": bool(cancellation["after"]["busy"]),
    "post_cancel_followup_status": int(cancellation["followup"]["status"]),
    "public_api_statuses": {name: int(value["status"]) for name, value in public_api["cases"].items()},
    "public_concurrency_statuses": [int(value["status"]) for value in public_api["concurrency_4"]["runs"]],
    "final_restored_public_api_statuses": {
        name: int(value["status"]) for name, value in final_public_api["cases"].items()
    },
    "final_restored_concurrency_statuses": [
        int(value["status"]) for value in final_public_api["concurrency_4"]["runs"]
    ],
    "final_restored_decode64_status": int(final_public_api["decode_64"]["status"]),
}

comparison = {
    "schema_version": 1,
    "status": "REJECTED_BELOW_THRESHOLD",
    "protocol": paired["protocol"],
    "primary_metric": {
        "name": "client decode wall p50",
        "baseline_ms": baseline_decode_p50,
        "candidate_ms": candidate_decode_p50,
        "improvement_pct": decode_improvement_pct,
        "required_improvement_pct": 5.0,
        "gate_passed": decode_improvement_pct >= 5.0,
        "paired_median_saving_ms": statistics.median(b - c for b, c in paired_decode),
        "paired_mean_saving_ms": statistics.fmean(b - c for b, c in paired_decode),
        "bootstrap_95pct_improvement_interval": [
            percentile(bootstrap_improvement, 0.025),
            percentile(bootstrap_improvement, 0.975),
        ],
    },
    "wall_metric": {
        "baseline_p50_ms": baseline["wall_ms"]["p50"],
        "candidate_p50_ms": candidate["wall_ms"]["p50"],
        "improvement_pct": (
            (float(baseline["wall_ms"]["p50"]) - float(candidate["wall_ms"]["p50"]))
            / float(baseline["wall_ms"]["p50"])
            * 100.0
        ),
        "paired_median_saving_ms": statistics.median(b - c for b, c in paired_wall),
    },
    "ttft": ttft_results,
    "correctness": correctness,
    "soak": soak,
    "diagnostics": {
        "isolated_tensor_churn": load(RAW / "isolated_tensor_churn_h200.json"),
        "abba_rotations": [
            "raw/abba/baseline-a1.json",
            "raw/abba/candidate-b1.json",
            "raw/abba/baseline-a2.json",
            "raw/abba/candidate-b2.json",
        ],
        "abba_interpretation": "The separate-process arms were bimodal because GPU performance state drifted. The decision uses the colocated dual-service alternating protocol, whose sampled SM clock stayed at 1980 MHz.",
    },
    "decision": "Correctness and TTFT gates passed, but the paired real-service decode improvement was below the preregistered 5% promotion threshold. Revert the production code change and retain this evidence.",
}

write_json("baseline.json", baseline)
write_json("candidate.json", candidate)
write_json("comparison.json", comparison)
print(json.dumps(comparison, indent=2, sort_keys=True))
