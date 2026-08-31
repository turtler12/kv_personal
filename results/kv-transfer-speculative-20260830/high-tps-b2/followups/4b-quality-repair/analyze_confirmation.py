#!/usr/bin/env python3
"""Analyze eight-prompt long-context confirmation of fixed repair widths."""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE / "token-confirmation"
WIDTHS = (32, 64)
SEED = 20260831
BOOTSTRAPS = 10_000
ARMS = (
    "native_draft_greedy",
    "mapped_cache_approximate_speculative",
    "native_target_greedy",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    x = (len(values) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def bootstrap_geomean(values: list[float]) -> dict:
    rng = random.Random(SEED)
    n = len(values)
    draws = [geometric_mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(BOOTSTRAPS)]
    return {
        "low": quantile(draws, 0.025),
        "high": quantile(draws, 0.975),
        "confidence": 0.95,
        "resamples": BOOTSTRAPS,
        "seed": SEED,
    }


def common_prefix(left: list[int], right: list[int]) -> int:
    return next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), min(len(left), len(right)))


def main() -> None:
    results = []
    prompt_hashes: list[str] | None = None
    for width in WIDTHS:
        path = INPUT / f"repair-{width}.json"
        payload = load(path)
        if int(payload["repair_suffix_tokens"]) != width:
            raise ValueError(f"repair width mismatch at {width}")
        if int(payload["prompt_count"]) != 8 or int(payload["repetitions"]) != 1:
            raise ValueError(f"unexpected confirmation dimensions at {width}")
        grouped = {arm: [] for arm in ARMS}
        for row in payload["results"]:
            grouped[row["arm"]].append(row)
        if any(len(rows) != 8 for rows in grouped.values()):
            raise ValueError(f"missing confirmation rows at {width}")
        current_hashes = [row["prompt_sha256"] for row in grouped["native_target_greedy"]]
        if prompt_hashes is None:
            prompt_hashes = current_hashes
        elif prompt_hashes != current_hashes:
            raise ValueError("prompt identities changed across repair widths")
        lookup = {
            arm: {int(row["prompt_index"]): row for row in rows}
            for arm, rows in grouped.items()
        }
        mapped = lookup["mapped_cache_approximate_speculative"]
        arms = {}
        for arm, rows in grouped.items():
            arms[arm] = {
                "median_ttft_ms": statistics.median(float(row["ttft_ms"]) for row in rows),
                "median_total_latency_ms": statistics.median(float(row["total_latency_ms"]) for row in rows),
                "median_effective_tps": statistics.median(float(row["committed_tokens_per_second"]) for row in rows),
            }
        if sum(int(row["draft_proposed"]) for row in mapped.values()):
            accepted = sum(int(row["draft_accepted"]) for row in mapped.values())
            proposed = sum(int(row["draft_proposed"]) for row in mapped.values())
            arms["mapped_cache_approximate_speculative"]["mapped_verifier_acceptance"] = {
                "accepted": accepted,
                "proposed": proposed,
                "rate": accepted / proposed,
            }
        comparisons = {}
        for reference in ("native_draft_greedy", "native_target_greedy"):
            ratios = [
                float(lookup[reference][i]["total_latency_ms"])
                / float(mapped[i]["total_latency_ms"])
                for i in sorted(mapped)
            ]
            ttft_ratios = [
                float(lookup[reference][i]["ttft_ms"]) / float(mapped[i]["ttft_ms"])
                for i in sorted(mapped)
            ]
            prefixes = [
                common_prefix(mapped[i]["token_ids"], lookup[reference][i]["token_ids"])
                for i in sorted(mapped)
            ]
            comparisons[reference] = {
                "direction": "reference/mapped; above one favors mapped",
                "total_latency_ratio_geometric_mean": geometric_mean(ratios),
                "total_latency_ratio_prompt_bootstrap_ci": bootstrap_geomean(ratios),
                "mapped_faster_prompts": sum(ratio > 1 for ratio in ratios),
                "ttft_ratio_geometric_mean": geometric_mean(ttft_ratios),
                "exact_prompts": sum(
                    mapped[i]["token_ids"] == lookup[reference][i]["token_ids"]
                    for i in sorted(mapped)
                ),
                "mean_common_prefix_tokens": statistics.fmean(prefixes),
            }
        results.append(
            {
                "repair_suffix_tokens": width,
                "artifact": {
                    "path": str(path.relative_to(HERE.parents[4])),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "bytes": path.stat().st_size,
                },
                "arms": arms,
                "comparisons": comparisons,
            }
        )
    summary = {
        "format": "qwen3-4b-to-32b-fixed-repair-confirmation-v1",
        "prompt_count": len(prompt_hashes or []),
        "repetitions": 1,
        "results": results,
        "limitations": [
            "This is one timing run on eight long FineWeb-Edu prompts.",
            "Task accuracy was selected on a separate short-prompt set; long-context task quality is not established.",
            "The mapped verifier remains approximate and native-target exactness is reported explicitly.",
        ],
    }
    output = HERE / "confirmation-summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "widths": list(WIDTHS)}))


if __name__ == "__main__":
    main()
