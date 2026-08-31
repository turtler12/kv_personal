#!/usr/bin/env python3
"""Recompute the B2 execution follow-up comparisons from saved JSON."""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SEED = 20260831
RESAMPLES = 10_000


def load(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads((ROOT / name).read_text())
    if payload.get("status") != "complete":
        raise RuntimeError(f"incomplete artifact: {name}")
    return payload, payload["results"]


def median(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.median(float(row[key]) for row in rows)


def gmean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def common_prefix(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = sum(int(row["draft_accepted"]) for row in rows)
    proposed = sum(int(row["draft_proposed"]) for row in rows)
    return {
        "runs": len(rows),
        "median_ttft_ms": median(rows, "ttft_ms"),
        "median_total_latency_ms": median(rows, "total_latency_ms"),
        "median_effective_tps": median(rows, "committed_tokens_per_second"),
        "accepted": accepted,
        "proposed": proposed,
        "acceptance_rate": accepted / proposed,
        "verifier_calls": sum(int(row["verifier_forward_calls"]) for row in rows),
    }


def paired(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], *, cluster: str
) -> dict[str, Any]:
    key = lambda row: (int(row["prompt_index"]), int(row["repetition"]))
    left = {key(row): row for row in baseline}
    right = {key(row): row for row in candidate}
    if left.keys() != right.keys():
        raise RuntimeError("paired artifacts have different prompt/repetition keys")
    keys = sorted(left)
    ratios = [
        float(left[item]["total_latency_ms"])
        / float(right[item]["total_latency_ms"])
        for item in keys
    ]
    prompts = sorted({item[0] for item in keys})
    by_prompt = {
        prompt: [ratio for item, ratio in zip(keys, ratios, strict=True) if item[0] == prompt]
        for prompt in prompts
    }
    rng = random.Random(SEED)
    samples: list[float] = []
    for _ in range(RESAMPLES):
        selected: list[float] = []
        for prompt in (rng.choice(prompts) for _ in prompts):
            selected.extend(by_prompt[prompt])
        samples.append(gmean(selected))
    samples.sort()
    return {
        "cluster": cluster,
        "pairs": len(keys),
        "all_token_arrays_equal": all(
            left[item]["token_ids"] == right[item]["token_ids"] for item in keys
        ),
        "equal_token_arrays": sum(
            left[item]["token_ids"] == right[item]["token_ids"] for item in keys
        ),
        "common_prefix_mean": statistics.fmean(
            common_prefix(left[item]["token_ids"], right[item]["token_ids"])
            for item in keys
        ),
        "candidate_faster_pairs": sum(ratio > 1 for ratio in ratios),
        "paired_geometric_speed_ratio": gmean(ratios),
        "paired_median_speed_ratio": statistics.median(ratios),
        "prompt_cluster_bootstrap_95": [samples[250], samples[9749]],
        "bootstrap_seed": SEED,
        "bootstrap_resamples": RESAMPLES,
        "per_pair_speed_ratios": ratios,
    }


def provenance(name: str) -> dict[str, Any]:
    data = (ROOT / name).read_bytes()
    return {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main() -> None:
    serial_payload, serial = load("bf16-serial-r3.json")
    fusion_payload, fusion = load("bf16-pending-fusion-r3.json")
    streak_payload, streak = load("bf16-streak2-k64-r1.json")
    serial_r0 = [row for row in serial if int(row["repetition"]) == 0]
    result = {
        "format": "b2-followup-analysis-v1",
        "definitions": {
            "speed_ratio": "baseline total latency divided by candidate total latency; above one favors candidate",
            "token_equality": "exact equality of all 256 saved continuation token IDs",
        },
        "serial": summarize(serial),
        "pending_fusion": {
            **summarize(fusion),
            "metrics": {
                key: sum(int(row[key]) for row in fusion)
                for key in (
                    "pending_token_fusion_count",
                    "pending_correction_fusions",
                    "pending_bonus_fusions",
                    "pending_fast_path_fusions",
                )
            },
            "comparison": paired(serial, fusion, cluster="prompt"),
            "verdict": "rejected: slower and not token-equivalent",
        },
        "streak2_k64": {
            **summarize(streak),
            "metrics": {
                key: sum(int(row[key]) for row in streak)
                for key in (
                    "proposal_growth_promotions",
                    "proposal_growth_streak_resets",
                )
            },
            "comparison": paired(serial_r0, streak, cluster="prompt"),
            "verdict": "selection candidate only: small one-run gain and 7/8 token equivalence",
        },
        "configs": {
            "serial": {key: serial_payload.get(key) for key in ("arms", "proposal_length", "proposal_schedule", "proposal_growth_full_streak", "pending_token_fusion")},
            "fusion": {key: fusion_payload.get(key) for key in ("arms", "proposal_length", "proposal_schedule", "proposal_growth_full_streak", "pending_token_fusion")},
            "streak": {key: streak_payload.get(key) for key in ("arms", "proposal_length", "proposal_schedule", "proposal_growth_full_streak", "pending_token_fusion")},
        },
        "provenance": {
            name: provenance(name)
            for name in (
                "bf16-serial-r3.json",
                "bf16-pending-fusion-r3.json",
                "bf16-streak2-k64-r1.json",
            )
        },
    }
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
