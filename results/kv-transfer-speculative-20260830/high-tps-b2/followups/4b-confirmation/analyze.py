#!/usr/bin/env python3
"""Recompute the Qwen3-4B to 32B confirmation summary from saved artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20260831
BOOTSTRAPS = 10_000
FILES = {
    "repeated_run": HERE / "4b-three-arm-r3.json",
    "repeated_nll": HERE / "4b-three-arm-r3-target-nll.json",
    "single_run": HERE / "4b-three-arm.json",
    "single_nll": HERE / "4b-three-arm-target-nll.json",
    "matched_8b_run": HERE / "8b-two-arm.json",
    "matched_8b_nll": HERE / "8b-two-arm-target-nll.json",
    "task_quality": HERE / "4b-mc-quality-128.json",
    "execution_provenance": HERE / "provenance.json",
    "prompts": ROOT / "prompts/4b-confirmation-8k-prompts.txt",
    "prompt_manifest": ROOT / "prompts/4b-confirmation-manifest.json",
}
DISPLAY = {
    "native_draft_greedy": "Native 4B",
    "mapped_cache_approximate_speculative": "Mapped 4B→32B",
    "native_target_greedy": "Native 32B BF16",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    x = (len(values) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def bootstrap(values: list[float], fn=statistics.fmean) -> dict:
    rng = random.Random(SEED)
    count = len(values)
    draws = [
        float(fn([values[rng.randrange(count)] for _ in range(count)]))
        for _ in range(BOOTSTRAPS)
    ]
    return {
        "low": quantile(draws, 0.025),
        "high": quantile(draws, 0.975),
        "confidence": 0.95,
        "resamples": BOOTSTRAPS,
        "seed": SEED,
    }


def common_prefix(left: list[int], right: list[int]) -> int:
    length = 0
    for a, b in zip(left, right):
        if a != b:
            break
        length += 1
    return length


def rows_by_arm(payload: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in payload["results"]:
        grouped[row["arm"]].append(row)
    return grouped


def nll_by_arm_prompt(payload: dict) -> dict[str, dict[int, float]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in payload["rows"]:
        grouped[row["arm"]][int(row["prompt_index"])].append(float(row["target_nll"]))
    return {
        arm: {prompt: statistics.fmean(values) for prompt, values in prompts.items()}
        for arm, prompts in grouped.items()
    }


def prompt_medians(rows: list[dict], field: str) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["prompt_index"])].append(float(row[field]))
    return {prompt: statistics.median(values) for prompt, values in grouped.items()}


def summarize_arm(rows: list[dict], nll: dict[int, float], display_name: str) -> dict:
    totals = [float(row["total_latency_ms"]) for row in rows]
    ttfts = [float(row["ttft_ms"]) for row in rows]
    rates = [float(row["committed_tokens_per_second"]) for row in rows]
    result = {
        "display_name": display_name,
        "runs": len(rows),
        "prompt_count": len({int(row["prompt_index"]) for row in rows}),
        "total_latency_ms": {"median": statistics.median(totals)},
        "ttft_ms": {"median": statistics.median(ttfts)},
        "effective_tps": {"median": statistics.median(rates)},
        "target_nll": {
            "prompt_macro_mean": statistics.fmean(nll.values()),
            "per_prompt": [nll[prompt] for prompt in sorted(nll)],
            "prompt_bootstrap_mean_ci": bootstrap(list(nll.values())),
        },
        "deterministic_prompts": sum(
            len({tuple(row["token_ids"]) for row in rows if int(row["prompt_index"]) == prompt}) == 1
            for prompt in sorted({int(row["prompt_index"]) for row in rows})
        ),
    }
    if rows[0]["arm"] == "mapped_cache_approximate_speculative":
        accepted = sum(int(row["draft_accepted"]) for row in rows)
        proposed = sum(int(row["draft_proposed"]) for row in rows)
        result["mapped_verifier_acceptance"] = {
            "accepted": accepted,
            "proposed": proposed,
            "rate": accepted / proposed,
            "semantics": "Agreement with the approximate mapped-cache verifier, not native-32B acceptance.",
        }
    return result


def compare(
    mapped_rows: list[dict],
    reference_rows: list[dict],
    mapped_nll: dict[int, float],
    reference_nll: dict[int, float],
) -> dict:
    mapped_total = prompt_medians(mapped_rows, "total_latency_ms")
    ref_total = prompt_medians(reference_rows, "total_latency_ms")
    mapped_ttft = prompt_medians(mapped_rows, "ttft_ms")
    ref_ttft = prompt_medians(reference_rows, "ttft_ms")
    prompts = sorted(mapped_total)
    latency_ratios = [ref_total[prompt] / mapped_total[prompt] for prompt in prompts]
    ttft_ratios = [ref_ttft[prompt] / mapped_ttft[prompt] for prompt in prompts]
    nll_differences = [reference_nll[prompt] - mapped_nll[prompt] for prompt in prompts]
    mapped_lookup = {
        (int(row["prompt_index"]), int(row["repetition"])): row for row in mapped_rows
    }
    reference_lookup = {
        (int(row["prompt_index"]), int(row["repetition"])): row for row in reference_rows
    }
    shared = sorted(set(mapped_lookup) & set(reference_lookup))
    prefixes = [
        common_prefix(mapped_lookup[key]["token_ids"], reference_lookup[key]["token_ids"])
        for key in shared
    ]
    return {
        "paired_prompt_median_total_latency_ratio": {
            "direction": "reference/mapped; above one favors mapped",
            "geometric_mean": geometric_mean(latency_ratios),
            "per_prompt": latency_ratios,
            "prompt_bootstrap_geometric_mean_ci": bootstrap(latency_ratios, geometric_mean),
            "mapped_faster_prompts": sum(value > 1 for value in latency_ratios),
        },
        "paired_prompt_median_ttft_ratio": {
            "direction": "reference/mapped; above one favors mapped",
            "geometric_mean": geometric_mean(ttft_ratios),
            "per_prompt": ttft_ratios,
            "prompt_bootstrap_geometric_mean_ci": bootstrap(ttft_ratios, geometric_mean),
            "mapped_faster_prompts": sum(value > 1 for value in ttft_ratios),
        },
        "exact_runs": sum(
            mapped_lookup[key]["token_ids"] == reference_lookup[key]["token_ids"]
            for key in shared
        ),
        "compared_runs": len(shared),
        "common_prefix_tokens": {
            "mean": statistics.fmean(prefixes),
            "median": statistics.median(prefixes),
        },
        "paired_target_nll_difference": {
            "direction": "reference minus mapped; positive favors mapped likelihood",
            "mean": statistics.fmean(nll_differences),
            "per_prompt": nll_differences,
            "prompt_bootstrap_mean_ci": bootstrap(nll_differences),
            "mapped_lower_prompts": sum(value > 0 for value in nll_differences),
        },
    }


def summarize_task_quality(payload: dict) -> dict:
    semantics = payload.get("arm_semantics", {})
    expected_roles = {
        "native_8b": "native_source",
        "mapped_32b_fp8": "mapped_target_cache",
        "native_32b_fp8": "native_target",
    }
    if payload.get("case_count") != 128:
        raise ValueError("task-quality result must contain 128 cases")
    for arm, role in expected_roles.items():
        if semantics.get(arm, {}).get("role") != role:
            raise ValueError(f"missing configured arm semantics for {arm}")
    display = {
        "native_8b": "Native 4B",
        "mapped_32b_fp8": "Mapped 4B→32B",
        "native_32b_fp8": "Native 32B BF16",
    }
    output = {
        "case_count": payload["case_count"],
        "tasks": {},
        "arms": {},
        "paired_accuracy_differences": {},
        "legacy_arm_semantics": semantics,
    }
    for arm, name in display.items():
        overall = payload["aggregate"]["overall"][arm]
        output["arms"][arm] = {
            "display_name": name,
            "correct": overall["correct"],
            "count": overall["count"],
            "accuracy": overall["accuracy"],
        }
    for task in ("hellaswag", "piqa"):
        output["tasks"][task] = {
            arm: {
                "display_name": display[arm],
                **payload["aggregate"][task][arm],
            }
            for arm in display
        }
    rows = payload["rows"]
    for reference, key in (
        ("native_8b", "mapped_minus_native_4b"),
        ("native_32b_fp8", "mapped_minus_native_32b"),
    ):
        differences = [
            float(row["arms"]["mapped_32b_fp8"]["correct"])
            - float(row["arms"][reference]["correct"])
            for row in rows
        ]
        output["paired_accuracy_differences"][key] = {
            "percentage_points": 100 * statistics.fmean(differences),
            "case_bootstrap_mean_ci_percentage_points": {
                name: 100 * value
                for name, value in bootstrap(differences).items()
                if name in {"low", "high"}
            },
            "mapped_only_correct": sum(value > 0 for value in differences),
            "reference_only_correct": sum(value < 0 for value in differences),
        }
    return output


def main() -> None:
    for path in FILES.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    repeated = load(FILES["repeated_run"])
    repeated_nll = nll_by_arm_prompt(load(FILES["repeated_nll"]))
    grouped = rows_by_arm(repeated)
    expected = {
        "native_draft_greedy",
        "mapped_cache_approximate_speculative",
        "native_target_greedy",
    }
    if set(grouped) != expected or repeated.get("status") != "complete":
        raise ValueError("repeated confirmation is incomplete or has unexpected arms")
    for arm in expected:
        if len(grouped[arm]) != 24 or set(repeated_nll[arm]) != set(range(8)):
            raise ValueError(f"unexpected coverage for {arm}")

    mapped = grouped["mapped_cache_approximate_speculative"]
    draft = grouped["native_draft_greedy"]
    target = grouped["native_target_greedy"]
    single = rows_by_arm(load(FILES["single_run"]))
    eight = rows_by_arm(load(FILES["matched_8b_run"]))
    single_nll = nll_by_arm_prompt(load(FILES["single_nll"]))
    eight_nll = nll_by_arm_prompt(load(FILES["matched_8b_nll"]))
    task_quality = summarize_task_quality(load(FILES["task_quality"]))
    mapped4_single = single["mapped_cache_approximate_speculative"]
    mapped8_single = eight["mapped_cache_approximate_speculative"]
    comparison_4b_8b = compare(
        mapped4_single,
        mapped8_single,
        single_nll["mapped_cache_approximate_speculative"],
        eight_nll["mapped_cache_approximate_speculative"],
    )

    summary = {
        "schema_version": "kv-transfer-4b-confirmation/v2",
        "status": "complete",
        "generated_by": "analyze.py",
        "prompt_count": 8,
        "timing_repetitions": 3,
        "tokens_per_continuation": 256,
        "method": {
            "draft_model": repeated["draft_model"],
            "target_model": repeated["target_model"],
            "mapping_mode": repeated["mapping_mode"],
            "mapping_semantics": "Normalized-depth nearest-layer KV copy; learned mapper coefficients and recorded alpha are unused in direct mode.",
            "proposal_schedule": "adaptive 8→32",
            "repair_suffix_tokens": repeated["repair_suffix_tokens"],
            "authoritative_target_revalidation": False,
        },
        "arms": {
            arm: summarize_arm(grouped[arm], repeated_nll[arm], DISPLAY[arm])
            for arm in sorted(expected)
        },
        "comparisons": {
            "mapped_vs_native_4b": compare(
                mapped,
                draft,
                repeated_nll["mapped_cache_approximate_speculative"],
                repeated_nll["native_draft_greedy"],
            ),
            "mapped_vs_native_32b": compare(
                mapped,
                target,
                repeated_nll["mapped_cache_approximate_speculative"],
                repeated_nll["native_target_greedy"],
            ),
            "mapped_4b_vs_mapped_8b_single_run": comparison_4b_8b,
        },
        "task_quality": task_quality,
        "bootstrap": {
            "unit": "prompt; repeated timing rows are reduced to per-prompt medians",
            "method": "nonparametric percentile bootstrap",
            "seed": SEED,
            "resamples": BOOTSTRAPS,
        },
        "provenance": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in FILES.items()
        },
        "caveats": [
            "Mapped generation is approximate and is not native-32B-authoritative.",
            "Mapped-verifier proposal acceptance is not native-32B acceptance.",
            "Target NLL measures target likelihood of each arm's own continuation, not human quality or distance to native output.",
            "The 128 frozen multiple-choice cases provide task accuracy but cover only HellaSwag and PIQA; their case bootstrap does not represent all downstream tasks.",
            "Eight long FineWeb-Edu prompts are too narrow for a general quality claim.",
            "Arms ran in fixed sequential order on two H100s for mapped inference versus one H100 for each native baseline.",
            "The matched 8B comparison used a separate sequential model-loading run with one timing repetition.",
        ],
    }
    output = HERE / "summary-v2.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output} ({sha256(output)})")


if __name__ == "__main__":
    main()
