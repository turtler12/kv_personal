#!/usr/bin/env python3
"""Analyze independent repair-32 quality and long-context confirmation."""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEED = 20260831
BOOTSTRAPS = 10_000
RUN = HERE / "repair32-long-r3.json"
NLL = HERE / "repair32-long-r3-target-nll.json"
QUALITY = HERE / "repair32-quality-fresh128.json"
SELECTION_QUALITY = HERE.parent / "repair-tokens-32.json"
PROMPTS = ROOT / "prompts/final-confirmation-8k-prompts.txt"
MAPPED = "mapped_cache_approximate_speculative"
SOURCE = "native_draft_greedy"
TARGET = "native_target_greedy"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def bootstrap(values: list[float], fn=statistics.fmean) -> dict:
    rng = random.Random(SEED)
    count = len(values)
    draws = [float(fn([values[rng.randrange(count)] for _ in range(count)])) for _ in range(BOOTSTRAPS)]
    return {"low": quantile(draws, 0.025), "high": quantile(draws, 0.975), "confidence": 0.95, "resamples": BOOTSTRAPS, "seed": SEED}


def grouped_rows(payload: dict) -> dict[str, list[dict]]:
    output: dict[str, list[dict]] = defaultdict(list)
    for row in payload["results"]:
        output[row["arm"]].append(row)
    return output


def prompt_medians(rows: list[dict], field: str) -> dict[int, float]:
    values: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        values[int(row["prompt_index"])].append(float(row[field]))
    return {prompt: statistics.median(items) for prompt, items in values.items()}


def nll_by_arm(payload: dict) -> dict[str, dict[int, float]]:
    values: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in payload["rows"]:
        values[row["arm"]][int(row["prompt_index"])].append(float(row["target_nll"]))
    return {arm: {prompt: statistics.fmean(items) for prompt, items in prompts.items()} for arm, prompts in values.items()}


def common_prefix(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def arm_summary(rows: list[dict], nll: dict[int, float]) -> dict:
    result = {
        "runs": len(rows),
        "prompts": len({int(row["prompt_index"]) for row in rows}),
        "median_ttft_ms": statistics.median(float(row["ttft_ms"]) for row in rows),
        "median_total_latency_ms": statistics.median(float(row["total_latency_ms"]) for row in rows),
        "median_effective_tps": statistics.median(float(row["committed_tokens_per_second"]) for row in rows),
        "target_nll_prompt_macro_mean": statistics.fmean(nll.values()),
        "deterministic_prompts": sum(
            len({tuple(row["token_ids"]) for row in rows if int(row["prompt_index"]) == prompt}) == 1
            for prompt in sorted({int(row["prompt_index"]) for row in rows})
        ),
    }
    if rows[0]["arm"] == MAPPED:
        accepted = sum(int(row["draft_accepted"]) for row in rows)
        proposed = sum(int(row["draft_proposed"]) for row in rows)
        result["mapped_verifier_acceptance"] = {"accepted": accepted, "proposed": proposed, "rate": accepted / proposed}
    return result


def compare(mapped: list[dict], reference: list[dict], mapped_nll: dict[int, float], reference_nll: dict[int, float]) -> dict:
    mapped_total = prompt_medians(mapped, "total_latency_ms")
    ref_total = prompt_medians(reference, "total_latency_ms")
    mapped_ttft = prompt_medians(mapped, "ttft_ms")
    ref_ttft = prompt_medians(reference, "ttft_ms")
    prompts = sorted(mapped_total)
    latency = [ref_total[prompt] / mapped_total[prompt] for prompt in prompts]
    ttft = [ref_ttft[prompt] / mapped_ttft[prompt] for prompt in prompts]
    nll_delta = [reference_nll[prompt] - mapped_nll[prompt] for prompt in prompts]
    mapped_lookup = {(int(row["prompt_index"]), int(row["repetition"])): row for row in mapped}
    ref_lookup = {(int(row["prompt_index"]), int(row["repetition"])): row for row in reference}
    shared = sorted(set(mapped_lookup) & set(ref_lookup))
    return {
        "total_latency_ratio": {"direction": "reference/mapped; above one favors mapped", "geometric_mean": geometric_mean(latency), "prompt_bootstrap_geometric_mean_ci": bootstrap(latency, geometric_mean), "mapped_faster_prompts": sum(value > 1 for value in latency), "per_prompt": latency},
        "ttft_ratio": {"direction": "reference/mapped; above one favors mapped", "geometric_mean": geometric_mean(ttft), "prompt_bootstrap_geometric_mean_ci": bootstrap(ttft, geometric_mean), "mapped_faster_prompts": sum(value > 1 for value in ttft), "per_prompt": ttft},
        "target_nll_difference": {"direction": "reference minus mapped; positive favors mapped likelihood", "mean": statistics.fmean(nll_delta), "prompt_bootstrap_mean_ci": bootstrap(nll_delta), "mapped_lower_prompts": sum(value > 0 for value in nll_delta), "per_prompt": nll_delta},
        "exact_runs": sum(mapped_lookup[key]["token_ids"] == ref_lookup[key]["token_ids"] for key in shared),
        "compared_runs": len(shared),
        "mean_common_prefix_tokens": statistics.fmean(common_prefix(mapped_lookup[key]["token_ids"], ref_lookup[key]["token_ids"]) for key in shared),
    }


def quality_summary(payload: dict, excluded_ids: set[str]) -> dict:
    rows = [row for row in payload["rows"] if row["exact_id"] not in excluded_ids]
    arms = {}
    for arm in ("mapped_32b_fp8", "native_8b", "native_32b_fp8"):
        correct = sum(bool(row["arms"][arm]["correct"]) for row in rows)
        arms[arm] = {"correct": correct, "count": len(rows), "accuracy": correct / len(rows)}
    tasks = {}
    for task in ("hellaswag", "piqa"):
        selected = [row for row in rows if row["task"] == task]
        tasks[task] = {}
        for arm in ("mapped_32b_fp8", "native_8b", "native_32b_fp8"):
            correct = sum(bool(row["arms"][arm]["correct"]) for row in selected)
            tasks[task][arm] = {"correct": correct, "count": len(selected), "accuracy": correct / len(selected)}
    paired = {}
    for reference, name in (("native_8b", "mapped_minus_native_4b"), ("native_32b_fp8", "mapped_minus_native_32b")):
        values = [float(row["arms"]["mapped_32b_fp8"]["correct"]) - float(row["arms"][reference]["correct"]) for row in rows]
        ci = bootstrap(values)
        paired[name] = {"percentage_points": 100 * statistics.fmean(values), "case_bootstrap_mean_ci_percentage_points": {"low": 100 * ci["low"], "high": 100 * ci["high"], "confidence": ci["confidence"], "resamples": ci["resamples"], "seed": ci["seed"]}}
    return {"case_count": len(rows), "arms": arms, "tasks": tasks, "paired": paired}


def main() -> None:
    run = load(RUN)
    nll = load(NLL)
    quality = load(QUALITY)
    selection = load(SELECTION_QUALITY)
    rows = grouped_rows(run)
    nlls = nll_by_arm(nll)
    quality_ids = {row["exact_id"] for row in quality["rows"]}
    selection_ids = {row["exact_id"] for row in selection["rows"]}
    overlap_ids = quality_ids & selection_ids
    disjoint_quality_count = len(quality_ids - selection_ids)
    if len(quality_ids) != 128 or disjoint_quality_count < 120:
        raise ValueError("quality confirmation must retain at least 120 cases disjoint from selection")
    if run.get("repair_suffix_tokens") != 32:
        raise ValueError("long-context run is not repair-32")
    prompt_lines = PROMPTS.read_text().splitlines()
    if len(prompt_lines) != 8 or len(rows[MAPPED]) != 24:
        raise ValueError("expected eight prompts and three mapped repetitions")
    result = {
        "format": "qwen3-4b-to-32b-repair32-final-confirmation-v1",
        "policy": {"mapping_mode": "direct nearest-depth copy", "repair_suffix_tokens": 32, "proposal_schedule": "adaptive 8→32", "semantics": "approximate mapped-cache verifier; not native-32B-authoritative"},
        "artifacts": {name: {"path": str(path.relative_to(HERE.parents[5])), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size} for name, path in {"run": RUN, "nll": NLL, "quality": QUALITY, "selection_quality": SELECTION_QUALITY, "prompts": PROMPTS}.items()},
        "quality_case_overlap_with_selection": len(overlap_ids),
        "quality": quality_summary(quality, overlap_ids),
        "long_context": {
            "arms": {arm: arm_summary(rows[arm], nlls[arm]) for arm in (MAPPED, SOURCE, TARGET)},
            "mapped_vs_native_4b": compare(rows[MAPPED], rows[SOURCE], nlls[MAPPED], nlls[SOURCE]),
            "mapped_vs_native_32b": compare(rows[MAPPED], rows[TARGET], nlls[MAPPED], nlls[TARGET]),
        },
        "promotion_gates": {
            "quality_at_least_native_4b": None,
            "latency_faster_than_native_32b_on_all_prompts": None,
            "latency_speedup_ci_lower_above_one": None,
        },
        "limitations": ["Approximate mapped-cache output is not native-32B output.", "Quality confirmation reports the 126 cases disjoint from repair-width selection; two neutral overlapping PIQA cases are excluded.", "HellaSwag uses unnormalized full-choice likelihood.", "Timing is batch one on eight FineWeb-Edu prompts with fixed arm order."],
    }
    result["promotion_gates"]["quality_at_least_native_4b"] = result["quality"]["arms"]["mapped_32b_fp8"]["accuracy"] >= result["quality"]["arms"]["native_8b"]["accuracy"]
    speed = result["long_context"]["mapped_vs_native_32b"]["total_latency_ratio"]
    result["promotion_gates"]["latency_faster_than_native_32b_on_all_prompts"] = speed["mapped_faster_prompts"] == 8
    result["promotion_gates"]["latency_speedup_ci_lower_above_one"] = speed["prompt_bootstrap_geometric_mean_ci"]["low"] > 1
    output = HERE / "summary.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "gates": result["promotion_gates"]}))


if __name__ == "__main__":
    main()
