#!/usr/bin/env python3
"""Analyze the frozen Qwen3-4B to 32B exact suffix-repair quality sweep."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20260831
BOOTSTRAPS = 10_000
FRACTIONS = (0.25, 0.5, 0.75, 0.9)
ARMS = {
    "mapped_32b_fp8": "Mapped 4B→32B",
    "native_8b": "Native 4B",
    "native_32b_fp8": "Native 32B BF16",
}


def artifact(fraction: float) -> Path:
    return HERE / f"repair-fraction-{str(fraction).replace('.', 'p')}.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap_mean(values: list[float]) -> dict:
    rng = random.Random(SEED)
    count = len(values)
    draws = [
        statistics.fmean(values[rng.randrange(count)] for _ in range(count))
        for _ in range(BOOTSTRAPS)
    ]
    return {
        "low": quantile(draws, 0.025),
        "high": quantile(draws, 0.975),
        "confidence": 0.95,
        "resamples": BOOTSTRAPS,
        "seed": SEED,
    }


def summarize_arm(rows: list[dict], arm: str) -> dict:
    correct = sum(bool(row["arms"][arm]["correct"]) for row in rows)
    count = len(rows)
    return {
        "display_name": ARMS[arm],
        "correct": correct,
        "count": count,
        "accuracy": correct / count,
    }


def paired_difference(rows: list[dict], reference: str) -> dict:
    differences = [
        float(row["arms"]["mapped_32b_fp8"]["correct"])
        - float(row["arms"][reference]["correct"])
        for row in rows
    ]
    ci = bootstrap_mean(differences)
    return {
        "direction": f"mapped minus {ARMS[reference]}",
        "percentage_points": 100 * statistics.fmean(differences),
        "case_bootstrap_mean_ci_percentage_points": {
            "low": 100 * ci["low"],
            "high": 100 * ci["high"],
            "confidence": ci["confidence"],
            "resamples": ci["resamples"],
            "seed": ci["seed"],
        },
        "mapped_only_correct": sum(value > 0 for value in differences),
        "reference_only_correct": sum(value < 0 for value in differences),
    }


def main() -> None:
    payloads = [(fraction, artifact(fraction), load(artifact(fraction))) for fraction in FRACTIONS]
    reference_ids = [row["exact_id"] for row in payloads[0][2]["rows"]]
    if len(reference_ids) != 128 or len(set(reference_ids)) != 128:
        raise ValueError("expected exactly 128 unique frozen cases")

    results: list[dict] = []
    baseline_predictions: dict[str, list[int]] | None = None
    for fraction, path, payload in payloads:
        rows = payload["rows"]
        if [row["exact_id"] for row in rows] != reference_ids:
            raise ValueError(f"case order or identity changed for fraction {fraction}")
        if payload.get("mapper", {}).get("repair_suffix_fraction") != fraction:
            raise ValueError(f"repair fraction metadata mismatch for {fraction}")
        semantics = payload.get("arm_semantics", {})
        expected_roles = {
            "mapped_32b_fp8": "mapped_target_cache",
            "native_8b": "native_source",
            "native_32b_fp8": "native_target",
        }
        for arm, role in expected_roles.items():
            if semantics.get(arm, {}).get("role") != role:
                raise ValueError(f"missing arm semantics for {arm} at fraction {fraction}")

        current_baselines = {
            arm: [int(row["arms"][arm]["prediction"]) for row in rows]
            for arm in ("native_8b", "native_32b_fp8")
        }
        if baseline_predictions is None:
            baseline_predictions = current_baselines
        elif current_baselines != baseline_predictions:
            raise ValueError("native baseline predictions changed across repair fractions")

        effective = [int(row["effective_repair_suffix_tokens"]) for row in rows]
        task_rows = {
            task: [row for row in rows if row["task"] == task]
            for task in ("hellaswag", "piqa")
        }
        results.append(
            {
                "repair_suffix_fraction": fraction,
                "artifact": {
                    "path": str(path.relative_to(HERE.parents[4])),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                },
                "effective_repair_suffix_tokens": {
                    "min": min(effective),
                    "median": statistics.median(effective),
                    "max": max(effective),
                    "mean": statistics.fmean(effective),
                },
                "overall": {arm: summarize_arm(rows, arm) for arm in ARMS},
                "tasks": {
                    task: {arm: summarize_arm(selected, arm) for arm in ARMS}
                    for task, selected in task_rows.items()
                },
                "paired": {
                    "mapped_minus_native_4b": paired_difference(rows, "native_8b"),
                    "mapped_minus_native_32b": paired_difference(rows, "native_32b_fp8"),
                },
            }
        )

    passing = [
        row
        for row in results
        if row["overall"]["mapped_32b_fp8"]["accuracy"]
        >= row["overall"]["native_8b"]["accuracy"]
    ]
    summary = {
        "format": "qwen3-4b-to-32b-quality-repair-sweep-v1",
        "case_count": len(reference_ids),
        "selection_rule": "Smallest tested exact target suffix-repair fraction whose mapped overall accuracy is at least native 4B accuracy on the frozen 128-case set.",
        "selected_fraction": passing[0]["repair_suffix_fraction"] if passing else None,
        "quality_gate_passed": bool(passing),
        "results": results,
        "limitations": [
            "HellaSwag uses unnormalized full-choice log likelihood, not canonical acc_norm.",
            "Passing this frozen set is a selection result and requires long-context speed confirmation plus a fresh quality confirmation before a general claim.",
            "Suffix repair recomputes target-model prompt tokens and can erase the KV-transfer TTFT advantage.",
        ],
    }
    destination = HERE / "summary.json"
    destination.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(destination), "selected_fraction": summary["selected_fraction"], "quality_gate_passed": summary["quality_gate_passed"]}))


if __name__ == "__main__":
    main()
