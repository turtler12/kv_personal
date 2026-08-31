#!/usr/bin/env python3
"""Analyze absolute target suffix-repair widths for Qwen3-4B to 32B mapping."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20260831
BOOTSTRAPS = 10_000
WIDTHS = (0, 8, 16, 32, 64)
ARMS = {
    "mapped_32b_fp8": "Mapped 4B→32B",
    "native_8b": "Native 4B",
    "native_32b_fp8": "Native 32B BF16",
}


def path_for(width: int) -> Path:
    if width == 0:
        return HERE.parent / "4b-confirmation" / "4b-mc-quality-128.json"
    return HERE / f"repair-tokens-{width}.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap(values: list[float]) -> dict:
    rng = random.Random(SEED)
    n = len(values)
    draws = [statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(BOOTSTRAPS)]
    return {
        "low": quantile(draws, 0.025),
        "high": quantile(draws, 0.975),
        "confidence": 0.95,
        "resamples": BOOTSTRAPS,
        "seed": SEED,
    }


def arm_summary(rows: list[dict], arm: str) -> dict:
    correct = sum(bool(row["arms"][arm]["correct"]) for row in rows)
    return {"display_name": ARMS[arm], "correct": correct, "count": len(rows), "accuracy": correct / len(rows)}


def paired(rows: list[dict], reference: str) -> dict:
    values = [
        float(row["arms"]["mapped_32b_fp8"]["correct"])
        - float(row["arms"][reference]["correct"])
        for row in rows
    ]
    ci = bootstrap(values)
    return {
        "direction": f"mapped minus {ARMS[reference]}",
        "percentage_points": 100 * statistics.fmean(values),
        "case_bootstrap_mean_ci_percentage_points": {
            "low": 100 * ci["low"],
            "high": 100 * ci["high"],
            "confidence": ci["confidence"],
            "resamples": ci["resamples"],
            "seed": ci["seed"],
        },
        "mapped_only_correct": sum(value > 0 for value in values),
        "reference_only_correct": sum(value < 0 for value in values),
    }


def latency_summary(width: int) -> dict:
    path = HERE / "token-latency-smoke" / f"repair-{width}.json"
    payload = load(path)
    rows = {row["arm"]: row for row in payload["results"]}
    expected = {
        "mapped_cache_approximate_speculative",
        "native_draft_greedy",
        "native_target_greedy",
    }
    if set(rows) != expected:
        raise ValueError(f"unexpected latency arms at width {width}")
    if int(payload["repair_suffix_tokens"]) != width:
        raise ValueError(f"latency repair width mismatch at {width}")
    mapped = rows["mapped_cache_approximate_speculative"]
    native_4b = rows["native_draft_greedy"]
    native_32b = rows["native_target_greedy"]
    return {
        "artifact": {
            "path": str(path.relative_to(HERE.parents[4])),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        },
        "prompt_count": 1,
        "generated_tokens": len(mapped["token_ids"]),
        "mapped": {
            "ttft_ms": float(mapped["ttft_ms"]),
            "total_latency_ms": float(mapped["total_latency_ms"]),
            "effective_tps": float(mapped["committed_tokens_per_second"]),
            "accepted": int(mapped["draft_accepted"]),
            "proposed": int(mapped["draft_proposed"]),
            "mapped_verifier_acceptance": int(mapped["draft_accepted"])
            / int(mapped["draft_proposed"]),
        },
        "native_4b": {
            "ttft_ms": float(native_4b["ttft_ms"]),
            "total_latency_ms": float(native_4b["total_latency_ms"]),
            "effective_tps": float(native_4b["committed_tokens_per_second"]),
        },
        "native_32b_bf16": {
            "ttft_ms": float(native_32b["ttft_ms"]),
            "total_latency_ms": float(native_32b["total_latency_ms"]),
            "effective_tps": float(native_32b["committed_tokens_per_second"]),
        },
        "native_32b_over_mapped_total_latency_ratio": float(
            native_32b["total_latency_ms"]
        )
        / float(mapped["total_latency_ms"]),
        "native_32b_over_mapped_ttft_ratio": float(native_32b["ttft_ms"])
        / float(mapped["ttft_ms"]),
        "native_4b_over_mapped_total_latency_ratio": float(
            native_4b["total_latency_ms"]
        )
        / float(mapped["total_latency_ms"]),
    }


def main() -> None:
    payloads = [(width, path_for(width), load(path_for(width))) for width in WIDTHS]
    case_ids = [row["exact_id"] for row in payloads[0][2]["rows"]]
    if len(case_ids) != 128 or len(set(case_ids)) != 128:
        raise ValueError("expected 128 unique frozen cases")
    baseline_predictions: dict[str, list[int]] | None = None
    results = []
    for width, path, payload in payloads:
        rows = payload["rows"]
        if [row["exact_id"] for row in rows] != case_ids:
            raise ValueError(f"case identities changed at width {width}")
        if width and payload.get("mapper", {}).get("repair_suffix_tokens") != width:
            raise ValueError(f"repair width metadata mismatch at {width}")
        current_baselines = {
            arm: [int(row["arms"][arm]["prediction"]) for row in rows]
            for arm in ("native_8b", "native_32b_fp8")
        }
        if baseline_predictions is None:
            baseline_predictions = current_baselines
        elif baseline_predictions != current_baselines:
            raise ValueError("native baselines changed across fixed widths")
        effective = [int(row["effective_repair_suffix_tokens"]) for row in rows]
        task_rows = {task: [row for row in rows if row["task"] == task] for task in ("hellaswag", "piqa")}
        results.append(
            {
                "requested_repair_suffix_tokens": width,
                "artifact": {
                    "path": str(path.relative_to(HERE.parents[4])),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "bytes": path.stat().st_size,
                },
                "effective_repair_suffix_tokens": {
                    "min": min(effective),
                    "median": statistics.median(effective),
                    "max": max(effective),
                    "mean": statistics.fmean(effective),
                },
                "overall": {arm: arm_summary(rows, arm) for arm in ARMS},
                "tasks": {task: {arm: arm_summary(selected, arm) for arm in ARMS} for task, selected in task_rows.items()},
                "paired": {
                    "mapped_minus_native_4b": paired(rows, "native_8b"),
                    "mapped_minus_native_32b": paired(rows, "native_32b_fp8"),
                },
                "long_context_latency_smoke": latency_summary(width),
            }
        )
    point_passes = [row for row in results if row["overall"]["mapped_32b_fp8"]["accuracy"] >= row["overall"]["native_8b"]["accuracy"]]
    strict_passes = [row for row in results if row["paired"]["mapped_minus_native_4b"]["case_bootstrap_mean_ci_percentage_points"]["low"] >= 0]
    summary = {
        "format": "qwen3-4b-to-32b-fixed-repair-sweep-v1",
        "case_count": len(case_ids),
        "point_gate": "Mapped accuracy at least native 4B accuracy on the frozen 128 cases.",
        "strict_gate": "Paired 95% case-bootstrap lower bound for mapped minus native 4B accuracy is nonnegative.",
        "selected_point_gate_width": point_passes[0]["requested_repair_suffix_tokens"] if point_passes else None,
        "selected_strict_gate_width": strict_passes[0]["requested_repair_suffix_tokens"] if strict_passes else None,
        "results": results,
        "limitations": [
            "Widths were selected on this frozen 128-case set and require independent confirmation.",
            "HellaSwag uses unnormalized full-choice log likelihood, not canonical acc_norm.",
            "Task prompts are short; a fixed-width success must be timed separately on long contexts.",
        ],
    }
    output = HERE / "token-summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "point_width": summary["selected_point_gate_width"], "strict_width": summary["selected_strict_gate_width"]}))


if __name__ == "__main__":
    main()
