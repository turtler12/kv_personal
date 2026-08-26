#!/usr/bin/env python3
"""Apply frozen two-window promotion gates to residual-v2 Stage B outputs."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def paired_bootstrap_ci(
    deltas: list[float], *, seed: int, resamples: int = 10_000
) -> list[float]:
    rng = random.Random(seed)
    n = len(deltas)
    means = [statistics.fmean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(resamples)]
    return [percentile(means, 0.025), percentile(means, 0.975)]


def summarize_scale(
    arm: str, window: str, row: dict[str, Any], *, seed: int
) -> dict[str, Any]:
    samples = row["samples"]
    source = [float(item["source_teacher_kl"]) for item in samples]
    ridge_source = [float(item["ridge_source_teacher_kl"]) for item in samples]
    native = [float(item["native_8b_anchor_kl"]) for item in samples]
    ridge_native = [float(item["ridge_native_8b_anchor_kl"]) for item in samples]
    deltas = [candidate - ridge for candidate, ridge in zip(source, ridge_source, strict=True)]
    source_mean = statistics.fmean(source)
    ridge_source_mean = statistics.fmean(ridge_source)
    native_mean = statistics.fmean(native)
    ridge_native_mean = statistics.fmean(ridge_native)
    relative_improvement = 100 * (ridge_source_mean - source_mean) / ridge_source_mean
    native_change = 100 * (native_mean - ridge_native_mean) / ridge_native_mean
    ci = paired_bootstrap_ci(deltas, seed=seed)
    finite = all(value == value and abs(value) != float("inf") for value in source + native)
    gates = {
        "source_teacher_relative_improvement_at_least_10_percent": relative_improvement >= 10,
        "paired_95ci_upper_below_zero": ci[1] < 0,
        "native_8b_anchor_worsening_at_most_10_percent": native_change <= 10,
        "finite": finite,
    }
    return {
        "arm": arm,
        "window": window,
        "residual_scale": float(row["residual_scale"]),
        "sample_count": len(samples),
        "source_teacher_kl": source_mean,
        "ridge_source_teacher_kl": ridge_source_mean,
        "source_teacher_delta": statistics.fmean(deltas),
        "source_teacher_delta_95ci": ci,
        "source_teacher_relative_improvement_percent": relative_improvement,
        "native_8b_anchor_kl": native_mean,
        "ridge_native_8b_anchor_kl": ridge_native_mean,
        "native_8b_anchor_change_percent": native_change,
        "teacher_top1_agreement": statistics.fmean(float(item["residual_top1"]) for item in samples),
        "better_than_ridge_samples": sum(delta < 0 for delta in deltas),
        "gates": gates,
        "passes": all(gates.values()),
    }


def aggregate(stage_root: Path) -> dict[str, Any]:
    arms = sorted(path for path in stage_root.glob("B*") if path.is_dir())
    if len(arms) != 2:
        raise ValueError(f"expected two Stage B candidates, found {len(arms)}")
    rows: list[dict[str, Any]] = []
    for arm_index, arm_dir in enumerate(arms):
        for window_index, (window, relative) in enumerate(
            (
                ("primary", "primary-scale-eval/validation_scale_sweep.json"),
                ("second_untouched", "second-untouched-scale-eval/validation_scale_sweep.json"),
            )
        ):
            payload = json.loads((arm_dir / relative).read_text(encoding="utf-8"))
            if sorted(item["residual_scale"] for item in payload) != [0.5, 1.0]:
                raise ValueError(f"unexpected scale sweep in {arm_dir / relative}")
            for scale_index, row in enumerate(payload):
                rows.append(
                    summarize_scale(
                        arm_dir.name,
                        window,
                        row,
                        seed=20260825 + 100 * arm_index + 10 * window_index + scale_index,
                    )
                )

    primary = [row for row in rows if row["window"] == "primary"]
    # Freeze one scale per candidate using only the primary window.
    best_per_candidate = [
        min(
            (row for row in primary if row["arm"] == arm.name),
            key=lambda row: (
                not row["passes"],
                row["source_teacher_kl"],
                row["native_8b_anchor_kl"],
                -row["teacher_top1_agreement"],
                row["residual_scale"],
            ),
        )
        for arm in arms
    ]
    primary_ranking = sorted(
        best_per_candidate,
        key=lambda row: (
            not row["passes"],
            row["source_teacher_kl"],
            row["native_8b_anchor_kl"],
            -row["teacher_top1_agreement"],
            row["arm"],
        ),
    )
    selected_primary = primary_ranking[0]
    repeated = next(
        row
        for row in rows
        if row["window"] == "second_untouched"
        and row["arm"] == selected_primary["arm"]
        and row["residual_scale"] == selected_primary["residual_scale"]
    )
    promoted = bool(selected_primary["passes"] and repeated["passes"])
    return {
        "schema_version": "kv-transfer-residual-v2-stage-b-summary/v1",
        "paired_bootstrap_resamples": 10_000,
        "selection_blinded_to_end_tasks": True,
        "rows": rows,
        "primary_candidate_ranking": [
            {"arm": row["arm"], "residual_scale": row["residual_scale"]}
            for row in primary_ranking
        ],
        "frozen_primary_selection": {
            "arm": selected_primary["arm"],
            "residual_scale": selected_primary["residual_scale"],
        },
        "selected_primary_result": selected_primary,
        "selected_second_untouched_result": repeated,
        "promoted_to_stage_c": promoted,
        "conclusion": (
            f"{selected_primary['arm']} at scale {selected_primary['residual_scale']:.1f} "
            + (
                "passed both frozen Stage B windows."
                if promoted
                else "failed at least one frozen Stage B promotion gate."
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(args.stage_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
