#!/usr/bin/env python3
"""Aggregate the frozen residual-v2 Stage A ablation with paired bootstrap CIs."""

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
    deltas: list[float], *, resamples: int = 10_000, seed: int = 20260825
) -> list[float]:
    rng = random.Random(seed)
    n = len(deltas)
    means = [statistics.fmean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(resamples)]
    return [percentile(means, 0.025), percentile(means, 0.975)]


def load_arm(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(f"expected exactly one frozen scale in {path}")
    row = payload[0]
    if row["residual_scale"] != 1.0 or len(row["samples"]) != 8:
        raise ValueError(f"unexpected Stage A scale or sample count in {path}")
    return row, row["samples"]


def aggregate(stage_root: Path) -> dict[str, Any]:
    paths = sorted(stage_root.glob("A*/source-teacher-eval/validation_scale_sweep.json"))
    if len(paths) != 6:
        raise ValueError(f"expected six complete arms, found {len(paths)}")

    arms: list[dict[str, Any]] = []
    baseline: dict[str, Any] | None = None
    for index, path in enumerate(paths):
        row, samples = load_arm(path)
        source = [float(item["source_teacher_kl"]) for item in samples]
        ridge_source = [float(item["ridge_source_teacher_kl"]) for item in samples]
        native = [float(item["native_8b_anchor_kl"]) for item in samples]
        ridge_native = [float(item["ridge_native_8b_anchor_kl"]) for item in samples]
        top1 = [float(item["residual_top1"]) for item in samples]
        ridge_top1 = [float(item["ridge_top1"]) for item in samples]
        deltas = [candidate - ridge for candidate, ridge in zip(source, ridge_source, strict=True)]
        source_mean = statistics.fmean(source)
        ridge_source_mean = statistics.fmean(ridge_source)
        native_mean = statistics.fmean(native)
        ridge_native_mean = statistics.fmean(ridge_native)
        if baseline is None:
            baseline = {
                "id": "A0-ridge-k2",
                "source_teacher_kl": ridge_source_mean,
                "native_8b_anchor_kl": ridge_native_mean,
                "teacher_top1_agreement": statistics.fmean(ridge_top1),
                "sample_count": len(samples),
            }
        else:
            for key, observed in (
                ("source_teacher_kl", ridge_source_mean),
                ("native_8b_anchor_kl", ridge_native_mean),
                ("teacher_top1_agreement", statistics.fmean(ridge_top1)),
            ):
                if abs(float(baseline[key]) - observed) > 1e-12:
                    raise ValueError(f"paired ridge baseline differs across arms for {key}")
        arm_dir = path.parents[1]
        timing_path = arm_dir / "train-timing.json"
        timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        checkpoint_meta = json.loads(
            (arm_dir / "selection_summary.json").read_text(encoding="utf-8")
        )
        arms.append(
            {
                "id": arm_dir.name,
                "residual_kind": checkpoint_meta["residual_kind"],
                "training_objective": checkpoint_meta["rollout_objective"],
                "feature_mode": checkpoint_meta["feature_mode"],
                "rank": checkpoint_meta["rank"],
                "native_8b_anchor_weight": checkpoint_meta["native_8b_anchor_weight"],
                "source_teacher_kl": source_mean,
                "source_teacher_delta_vs_ridge": statistics.fmean(deltas),
                "source_teacher_delta_95ci": paired_bootstrap_ci(deltas, seed=20260825 + index),
                "source_teacher_relative_improvement_percent": 100 * (ridge_source_mean - source_mean) / ridge_source_mean,
                "native_8b_anchor_kl": native_mean,
                "native_8b_anchor_change_percent": 100 * (native_mean - ridge_native_mean) / ridge_native_mean,
                "teacher_top1_agreement": statistics.fmean(top1),
                "better_than_ridge_samples": sum(delta < 0 for delta in deltas),
                "sample_count": len(samples),
                "train_elapsed_seconds": timing.get("elapsed_seconds"),
                "finite": all(value == value and abs(value) != float("inf") for value in source + native),
            }
        )

    # Frozen priority: source-teacher KL, native anchor KL, teacher top-1,
    # lower rank, then lower measured training time.
    ranked = sorted(
        arms,
        key=lambda arm: (
            arm["source_teacher_kl"],
            arm["native_8b_anchor_kl"],
            -arm["teacher_top1_agreement"],
            arm["rank"],
            arm["train_elapsed_seconds"] or float("inf"),
        ),
    )
    promoted = [arm["id"] for arm in ranked[:2]]
    assert baseline is not None
    return {
        "schema_version": "kv-transfer-residual-v2-stage-a-summary/v1",
        "stage": "A",
        "selection_blinded_to_end_tasks": True,
        "paired_bootstrap_resamples": 10_000,
        "baseline": baseline,
        "arms": arms,
        "ranking": [arm["id"] for arm in ranked],
        "promoted_to_stage_b": promoted,
        "stage_a_conclusion": (
            f"{ranked[0]['id']} ranked first with "
            f"{ranked[0]['source_teacher_relative_improvement_percent']:.2f}% lower "
            "held-out source-teacher KL than frozen ridge."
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
