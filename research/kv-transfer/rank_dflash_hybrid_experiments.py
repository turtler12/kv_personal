#!/usr/bin/env python3
"""Validate and rank the CPU-only DFlash/KV-transfer experiment queue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_QUEUE = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "kv-transfer"
    / "dflash-hybrid-experiment-queue.json"
)


def _hour_range(row: dict[str, Any], key: str) -> tuple[float, float]:
    value = row.get(key, [0.0, 0.0])
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{row.get('id', '<unknown>')}: {key} must be [low, high]")
    low, high = (float(value[0]), float(value[1]))
    if low < 0 or high < low:
        raise ValueError(f"{row.get('id', '<unknown>')}: invalid {key}: {value}")
    return low, high


def validate(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.get("format") != "dflash-kv-transfer-hybrid-queue-v1":
        raise ValueError("unsupported queue format")
    rows = payload.get("experiments")
    if not isinstance(rows, list) or not rows:
        raise ValueError("experiments must be a non-empty list")
    seen: set[str] = set()
    for row in rows:
        experiment_id = row.get("id")
        if not isinstance(experiment_id, str) or not experiment_id:
            raise ValueError("every experiment needs a non-empty id")
        if experiment_id in seen:
            raise ValueError(f"duplicate experiment id: {experiment_id}")
        seen.add(experiment_id)
        _hour_range(row, "implementation_hours")
        _hour_range(row, "training_hours")
        probability = float(row.get("probability_frontier_beat", -1))
        if not 0 <= probability <= 1:
            raise ValueError(f"{experiment_id}: probability must be in [0, 1]")
        if float(row.get("screen_hours", -1)) < 0:
            raise ValueError(f"{experiment_id}: screen_hours must be non-negative")
        if row.get("training") == "required" and row.get("public_checkpoint") is not None:
            raise ValueError(
                f"{experiment_id}: a required-training row cannot claim a ready checkpoint"
            )
    for row in rows:
        unknown = set(row.get("depends_on", [])) - seen
        if unknown:
            raise ValueError(f"{row['id']}: unknown dependencies: {sorted(unknown)}")
    return rows


def worst_case_hours(row: dict[str, Any]) -> float:
    return (
        _hour_range(row, "implementation_hours")[1]
        + _hour_range(row, "training_hours")[1]
        + float(row["screen_hours"])
    )


def rank_rows(
    rows: list[dict[str, Any]], *, order: str, budget: float, include_controls: bool
) -> list[dict[str, Any]]:
    selected = [row for row in rows if include_controls or row.get("kind") != "control"]

    def recommended_key(row: dict[str, Any]) -> tuple[int, str]:
        return int(row["recommendation_rank"]), row["id"]

    def implementation_key(row: dict[str, Any]) -> tuple[float, float, str]:
        return (
            _hour_range(row, "implementation_hours")[1],
            -float(row["probability_frontier_beat"]),
            row["id"],
        )

    def probability_key(row: dict[str, Any]) -> tuple[float, float, str]:
        return (
            -float(row["probability_frontier_beat"]),
            worst_case_hours(row),
            row["id"],
        )

    if order == "recommended":
        key = recommended_key
    elif order == "implementation":
        key = implementation_key
    else:
        key = probability_key
    ranked = sorted(selected, key=key)
    for row in ranked:
        row["within_budget_worst_case"] = worst_case_hours(row) <= budget
    return ranked


def markdown(rows: list[dict[str, Any]], budget: float) -> str:
    lines = [
        f"| Rank | Experiment | Frontier | Impl. h | Total worst-case h | P(beat) | <= {budget:g}h | Checkpoint/training |",
        "|---:|---|---|---:|---:|---:|:---:|---|",
    ]
    for rank, row in enumerate(rows, 1):
        low, high = _hour_range(row, "implementation_hours")
        checkpoint = row.get("public_checkpoint") or "training required"
        lines.append(
            f"| {rank} | `{row['id']}` | {row['frontier']} | {low:g}-{high:g} | "
            f"{worst_case_hours(row):g} | {float(row['probability_frontier_beat']):.0%} | "
            f"{'yes' if row['within_budget_worst_case'] else 'no'} | {checkpoint} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--budget", type=float, default=10.0)
    parser.add_argument(
        "--order",
        choices=("recommended", "implementation", "probability"),
        default="recommended",
    )
    parser.add_argument("--include-controls", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit ranked JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.loads(args.queue.read_text())
    rows = rank_rows(
        validate(payload),
        order=args.order,
        budget=args.budget,
        include_controls=args.include_controls,
    )
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        print(markdown(rows, args.budget), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
