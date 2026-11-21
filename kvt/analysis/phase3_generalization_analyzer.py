"""Summarize phase-three content/dynamics and stage-factorial generalization scans.

The analyzer is CPU-only. It combines two compact causal-patch scans, one per
transfer direction, with three endpoint-only stage scans per direction. Outputs
are designed for both downstream scripts and a concise experiment summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kvt.analysis.content_dynamics_analyzer import analyze_content_dynamics
from kvt.analysis.stage_factorial_analyzer import analyze_stage_factorial

_STAGE_SELECTIONS = ("native-identity", "identity-final", "native-final")


def _finite(values: Sequence[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def _distribution(values: Sequence[float | None]) -> dict[str, Any]:
    kept = _finite(values)
    return {
        "count": len(kept),
        "median": statistics.median(kept) if kept else None,
        "min": min(kept) if kept else None,
        "max": max(kept) if kept else None,
        "negative_count": sum(value < 0 for value in kept),
        "zero_count": sum(value == 0 for value in kept),
        "positive_count": sum(value > 0 for value in kept),
        "outlier_below_zero_count": sum(value < 0 for value in kept),
        "outlier_above_one_count": sum(value > 1 for value in kept),
    }


def _category(item: Mapping[str, Any], overrides: Mapping[str, str]) -> str:
    item_id = str(item["item_id"])
    if item_id in overrides:
        return overrides[item_id]
    for container in (item, item.get("meta"), item.get("metadata")):
        if isinstance(container, Mapping):
            for key in ("category", "primary_category", "question_type"):
                value = container.get(key)
                if value is not None and str(value):
                    return str(value)
    return "uncategorized"


def _items(scan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = {str(item["item_id"]): item for item in scan.get("items", [])}
    if not rows:
        raise ValueError("every scan must contain a non-empty items list")
    if len(rows) != len(scan["items"]):
        raise ValueError("scan has duplicate item IDs")
    return rows


def _coverage(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        grouped.setdefault((str(row["direction"]), str(row["category"])), set()).add(str(row["item_id"]))
    return [
        {"direction": direction, "category": category, "item_count": len(item_ids), "item_ids": sorted(item_ids)}
        for (direction, category), item_ids in sorted(grouped.items())
    ]


def analyze_phase3_generalization(
    content_scans: Mapping[str, Mapping[str, Any]],
    stage_scans: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    categories: Mapping[str, str] | None = None,
    agreement_atol: float = 0.0,
) -> dict[str, Any]:
    """Combine two directions of compact content and endpoint-only stage scans."""
    if not content_scans or set(content_scans) != set(stage_scans):
        raise ValueError("content and stage scans must have the same non-empty direction labels")
    if len(content_scans) != 2:
        raise ValueError("exactly two directions are required")
    category_overrides = dict(categories or {})

    content_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    expected_items: set[str] | None = None
    source: dict[str, Any] = {}

    for direction in sorted(content_scans):
        content_scan = content_scans[direction]
        content_items = _items(content_scan)
        item_ids = set(content_items)
        selections = stage_scans[direction]
        if set(selections) != set(_STAGE_SELECTIONS):
            raise ValueError(f"direction {direction!r} must contain exactly {list(_STAGE_SELECTIONS)} stage scans")
        stage_item_sets = {selection: set(_items(scan)) for selection, scan in selections.items()}
        if any(ids != item_ids for ids in stage_item_sets.values()):
            raise ValueError(f"direction {direction!r} content and stage scans do not cover identical item IDs")
        if expected_items is None:
            expected_items = item_ids
        elif item_ids != expected_items:
            raise ValueError("both directions must cover identical item IDs")

        content_analysis = analyze_content_dynamics(content_scan)
        effects = [
            row for row in content_analysis["effects"]
            if row["family"] == "content_dynamics"
            and row["granularity"] == "whole_cache"
            and row["role"] in {"content", "dynamics"}
        ]
        indexed: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
        for row in effects:
            indexed.setdefault((str(row["item_id"]), str(row["direction"])), {})[str(row["role"])] = row
        for (item_id, base_direction), roles in sorted(indexed.items()):
            if set(roles) != {"content", "dynamics"}:
                raise ValueError(f"item {item_id!r} {base_direction} lacks a whole-cache content/dynamics pair")
            content_fraction = roles["content"]["projection_fraction_on_full"]
            dynamics_fraction = roles["dynamics"]["projection_fraction_on_full"]
            content_rows.append({
                "direction": direction,
                "category": _category(content_items[item_id], category_overrides),
                "item_id": item_id,
                "patch_direction": base_direction,
                "content_donor_fraction": content_fraction,
                "dynamics_donor_fraction": dynamics_fraction,
                "content_minus_dynamics": (
                    content_fraction - dynamics_fraction
                    if content_fraction is not None and dynamics_fraction is not None else None
                ),
                "content_dominant": (
                    content_fraction > dynamics_fraction
                    if content_fraction is not None and dynamics_fraction is not None else None
                ),
                "content_sign": None if content_fraction is None else (1 if content_fraction > 0 else -1 if content_fraction < 0 else 0),
                "dynamics_sign": None if dynamics_fraction is None else (1 if dynamics_fraction > 0 else -1 if dynamics_fraction < 0 else 0),
            })
        covered_content_items = {item_id for item_id, _ in indexed}
        if covered_content_items != item_ids:
            missing = sorted(item_ids - covered_content_items)
            raise ValueError(f"direction {direction!r} lacks whole-cache content/dynamics effects for items {missing}")

        stage_analysis = analyze_stage_factorial(selections, agreement_atol=agreement_atol)
        for row in stage_analysis["items"]:
            item_id = str(row["item_id"])
            stage1 = row["stage1_projection_fraction_on_full"]
            stage2 = row["stage2_projection_fraction_on_full"]
            stage_rows.append({
                "direction": direction,
                "category": _category(content_items[item_id], category_overrides),
                "item_id": item_id,
                "shared_target_token_count": row["shared_target_token_count"],
                "stage1_projection_fraction": stage1,
                "stage2_projection_fraction": stage2,
                "stage1_cosine_with_full": row["stage1_cosine_with_full"],
                "stage2_cosine_with_full": row["stage2_cosine_with_full"],
                "stage1_minus_stage2": stage1 - stage2 if stage1 is not None and stage2 is not None else None,
                "stage1_dominant": stage1 > stage2 if stage1 is not None and stage2 is not None else None,
                "stage1_sign": None if stage1 is None else (1 if stage1 > 0 else -1 if stage1 < 0 else 0),
                "stage2_sign": None if stage2 is None else (1 if stage2 > 0 else -1 if stage2 < 0 else 0),
            })
        source[direction] = {
            "pair": content_scan.get("pair"),
            "map_name": content_scan.get("map_name"),
            "eval_id": content_scan.get("eval_id"),
        }

    if len(expected_items or ()) != 12:
        raise ValueError(f"phase-three scans must cover exactly 12 shared items, got {len(expected_items or ())}")

    content_support_items: dict[tuple[str, str], list[bool]] = {}
    for row in content_rows:
        if row["content_dominant"] is not None:
            content_support_items.setdefault((row["direction"], row["item_id"]), []).append(row["content_dominant"])
    content_item_support = sum(bool(values) and all(values) for values in content_support_items.values())
    stage_item_support = sum(row["stage1_dominant"] is True for row in stage_rows)
    content_by_item: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in content_rows:
        content_by_item.setdefault((row["direction"], row["item_id"]), []).append(row)
    per_item = []
    for stage_row in stage_rows:
        rows = content_by_item[(stage_row["direction"], stage_row["item_id"])]
        content_values = _finite([row["content_donor_fraction"] for row in rows])
        dynamics_values = _finite([row["dynamics_donor_fraction"] for row in rows])
        content_median = statistics.median(content_values) if content_values else None
        dynamics_median = statistics.median(dynamics_values) if dynamics_values else None
        per_item.append({
            **stage_row,
            "content_donor_fraction_median": content_median,
            "content_donor_fraction_min": min(content_values) if content_values else None,
            "content_donor_fraction_max": max(content_values) if content_values else None,
            "dynamics_donor_fraction_median": dynamics_median,
            "dynamics_donor_fraction_min": min(dynamics_values) if dynamics_values else None,
            "dynamics_donor_fraction_max": max(dynamics_values) if dynamics_values else None,
            "content_dominant_all_patch_directions": all(row["content_dominant"] is True for row in rows),
        })

    return {
        "schema_version": "1.0",
        "source": source,
        "directions": sorted(content_scans),
        "item_ids": sorted(expected_items or ()),
        "content_dynamics": content_rows,
        "stage_projections": stage_rows,
        "per_item": per_item,
        "coverage": _coverage(stage_rows),
        "aggregate": {
            "direction_item_count": len(stage_rows),
            "content_direction_item_count": len(content_support_items),
            "content_dominant_direction_item_count": content_item_support,
            "stage1_dominant_direction_item_count": stage_item_support,
            "content_donor_fraction": _distribution([row["content_donor_fraction"] for row in content_rows]),
            "dynamics_donor_fraction": _distribution([row["dynamics_donor_fraction"] for row in content_rows]),
            "stage1_projection_fraction": _distribution([row["stage1_projection_fraction"] for row in stage_rows]),
            "stage2_projection_fraction": _distribution([row["stage2_projection_fraction"] for row in stage_rows]),
        },
    }


def _format(value: Any) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def render_markdown(analysis: Mapping[str, Any]) -> str:
    aggregate = analysis["aggregate"]
    lines = [
        "# Phase-three generalization analysis",
        "",
        f"Directions: **{len(analysis['directions'])}**. Items per direction: **{len(analysis['item_ids'])}**.",
        f"Content dominance: **{aggregate['content_dominant_direction_item_count']} / {aggregate['content_direction_item_count']}** direction-items.",
        f"Stage-1 dominance: **{aggregate['stage1_dominant_direction_item_count']} / {aggregate['direction_item_count']}** direction-items.",
        "",
        "## Aggregate ranges",
        "",
        "| Metric | Median | Range | Negative | Above 1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("Content donor fraction", "content_donor_fraction"),
        ("Dynamics donor fraction", "dynamics_donor_fraction"),
        ("Stage-1 projection", "stage1_projection_fraction"),
        ("Stage-2 projection", "stage2_projection_fraction"),
    ):
        row = aggregate[key]
        lines.append(
            f"| {label} | {_format(row['median'])} | {_format(row['min'])} to {_format(row['max'])} | "
            f"{row['negative_count']} | {row['outlier_above_one_count']} |"
        )
    lines.extend([
        "",
        "## Per-item projections",
        "",
        "| Direction | Category | Item | Content median | Dynamics median | Stage 1 | Stage 2 |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for row in analysis["per_item"]:
        lines.append(
            f"| {row['direction']} | {row['category']} | {row['item_id']} | "
            f"{_format(row['content_donor_fraction_median'])} | {_format(row['dynamics_donor_fraction_median'])} | "
            f"{_format(row['stage1_projection_fraction'])} | {_format(row['stage2_projection_fraction'])} |"
        )
    lines.extend(["", "## Direction and category coverage", "", "| Direction | Category | Items |", "|---|---|---:|"])
    for row in analysis["coverage"]:
        lines.append(f"| {row['direction']} | {row['category']} | {row['item_count']} |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})


def write_analysis(analysis: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "content_dynamics.csv", analysis["content_dynamics"])
    _write_csv(output_dir / "stage_projections.csv", analysis["stage_projections"])
    _write_csv(output_dir / "per_item.csv", analysis["per_item"])
    _write_csv(output_dir / "coverage.csv", analysis["coverage"])
    (output_dir / "findings.md").write_text(render_markdown(analysis), encoding="utf-8")


def _assignment(value: str) -> tuple[str, Path]:
    try:
        label, path = value.split("=", 1)
        if not label or not path:
            raise ValueError
        return label, Path(path)
    except ValueError:
        raise argparse.ArgumentTypeError("value must be LABEL=PATH") from None


def _stage_assignment(value: str) -> tuple[str, str, Path]:
    try:
        left, path = value.split("=", 1)
        direction, selection = left.rsplit(":", 1)
        if not direction or selection not in _STAGE_SELECTIONS or not path:
            raise ValueError
        return direction, selection, Path(path)
    except ValueError:
        raise argparse.ArgumentTypeError("value must be DIRECTION:SELECTION=PATH") from None


def _category_assignment(value: str) -> tuple[str, str]:
    try:
        item_id, category = value.split("=", 1)
        if not item_id or not category:
            raise ValueError
        return item_id, category
    except ValueError:
        raise argparse.ArgumentTypeError("category must be ITEM=CATEGORY") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", action="append", required=True, type=_assignment, metavar="DIRECTION=PATH")
    parser.add_argument("--stage", action="append", required=True, type=_stage_assignment, metavar="DIRECTION:SELECTION=PATH")
    parser.add_argument("--category", action="append", default=[], metavar="ITEM=CATEGORY")
    parser.add_argument("--agreement-atol", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        content_paths = dict(args.content)
        if len(content_paths) != len(args.content):
            raise ValueError("content direction labels must be unique")
        stage_paths: dict[str, dict[str, Path]] = {}
        for direction, selection, path in args.stage:
            if selection in stage_paths.setdefault(direction, {}):
                raise ValueError(f"duplicate stage scan for {direction}:{selection}")
            stage_paths[direction][selection] = path
        category_pairs = [_category_assignment(value) for value in args.category]
        category_map = dict(category_pairs)
        if len(category_map) != len(category_pairs):
            raise ValueError("category item IDs must be unique")
        content_scans = {label: json.loads(path.read_text(encoding="utf-8")) for label, path in content_paths.items()}
        stage_scans = {
            direction: {selection: json.loads(path.read_text(encoding="utf-8")) for selection, path in paths.items()}
            for direction, paths in stage_paths.items()
        }
        write_analysis(
            analyze_phase3_generalization(
                content_scans, stage_scans, categories=category_map, agreement_atol=args.agreement_atol
            ),
            args.output_dir,
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
