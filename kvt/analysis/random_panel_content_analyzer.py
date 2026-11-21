"""Analyze a two-direction random panel of content/dynamics causal scans.

This CPU-only analyzer reuses :func:`analyze_content_dynamics` and compares
whole-cache content and dynamics projections for every direction and item.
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
        "outlier_above_one_count": sum(value > 1 for value in kept),
    }


def _items(scan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    items = scan.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("every scan must contain a non-empty items list")
    rows: dict[str, Mapping[str, Any]] = {}
    for item in items:
        item_id = str(item.get("item_id", ""))
        if not item_id or item_id in rows:
            raise ValueError(f"scan has missing or duplicate item ID {item_id!r}")
        rows[item_id] = item
    return rows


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


def analyze_random_panel(
    scans: Mapping[str, Mapping[str, Any]], *, categories: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Compare whole-cache content and dynamics effects in exactly two scans."""
    if len(scans) != 2:
        raise ValueError("exactly two directions are required")
    overrides = dict(categories or {})
    expected_ids: set[str] | None = None
    measurements: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}

    for direction in sorted(scans):
        scan = scans[direction]
        items = _items(scan)
        item_ids = set(items)
        if expected_ids is None:
            expected_ids = item_ids
        elif item_ids != expected_ids:
            raise ValueError("both directions must cover identical item IDs")
        analysis = analyze_content_dynamics(scan)
        effects = [
            row for row in analysis["effects"]
            if row["family"] == "content_dynamics"
            and row["granularity"] == "whole_cache"
            and row["role"] in {"content", "dynamics"}
        ]
        indexed: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
        for row in effects:
            roles = indexed.setdefault((str(row["item_id"]), str(row["direction"])), {})
            role = str(row["role"])
            if role in roles:
                raise ValueError(f"item {row['item_id']!r} has duplicate whole-cache {role} effect")
            roles[role] = row
        for (item_id, patch_direction), roles in sorted(indexed.items()):
            if set(roles) != {"content", "dynamics"}:
                raise ValueError(f"item {item_id!r} {patch_direction} lacks a whole-cache content/dynamics pair")
            content = roles["content"]["projection_fraction_on_full"]
            dynamics = roles["dynamics"]["projection_fraction_on_full"]
            comparable = content is not None and dynamics is not None
            measurements.append({
                "direction": direction,
                "category": _category(items[item_id], overrides),
                "item_id": item_id,
                "patch_direction": patch_direction,
                "content_fraction": content,
                "dynamics_fraction": dynamics,
                "content_minus_dynamics": content - dynamics if comparable else None,
                "content_dominant": content > dynamics if comparable else None,
                "dynamics_negative": dynamics < 0 if dynamics is not None else None,
            })
        covered = {item_id for item_id, _ in indexed}
        if covered != item_ids:
            raise ValueError(f"direction {direction!r} lacks whole-cache effects for items {sorted(item_ids - covered)}")
        for item_id in sorted(item_ids):
            patch_directions = {patch_direction for indexed_item, patch_direction in indexed if indexed_item == item_id}
            if patch_directions != {"native_base", "mapped_base"}:
                raise ValueError(
                    f"direction {direction!r} item {item_id!r} must cover both whole-cache patch directions"
                )
        sources[direction] = {key: scan.get(key) for key in ("pair", "map_name", "map_run_key", "eval_id")}

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in measurements:
        grouped.setdefault((str(row["direction"]), str(row["item_id"])), []).append(row)
    per_item: list[dict[str, Any]] = []
    for (direction, item_id), rows in sorted(grouped.items()):
        content_values = _finite([row["content_fraction"] for row in rows])
        dynamics_values = _finite([row["dynamics_fraction"] for row in rows])
        available = [row["content_dominant"] for row in rows if row["content_dominant"] is not None]
        per_item.append({
            "direction": direction,
            "category": rows[0]["category"],
            "item_id": item_id,
            "patch_direction_count": len(rows),
            "comparable_patch_direction_count": len(available),
            "patch_directions": sorted(str(row["patch_direction"]) for row in rows),
            "content_fraction_median": statistics.median(content_values) if content_values else None,
            "content_fraction_min": min(content_values) if content_values else None,
            "content_fraction_max": max(content_values) if content_values else None,
            "dynamics_fraction_median": statistics.median(dynamics_values) if dynamics_values else None,
            "dynamics_fraction_min": min(dynamics_values) if dynamics_values else None,
            "dynamics_fraction_max": max(dynamics_values) if dynamics_values else None,
            "content_dominant_all_available_patch_directions": bool(available) and all(available),
            "negative_dynamics_count": sum(row["dynamics_negative"] is True for row in rows),
        })

    coverage = []
    by_coverage: dict[tuple[str, str], set[str]] = {}
    for row in per_item:
        by_coverage.setdefault((row["direction"], row["category"]), set()).add(row["item_id"])
    for (direction, category), ids in sorted(by_coverage.items()):
        coverage.append({"direction": direction, "category": category, "item_count": len(ids), "item_ids": sorted(ids)})
    categories_seen = sorted({row["category"] for row in per_item})
    item_ids = sorted(expected_ids or ())
    return {
        "schema_version": "1.0",
        "source": sources,
        "directions": sorted(scans),
        "item_ids": item_ids,
        "per_measurement": measurements,
        "per_item": per_item,
        "coverage": coverage,
        "aggregate": {
            "direction_item_count": len(per_item),
            "content_dominant_every_available_patch_direction_count": sum(
                row["content_dominant_all_available_patch_directions"] for row in per_item
            ),
            "content_fraction": _distribution([row["content_fraction"] for row in measurements]),
            "dynamics_fraction": _distribution([row["dynamics_fraction"] for row in measurements]),
            "negative_dynamics_count": sum(row["dynamics_negative"] is True for row in measurements),
            "item_count": len(item_ids),
            "category_count": len(categories_seen),
            "categories": categories_seen,
            "coverage_row_count": len(coverage),
        },
    }


def _format(value: Any) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def render_markdown(analysis: Mapping[str, Any]) -> str:
    aggregate = analysis["aggregate"]
    lines = [
        "# Random-panel content/dynamics analysis", "",
        f"Directions: **{len(analysis['directions'])}**. Shared items: **{aggregate['item_count']}**. Categories: **{aggregate['category_count']}**.",
        f"Content dominates dynamics in every available patch direction for **{aggregate['content_dominant_every_available_patch_direction_count']} / {aggregate['direction_item_count']}** direction-items.",
        f"Negative dynamics measurements: **{aggregate['negative_dynamics_count']}**.", "",
        "## Fraction distributions", "", "| Metric | Count | Median | Range | Negative | Above 1 |", "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Content", "content_fraction"), ("Dynamics", "dynamics_fraction")):
        row = aggregate[key]
        lines.append(f"| {label} | {row['count']} | {_format(row['median'])} | {_format(row['min'])} to {_format(row['max'])} | {row['negative_count']} | {row['outlier_above_one_count']} |")
    lines.extend(["", "## Per direction-item", "", "| Direction | Category | Item | Patch directions | Content median | Dynamics median | Content dominant in all |", "|---|---|---|---:|---:|---:|---|"])
    for row in analysis["per_item"]:
        lines.append(f"| {row['direction']} | {row['category']} | {row['item_id']} | {row['patch_direction_count']} | {_format(row['content_fraction_median'])} | {_format(row['dynamics_fraction_median'])} | {row['content_dominant_all_available_patch_directions']} |")
    lines.extend(["", "## Item/category coverage", "", "| Direction | Category | Items |", "|---|---|---:|"])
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
    (output_dir / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(output_dir / "per_measurement.csv", analysis["per_measurement"])
    _write_csv(output_dir / "per_item.csv", analysis["per_item"])
    _write_csv(output_dir / "coverage.csv", analysis["coverage"])
    (output_dir / "findings.md").write_text(render_markdown(analysis), encoding="utf-8")


def _scan_assignment(value: str) -> tuple[str, Path]:
    try:
        direction, path = value.split("=", 1)
        if not direction or not path:
            raise ValueError
        return direction, Path(path)
    except ValueError:
        raise argparse.ArgumentTypeError("scan must be DIRECTION=PATH") from None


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
    parser.add_argument("--scan", action="append", required=True, type=_scan_assignment, metavar="DIRECTION=PATH")
    parser.add_argument("--category", action="append", default=[], type=_category_assignment, metavar="ITEM=CATEGORY")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        scan_paths = dict(args.scan)
        if len(scan_paths) != len(args.scan):
            raise ValueError("scan direction labels must be unique")
        category_map = dict(args.category)
        if len(category_map) != len(args.category):
            raise ValueError("category item IDs must be unique")
        scans = {direction: json.loads(path.read_text(encoding="utf-8")) for direction, path in scan_paths.items()}
        write_analysis(analyze_random_panel(scans, categories=category_map), args.output_dir)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
