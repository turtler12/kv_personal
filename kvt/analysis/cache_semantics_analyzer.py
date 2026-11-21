"""Analyze :mod:`kvt.analysis.cache_semantics_probe` JSON outputs.

The analyzer works in the shared target-logit space emitted by the probe.  It
projects every condition onto the native-to-mapped endpoint direction, reports
base-relative donor fractions, ranks causal patches, relates cache geometry to
causal effects, and summarizes dose-response scans.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_EPS = 1e-12
_SCALE_RE = re.compile(r"^direction:scale=([-+0-9.eE]+)$")
_DYNAMICS_METRICS = ("beta", "retention", "half_life_tokens")


def _finite(value: float | np.floating[Any]) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _vector(condition: Mapping[str, Any], target_ids: Sequence[int]) -> np.ndarray:
    ids = [int(value) for value in condition["target_token_ids"]]
    logits = [float(value) for value in condition["target_logits"]]
    if len(ids) != len(logits) or len(set(ids)) != len(ids):
        raise ValueError(f"condition {condition.get('name')!r} has malformed target logits")
    by_id = dict(zip(ids, logits, strict=True))
    missing = [token_id for token_id in target_ids if token_id not in by_id]
    if missing:
        raise ValueError(f"condition {condition.get('name')!r} is missing target token ids {missing}")
    vector = np.asarray([by_id[token_id] for token_id in target_ids], dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError(f"condition {condition.get('name')!r} has non-finite target logits")
    return vector


def _patch_kind(patch: Mapping[str, Any] | None, cache_len: int) -> str:
    if patch is None:
        return "endpoint_or_dose"
    if patch.get("kind") is not None:
        return str(patch["kind"])
    layers = int(patch["layer_stop"]) - int(patch["layer_start"])
    positions = int(patch["position_stop"]) - int(patch["position_start"])
    slots = len(patch["slots"])
    if layers == 1 and positions == cache_len:
        return "single_layer"
    if positions < cache_len:
        return "position"
    if slots == 1:
        return "slot"
    return "block"


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2:
        return None
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    xa, ya = xa - xa.mean(), ya - ya.mean()
    denom = float(np.linalg.norm(xa) * np.linalg.norm(ya))
    return _finite(float(np.dot(xa, ya)) / denom) if denom > _EPS else None


def _ranks(values: Sequence[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=np.float64)
    order = np.argsort(values_array, kind="stable")
    ranks = np.empty(len(values_array), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values_array[order[stop]] == values_array[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0 + 1.0
        start = stop
    return ranks


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    return _pearson(_ranks(x), _ranks(y))


def _geometry_for_patch(item: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, float] | None:
    slots = set(patch["slots"])
    start, stop = int(patch["layer_start"]), int(patch["layer_stop"])
    rows = [row for row in item["geometry"] if row["slot"] in slots and start <= int(row["layer"]) < stop]
    if not rows:
        return None
    weights = np.asarray([max(1, int(row["tokens"]) * int(row["width"])) for row in rows], dtype=np.float64)
    weights /= weights.sum()
    return {
        "geometry_delta_rms": float(np.sqrt(np.dot(weights, np.square([row["delta_rms"] for row in rows])))),
        "geometry_relative_delta": float(np.dot(weights, [row["relative_delta"] for row in rows])),
        "geometry_cosine": float(np.dot(weights, [row["cosine"] for row in rows])),
    }


def analyze_scan(scan: Mapping[str, Any]) -> dict[str, Any]:
    """Return deterministic tables and summaries for one semantic scan document."""
    required = ("pair", "map_name", "eval_id", "items")
    missing = [key for key in required if key not in scan]
    if missing:
        raise ValueError(f"scan is missing required keys: {missing}")

    conditions: list[dict[str, Any]] = []
    dose_rows: list[dict[str, Any]] = []
    geometry_effect_rows: list[dict[str, Any]] = []
    item_summaries: list[dict[str, Any]] = []
    dynamics_rows: list[dict[str, Any]] = []
    seen_items: set[str] = set()

    for item in scan["items"]:
        item_id = str(item["item_id"])
        if item_id in seen_items:
            raise ValueError(f"duplicate item_id {item_id!r}")
        seen_items.add(item_id)
        for dynamics in item.get("deltanet_dynamics", []):
            for metric_name in _DYNAMICS_METRICS:
                metric = dynamics[metric_name]
                native = metric["native"]
                mapped = metric["mapped"]
                delta = metric["mapped_minus_native"]
                dynamics_rows.append({
                    "item_id": item_id,
                    "layer": int(dynamics["layer"]),
                    "tokens": int(dynamics["tokens"]),
                    "heads": int(dynamics["heads"]),
                    "metric": metric_name,
                    "native_mean": native.get("mean"),
                    "native_median": native.get("q50"),
                    "mapped_mean": mapped.get("mean"),
                    "mapped_median": mapped.get("q50"),
                    "mapped_minus_native_mean": delta.get("mean"),
                    "mapped_minus_native_median": delta.get("q50"),
                    "finite_fraction": delta.get("finite_fraction"),
                })
        by_name = {str(row["name"]): row for row in item["conditions"]}
        if len(by_name) != len(item["conditions"]):
            raise ValueError(f"item {item_id!r} has duplicate condition names")
        if "native" not in by_name or "mapped" not in by_name:
            raise ValueError(f"item {item_id!r} lacks native or mapped endpoint")
        target_ids = sorted(int(value) for value in by_name["native"]["target_token_ids"])
        native, mapped = _vector(by_name["native"], target_ids), _vector(by_name["mapped"], target_ids)
        direction = mapped - native
        direction_norm = float(np.linalg.norm(direction))
        direction_sq = direction_norm**2

        item_condition_rows: list[dict[str, Any]] = []
        for condition in item["conditions"]:
            vector = _vector(condition, target_ids)
            effect = vector - native
            effect_norm = float(np.linalg.norm(effect))
            if direction_sq > _EPS:
                projection = float(np.dot(effect, direction) / direction_sq)
                parallel = projection * direction
                alignment = float(np.dot(effect, direction) / (effect_norm * direction_norm)) if effect_norm > _EPS else None
                residual = float(np.linalg.norm(effect - parallel))
            else:
                projection, alignment, residual = None, None, effect_norm
            base = str(condition["base"])
            donor_fraction = projection if base == "native" else (None if projection is None else 1.0 - projection)
            patch = condition.get("patch")
            row = {
                "item_id": item_id,
                "condition": str(condition["name"]),
                "base": base,
                "kind": _patch_kind(patch, int(item["cache_len"])),
                "endpoint_direction_norm": direction_norm,
                "native_to_mapped_projection": projection,
                "endpoint_alignment": alignment,
                "donor_fraction": donor_fraction,
                "effect_magnitude": effect_norm,
                "residual_orthogonal_magnitude": residual,
                "residual_fraction": None if effect_norm <= _EPS else residual / effect_norm,
                "slots": None,
                "layer_start": None,
                "layer_stop": None,
                "position_start": None,
                "position_stop": None,
            }
            if patch is not None:
                row.update({
                    "slots": ",".join(str(value) for value in patch["slots"]),
                    "layer_start": int(patch["layer_start"]),
                    "layer_stop": int(patch["layer_stop"]),
                    "position_start": int(patch["position_start"]),
                    "position_stop": int(patch["position_stop"]),
                })
                if int(patch["position_start"]) == 0 and int(patch["position_stop"]) == int(item["cache_len"]):
                    geometry = _geometry_for_patch(item, patch)
                    if geometry is not None:
                        geometry_effect_rows.append({**row, **geometry})
            match = _SCALE_RE.match(str(condition["name"]))
            if match:
                dose_rows.append({**row, "requested_scale": float(match.group(1)), "projection_error": (
                    None if projection is None else projection - float(match.group(1))
                )})
            conditions.append(row)
            item_condition_rows.append(row)

        ranked = [row for row in item_condition_rows if row["kind"] != "endpoint_or_dose" and row["donor_fraction"] is not None]
        best = max(ranked, key=lambda row: (abs(row["donor_fraction"]), row["condition"]), default=None)
        item_summaries.append({
            "item_id": item_id,
            "target_dimension": len(target_ids),
            "endpoint_direction_norm": direction_norm,
            "degenerate_endpoint_direction": direction_sq <= _EPS,
            "strongest_patch": None if best is None else best["condition"],
            "strongest_patch_abs_donor_fraction": None if best is None else abs(best["donor_fraction"]),
        })

    rankings: list[dict[str, Any]] = []
    for kind in ("single_layer", "block", "slot", "position"):
        selected = [row for row in conditions if row["kind"] == kind and row["donor_fraction"] is not None]
        selected.sort(key=lambda row: (-abs(row["donor_fraction"]), row["item_id"], row["condition"]))
        for rank, row in enumerate(selected, 1):
            rankings.append({"ranking": kind, "rank": rank, **row})

    correlations: list[dict[str, Any]] = []
    for geometry_metric in ("geometry_delta_rms", "geometry_relative_delta", "geometry_cosine"):
        for effect_metric in ("effect_magnitude", "donor_fraction"):
            usable = [row for row in geometry_effect_rows if row[effect_metric] is not None]
            x = [float(row[geometry_metric]) for row in usable]
            y = [abs(float(row[effect_metric])) for row in usable]
            correlations.append({
                "geometry_metric": geometry_metric,
                "causal_metric": f"abs_{effect_metric}",
                "n": len(usable),
                "pearson": _pearson(x, y),
                "spearman": _spearman(x, y),
            })

    dose_summary: list[dict[str, Any]] = []
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in dose_rows:
        by_item[row["item_id"]].append(row)
    for item_id, rows in sorted(by_item.items()):
        rows.sort(key=lambda row: row["requested_scale"])
        valid = [row for row in rows if row["native_to_mapped_projection"] is not None]
        scales = [row["requested_scale"] for row in valid]
        projections = [row["native_to_mapped_projection"] for row in valid]
        errors = [row["projection_error"] for row in valid]
        monotonic_pairs = [b >= a for a, b in zip(projections, projections[1:], strict=False)]
        dose_summary.append({
            "item_id": item_id,
            "n": len(rows),
            "projection_slope": None if len(valid) < 2 else float(np.polyfit(scales, projections, 1)[0]),
            "projection_intercept": None if len(valid) < 2 else float(np.polyfit(scales, projections, 1)[1]),
            "projection_scale_pearson": _pearson(scales, projections),
            "mean_absolute_projection_error": None if not errors else float(np.mean(np.abs(errors))),
            "max_absolute_projection_error": None if not errors else float(np.max(np.abs(errors))),
            "monotonic_non_decreasing": None if not monotonic_pairs else all(monotonic_pairs),
            "mean_residual_orthogonal_magnitude": None if not valid else float(np.mean([
                row["residual_orthogonal_magnitude"] for row in valid
            ])),
        })

    dynamics_rankings: list[dict[str, Any]] = []
    for metric_name in _DYNAMICS_METRICS:
        selected: list[dict[str, Any]] = []
        for row in dynamics_rows:
            if row["metric"] != metric_name:
                continue
            statistic = "median" if row["mapped_minus_native_median"] is not None else "mean"
            shift = row[f"mapped_minus_native_{statistic}"]
            if shift is None or _finite(shift) is None:
                continue
            selected.append({
                **row,
                "ranking_statistic": statistic,
                "native_value": row[f"native_{statistic}"],
                "mapped_value": row[f"mapped_{statistic}"],
                "mapped_minus_native_value": float(shift),
                "absolute_mapped_minus_native_value": abs(float(shift)),
            })
        selected.sort(key=lambda row: (
            -row["absolute_mapped_minus_native_value"], row["item_id"], row["layer"]
        ))
        for rank, row in enumerate(selected, 1):
            dynamics_rankings.append({"ranking": metric_name, "rank": rank, **row})

    metadata = {key: scan.get(key) for key in ("pair", "map_name", "map_run_key", "eval_id")}
    return {
        "schema_version": 1,
        "metadata": metadata,
        "item_summaries": item_summaries,
        "conditions": conditions,
        "rankings": rankings,
        "geometry_effect_correlations": correlations,
        "dose_response": dose_rows,
        "dose_response_summaries": dose_summary,
        "deltanet_dynamics": dynamics_rows,
        "deltanet_dynamics_rankings": dynamics_rankings,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(analysis: Mapping[str, Any], top_n: int = 5) -> str:
    metadata = analysis["metadata"]
    lines = [
        "# Cache semantics scan analysis",
        "",
        f"- Pair: `{metadata['pair']}`",
        f"- Map: `{metadata['map_name']}`",
        f"- Evaluation: `{metadata['eval_id']}`",
        f"- Items: {len(analysis['item_summaries'])}",
        "",
        "## Endpoint geometry",
        "",
    ]
    for item in analysis["item_summaries"]:
        status = "degenerate" if item["degenerate_endpoint_direction"] else f"norm {item['endpoint_direction_norm']:.4g}"
        lines.append(f"- `{item['item_id']}`: {status}; strongest patch: `{item['strongest_patch'] or 'none'}`.")
    lines.extend(["", "## Top causal patches", ""])
    for kind in ("single_layer", "block", "slot", "position"):
        rows = [row for row in analysis["rankings"] if row["ranking"] == kind][:top_n]
        lines.append(f"### {kind.replace('_', ' ').title()}")
        if not rows:
            lines.append("No matching conditions.")
        else:
            lines.extend(
                f"- `{row['item_id']}` / `{row['condition']}`: donor fraction {row['donor_fraction']:.4g}, "
                f"alignment {_format(row['endpoint_alignment'])}, residual {_format(row['residual_orthogonal_magnitude'])}."
                for row in rows
            )
        lines.append("")
    lines.extend(["## Geometry versus causal effect", ""])
    for row in analysis["geometry_effect_correlations"]:
        lines.append(
            f"- {row['geometry_metric']} vs {row['causal_metric']} (n={row['n']}): "
            f"Pearson {_format(row['pearson'])}, Spearman {_format(row['spearman'])}."
        )
    lines.extend(["", "## Dose response", ""])
    if not analysis["dose_response_summaries"]:
        lines.append("No dose-response conditions were present.")
    for row in analysis["dose_response_summaries"]:
        lines.append(
            f"- `{row['item_id']}`: slope {_format(row['projection_slope'])}, "
            f"scale correlation {_format(row['projection_scale_pearson'])}, "
            f"mean absolute projection error {_format(row['mean_absolute_projection_error'])}, "
            f"monotonic `{row['monotonic_non_decreasing']}`."
        )
    lines.extend(["", "## DeltaNet dynamics", ""])
    if not analysis.get("deltanet_dynamics_rankings"):
        lines.append("No DeltaNet dynamics were present in this scan.")
    descriptions = {
        "beta": "Beta is the write/update strength applied to the recurrent state.",
        "retention": "Retention is the fraction of state preserved across one token.",
        "half_life_tokens": "Half-life is the implied persistence timescale in tokens.",
    }
    labels = {"beta": "Beta / write strength", "retention": "Retention", "half_life_tokens": "Half-life"}
    for metric_name in _DYNAMICS_METRICS:
        rows = [
            row for row in analysis.get("deltanet_dynamics_rankings", [])
            if row["ranking"] == metric_name
        ][:top_n]
        if not rows:
            continue
        lines.extend(["", f"### {labels[metric_name]}", "", descriptions[metric_name]])
        lines.extend(
            f"- `{row['item_id']}` layer {row['layer']}: {row['ranking_statistic']} "
            f"{_format(row['native_value'])} native, {_format(row['mapped_value'])} mapped, "
            f"shift {_format(row['mapped_minus_native_value'])}."
            for row in rows
        )
    return "\n".join(lines).rstrip() + "\n"


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def write_analysis(analysis: Mapping[str, Any], output_dir: Path, top_n: int = 5) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "conditions.csv", analysis["conditions"])
    _write_csv(output_dir / "rankings.csv", analysis["rankings"])
    _write_csv(output_dir / "geometry_effect_correlations.csv", analysis["geometry_effect_correlations"])
    _write_csv(output_dir / "dose_response.csv", analysis["dose_response"])
    _write_csv(output_dir / "dose_response_summaries.csv", analysis["dose_response_summaries"])
    _write_csv(output_dir / "deltanet_dynamics.csv", analysis.get("deltanet_dynamics", []))
    _write_csv(
        output_dir / "deltanet_dynamics_rankings.csv", analysis.get("deltanet_dynamics_rankings", [])
    )
    (output_dir / "findings.md").write_text(render_markdown(analysis, top_n=top_n), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="cache_semantics_probe.py JSON output")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=5, help="ranked entries per section in findings.md")
    args = parser.parse_args(argv)
    if args.top_n < 1:
        parser.error("--top-n must be positive")
    try:
        scan = json.loads(args.input.read_text(encoding="utf-8"))
        analysis = analyze_scan(scan)
        write_analysis(analysis, args.output_dir, top_n=args.top_n)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
