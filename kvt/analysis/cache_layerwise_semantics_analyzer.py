"""Analyze ``cache_layerwise_semantics_probe`` JSON without loading models.

The analyzer treats the probe's logit-lens values as approximate readouts.  It
summarizes target-margin emergence, mapped-minus-native trajectories, and how
closely each promoted patch recapitulates the native-to-mapped logit change.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_EPS = 1e-12


def _finite(value: float | np.floating[Any]) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _auc(layers: Sequence[int], values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.trapezoid(np.asarray(values, dtype=np.float64), np.asarray(layers, dtype=np.float64)))


def _late_share(values: Sequence[float], late_fraction: float) -> float | None:
    magnitudes = np.abs(np.asarray(values, dtype=np.float64))
    total = float(magnitudes.sum())
    if total <= _EPS:
        return None
    start = int(math.floor(len(values) * (1.0 - late_fraction)))
    return float(magnitudes[start:].sum() / total)


def _peak(values: Sequence[float], layers: Sequence[int]) -> tuple[int, float]:
    index = max(range(len(values)), key=lambda i: (abs(values[i]), -i))
    return int(layers[index]), float(values[index])


def _change_point(values: Sequence[float], layers: Sequence[int]) -> tuple[int | None, float]:
    if len(values) < 2:
        return None, 0.0
    steps = [float(values[i] - values[i - 1]) for i in range(1, len(values))]
    index = max(range(len(steps)), key=lambda i: (abs(steps[i]), -i))
    return int(layers[index + 1]), steps[index]


def _first_positive(values: Sequence[float], layers: Sequence[int]) -> int | None:
    return next((int(layer) for layer, value in zip(layers, values, strict=True) if value > 0.0), None)


def _vectors(condition: Mapping[str, Any]) -> tuple[list[int], list[int], list[str], np.ndarray, np.ndarray]:
    rows = condition["layers"]
    if not rows:
        raise ValueError(f"condition {condition.get('name')!r} has no layers")
    layers = [int(row["layer"]) for row in rows]
    if len(set(layers)) != len(layers) or layers != sorted(layers):
        raise ValueError(f"condition {condition.get('name')!r} layers must be unique and sorted")
    target_ids = [int(value) for value in rows[0]["target_token_ids"]]
    target_texts = [str(value) for value in rows[0].get("target_token_texts", [])]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError(f"condition {condition.get('name')!r} has duplicate target token IDs")
    logits, margins = [], []
    for row in rows:
        if [int(value) for value in row["target_token_ids"]] != target_ids:
            raise ValueError(f"condition {condition.get('name')!r} changes target token IDs across layers")
        row_logits = [float(value) for value in row["target_logits"]]
        row_margins = [float(value) for value in row["semantic_margins"]]
        if len(row_logits) != len(target_ids) or len(row_margins) != len(target_ids):
            raise ValueError(f"condition {condition.get('name')!r} has malformed target readouts")
        logits.append(row_logits)
        margins.append(row_margins)
    logit_array = np.asarray(logits, dtype=np.float64)
    margin_array = np.asarray(margins, dtype=np.float64)
    if not np.isfinite(logit_array).all() or not np.isfinite(margin_array).all():
        raise ValueError(f"condition {condition.get('name')!r} has non-finite target readouts")
    return layers, target_ids, target_texts, logit_array, margin_array


def analyze_scan(scan: Mapping[str, Any], *, late_fraction: float = 0.25) -> dict[str, Any]:
    """Return deterministic analysis tables for one layerwise probe document."""
    if not math.isfinite(late_fraction) or not 0.0 < late_fraction <= 1.0:
        raise ValueError("late_fraction must be finite and in (0, 1]")
    missing = [key for key in ("pair", "map_name", "eval_id", "items") if key not in scan]
    if missing:
        raise ValueError(f"scan is missing required keys: {missing}")

    margin_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    recapitulation_rows: list[dict[str, Any]] = []
    condition_summaries: list[dict[str, Any]] = []
    item_summaries: list[dict[str, Any]] = []
    seen_items: set[str] = set()

    for item in scan["items"]:
        item_id = str(item["item_id"])
        if item_id in seen_items:
            raise ValueError(f"duplicate item_id {item_id!r}")
        seen_items.add(item_id)
        conditions = {str(row["name"]): row for row in item["conditions"]}
        if len(conditions) != len(item["conditions"]):
            raise ValueError(f"item {item_id!r} has duplicate condition names")
        if "native" not in conditions or "mapped" not in conditions:
            raise ValueError(f"item {item_id!r} lacks native or mapped condition")

        parsed = {name: _vectors(condition) for name, condition in conditions.items()}
        native_layers, target_ids, target_texts, native_logits, _ = parsed["native"]
        mapped_layers, mapped_ids, _, mapped_logits, _ = parsed["mapped"]
        if mapped_layers != native_layers or mapped_ids != target_ids:
            raise ValueError(f"item {item_id!r} native and mapped trajectories are not aligned")
        layers = native_layers
        endpoint = mapped_logits - native_logits
        token_text = {
            token_id: target_texts[index] if index < len(target_texts) else ""
            for index, token_id in enumerate(target_ids)
        }

        for name, (condition_layers, condition_ids, _, logits, margins) in parsed.items():
            if condition_layers != layers or condition_ids != target_ids:
                raise ValueError(f"item {item_id!r} condition {name!r} is not aligned with native")
            for target_index, target_id in enumerate(target_ids):
                values = margins[:, target_index].tolist()
                peak_layer, peak_value = _peak(values, layers)
                change_layer, largest_step = _change_point(values, layers)
                first_positive = _first_positive(values, layers)
                for index, layer in enumerate(layers):
                    margin_rows.append({
                        "item_id": item_id,
                        "condition": name,
                        "target_token_id": target_id,
                        "target_token_text": token_text[target_id],
                        "layer": layer,
                        "margin": values[index],
                        "margin_step": 0.0 if index == 0 else values[index] - values[index - 1],
                        "first_positive_layer": first_positive,
                        "peak_margin_layer": peak_layer,
                        "peak_margin": peak_value,
                        "change_point_layer": change_layer,
                        "largest_margin_step": largest_step,
                        "margin_auc": _auc(layers, values),
                        "late_layer_absolute_share": _late_share(values, late_fraction),
                    })

            if name in {"native", "mapped"}:
                continue
            effect = logits - native_logits
            projections: list[float | None] = []
            alignments: list[float | None] = []
            residuals: list[float] = []
            for index, layer in enumerate(layers):
                direction = endpoint[index]
                direction_sq = float(np.dot(direction, direction))
                effect_vector = effect[index]
                effect_norm = float(np.linalg.norm(effect_vector))
                if direction_sq > _EPS:
                    projection = float(np.dot(effect_vector, direction) / direction_sq)
                    direction_norm = math.sqrt(direction_sq)
                    alignment = float(np.dot(effect_vector, direction) / (effect_norm * direction_norm)) \
                        if effect_norm > _EPS else None
                    residual = float(np.linalg.norm(effect_vector - projection * direction))
                else:
                    projection, alignment, residual = None, None, effect_norm
                projections.append(projection)
                alignments.append(alignment)
                residuals.append(residual)
                recapitulation_rows.append({
                    "item_id": item_id,
                    "condition": name,
                    "layer": layer,
                    "projection_fraction": projection,
                    "endpoint_alignment": alignment,
                    "orthogonal_residual": residual,
                    "effect_norm": effect_norm,
                    "endpoint_norm": math.sqrt(direction_sq),
                })
            finite = [(layers[i], value) for i, value in enumerate(projections) if value is not None]
            projection_layers = [layer for layer, _ in finite]
            projection_values = [float(value) for _, value in finite]
            peak_layer, peak_value = _peak(projection_values, projection_layers) if finite else (None, None)
            change_layer, largest_step = _change_point(projection_values, projection_layers) if finite else (None, None)
            condition_summaries.append({
                "item_id": item_id,
                "condition": name,
                "final_projection_fraction": projections[-1],
                "peak_projection_layer": peak_layer,
                "peak_projection_fraction": peak_value,
                "change_point_layer": change_layer,
                "largest_projection_step": largest_step,
                "projection_auc": _auc(projection_layers, projection_values) if finite else None,
                "mean_projection_fraction": float(np.mean(projection_values)) if finite else None,
                "late_layer_absolute_share": _late_share(projection_values, late_fraction) if finite else None,
                "final_endpoint_alignment": alignments[-1],
                "final_orthogonal_residual": residuals[-1],
            })

        for target_index, target_id in enumerate(target_ids):
            for metric, values in (
                ("logit", endpoint[:, target_index].tolist()),
                ("semantic_margin", (parsed["mapped"][4] - parsed["native"][4])[:, target_index].tolist()),
            ):
                peak_layer, peak_value = _peak(values, layers)
                change_layer, largest_step = _change_point(values, layers)
                for index, layer in enumerate(layers):
                    delta_rows.append({
                        "item_id": item_id,
                        "target_token_id": target_id,
                        "target_token_text": token_text[target_id],
                        "metric": metric,
                        "layer": layer,
                        "mapped_minus_native": values[index],
                        "step": 0.0 if index == 0 else values[index] - values[index - 1],
                        "peak_layer": peak_layer,
                        "peak_value": peak_value,
                        "change_point_layer": change_layer,
                        "largest_step": largest_step,
                        "auc": _auc(layers, values),
                        "absolute_auc": _auc(layers, [abs(value) for value in values]),
                        "late_layer_absolute_share": _late_share(values, late_fraction),
                    })

        item_summaries.append({
            "item_id": item_id,
            "layer_count": len(layers),
            "first_layer": layers[0],
            "last_layer": layers[-1],
            "target_count": len(target_ids),
            "patch_condition_count": len(conditions) - 2,
        })

    rankings = []
    ordered = sorted(
        condition_summaries,
        key=lambda row: (
            -(row["mean_projection_fraction"] if row["mean_projection_fraction"] is not None else -math.inf),
            row["item_id"], row["condition"],
        ),
    )
    for rank, row in enumerate(ordered, 1):
        rankings.append({"rank": rank, **row})

    return {
        "metadata": {
            "pair": str(scan["pair"]),
            "map_name": str(scan["map_name"]),
            "map_run_key": scan.get("map_run_key"),
            "eval_id": str(scan["eval_id"]),
            "approximation_notice": scan.get("approximation_notice"),
            "late_fraction": late_fraction,
        },
        "item_summaries": item_summaries,
        "target_margin_trajectories": margin_rows,
        "mapped_minus_native_trajectories": delta_rows,
        "patch_recapitulation": recapitulation_rows,
        "condition_summaries": condition_summaries,
        "condition_rankings": rankings,
    }


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def render_markdown(analysis: Mapping[str, Any], *, top_n: int = 5) -> str:
    metadata = analysis["metadata"]
    lines = [
        "# Layerwise cache semantics analysis",
        "",
        f"- Pair: `{metadata['pair']}`",
        f"- Map: `{metadata['map_name']}`",
        f"- Evaluation: `{metadata['eval_id']}`",
        f"- Items: {len(analysis['item_summaries'])}",
        f"- Late-layer window: final {metadata['late_fraction']:.0%} of sampled layers",
        "",
        "> Intermediate values are approximate logit-lens readouts, not decoder logits.",
        "",
        "## Target margin emergence",
        "",
    ]
    summaries: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for row in analysis["target_margin_trajectories"]:
        summaries.setdefault((row["item_id"], row["condition"], row["target_token_id"]), row)
    for row in list(summaries.values())[:top_n]:
        lines.append(
            f"- `{row['item_id']}` / `{row['condition']}` / token {row['target_token_id']}: "
            f"first positive layer {row['first_positive_layer'] if row['first_positive_layer'] is not None else 'never'}, "
            f"peak {_format(row['peak_margin'])} at layer {row['peak_margin_layer']}, "
            f"change point {row['change_point_layer'] if row['change_point_layer'] is not None else 'n/a'}."
        )
    lines.extend(["", "## Mapped-minus-native trajectories", ""])
    delta_summaries: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for row in analysis["mapped_minus_native_trajectories"]:
        delta_summaries.setdefault((row["item_id"], row["target_token_id"], row["metric"]), row)
    for row in list(delta_summaries.values())[:top_n]:
        lines.append(
            f"- `{row['item_id']}` / token {row['target_token_id']} / {row['metric']}: "
            f"peak {_format(row['peak_value'])} at layer {row['peak_layer']}, AUC {_format(row['auc'])}, "
            f"late share {_format(row['late_layer_absolute_share'])}."
        )
    lines.extend(["", "## Patch recapitulation ranking", ""])
    if not analysis["condition_rankings"]:
        lines.append("No patch conditions were present.")
    for row in analysis["condition_rankings"][:top_n]:
        lines.append(
            f"{row['rank']}. `{row['item_id']}` / `{row['condition']}`: mean projection "
            f"{_format(row['mean_projection_fraction'])}, final {_format(row['final_projection_fraction'])}, "
            f"peak {_format(row['peak_projection_fraction'])} at layer {row['peak_projection_layer']}, "
            f"AUC {_format(row['projection_auc'])}."
        )
    return "\n".join(lines).rstrip() + "\n"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_analysis(analysis: Mapping[str, Any], output_dir: Path, *, top_n: int = 5) -> None:
    """Write JSON, flat CSV tables, and concise Markdown findings."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    for key in (
        "item_summaries", "target_margin_trajectories", "mapped_minus_native_trajectories",
        "patch_recapitulation", "condition_summaries", "condition_rankings",
    ):
        _write_csv(output_dir / f"{key}.csv", analysis[key])
    (output_dir / "findings.md").write_text(render_markdown(analysis, top_n=top_n), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="cache_layerwise_semantics_probe.py JSON output")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--late-fraction", type=float, default=0.25)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args(argv)
    if args.top_n < 1:
        parser.error("--top-n must be positive")
    try:
        scan = json.loads(args.input.read_text(encoding="utf-8"))
        write_analysis(analyze_scan(scan, late_fraction=args.late_fraction), args.output_dir, top_n=args.top_n)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
