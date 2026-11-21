"""Analyze content and dynamics interventions from cache-semantics probe JSON.

This standalone, CPU-only analyzer focuses on the DeltaNet causal groups emitted by
:mod:`kvt.analysis.cache_semantics_probe`. It reports donor-oriented effects for
whole-cache, layer-block, and single-layer interventions, plus matched
content-by-dynamics non-additivity in the probe's shared target-logit space.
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
_GROUP_SLOTS = {
    "content": frozenset(("q_pre", "k_pre", "v_pre")),
    "dynamics": frozenset(("a", "b")),
    "core_content": frozenset(("v_pre",)),
    "core_content_plus_dynamics": frozenset(("v_pre", "a", "b")),
    "delta": frozenset(("q_pre", "k_pre", "v_pre", "a", "b")),
}
_INTERACTIONS = (
    ("content_plus_dynamics", "content", "dynamics", "delta"),
    ("core_content_plus_dynamics", "core_content", "dynamics", "core_content_plus_dynamics"),
)


def _vector(condition: Mapping[str, Any], target_ids: Sequence[int]) -> np.ndarray:
    ids = [int(value) for value in condition["target_token_ids"]]
    logits = [float(value) for value in condition["target_logits"]]
    if len(ids) != len(logits) or len(ids) != len(set(ids)):
        raise ValueError(f"condition {condition.get('name')!r} has malformed target logits")
    values = dict(zip(ids, logits, strict=True))
    missing = [token_id for token_id in target_ids if token_id not in values]
    if missing:
        raise ValueError(f"condition {condition.get('name')!r} is missing target token ids {missing}")
    out = np.asarray([values[token_id] for token_id in target_ids], dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"condition {condition.get('name')!r} has non-finite target logits")
    return out


def _group(patch: Mapping[str, Any]) -> str | None:
    # Probe-generated names preserve the requested alias. Prefer that label so
    # exact single-slot conditions such as ``slots=v_pre`` are not conflated
    # with the semantically promoted ``slots=core_content`` alias, even though
    # both patch the same underlying tensor set.
    name = str(patch.get("name", ""))
    marker = ":slots="
    if marker in name:
        label = name.split(marker, 1)[1].split(",", 1)[0]
        return label if label in _GROUP_SLOTS else None
    slots = frozenset(str(value) for value in patch.get("slots", ()))
    return next((name for name, expected in _GROUP_SLOTS.items() if slots == expected), None)


def _kind(patch: Mapping[str, Any], cache_len: int) -> str | None:
    start, stop = int(patch["position_start"]), int(patch["position_stop"])
    if (start, stop) != (0, cache_len):
        return None
    explicit = patch.get("kind")
    if explicit in {"block", "single_layer"}:
        return str(explicit)
    layers = int(patch["layer_stop"]) - int(patch["layer_start"])
    return "single_layer" if layers == 1 else "whole_cache"


def _location(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (row["item_id"], row["base"], row["kind"], row["layer_start"], row["layer_stop"])


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if abs(denominator) > _EPS else None


def analyze_dynamics_interactions(scan: Mapping[str, Any]) -> dict[str, Any]:
    """Return focused condition, interaction, donor-fraction, and ranking tables."""
    required = ("pair", "map_name", "eval_id", "items")
    missing = [key for key in required if key not in scan]
    if missing:
        raise ValueError(f"scan is missing required keys: {missing}")

    condition_rows: list[dict[str, Any]] = []
    vectors: dict[tuple[Any, ...], np.ndarray] = {}
    seen_items: set[str] = set()
    item_summaries: list[dict[str, Any]] = []

    for item in scan["items"]:
        item_id = str(item["item_id"])
        if item_id in seen_items:
            raise ValueError(f"duplicate item_id {item_id!r}")
        seen_items.add(item_id)
        by_name = {str(row["name"]): row for row in item["conditions"]}
        if len(by_name) != len(item["conditions"]):
            raise ValueError(f"item {item_id!r} has duplicate condition names")
        if not {"native", "mapped"} <= by_name.keys():
            raise ValueError(f"item {item_id!r} lacks native or mapped endpoint")
        target_ids = sorted(int(value) for value in by_name["native"]["target_token_ids"])
        native = _vector(by_name["native"], target_ids)
        mapped = _vector(by_name["mapped"], target_ids)
        endpoint = mapped - native
        endpoint_sq = float(np.dot(endpoint, endpoint))
        endpoint_norm = math.sqrt(endpoint_sq)
        retained = 0

        for condition in item["conditions"]:
            patch = condition.get("patch")
            if not isinstance(patch, Mapping):
                continue
            group = _group(patch)
            kind = _kind(patch, int(item["cache_len"]))
            if group is None or kind is None:
                continue
            base = str(condition["base"])
            if base not in {"native", "mapped"}:
                raise ValueError(f"condition {condition.get('name')!r} has unknown base {base!r}")
            value = _vector(condition, target_ids)
            base_vector, donor_vector = (native, mapped) if base == "native" else (mapped, native)
            donor_direction = donor_vector - base_vector
            effect = value - base_vector
            effect_norm = float(np.linalg.norm(effect))
            donor_fraction = None if endpoint_sq <= _EPS else float(np.dot(effect, donor_direction) / endpoint_sq)
            residual = effect if donor_fraction is None else effect - donor_fraction * donor_direction
            donor_alignment = (
                None
                if effect_norm <= _EPS or endpoint_norm <= _EPS
                else float(np.dot(effect, donor_direction) / (effect_norm * endpoint_norm))
            )
            row = {
                "item_id": item_id,
                "condition": str(condition["name"]),
                "base": base,
                "group": group,
                "kind": kind,
                "layer_start": int(patch["layer_start"]),
                "layer_stop": int(patch["layer_stop"]),
                "donor_fraction": donor_fraction,
                "effect_magnitude": effect_norm,
                "donor_alignment": donor_alignment,
                "orthogonal_residual_magnitude": float(np.linalg.norm(residual)),
                "endpoint_direction_norm": endpoint_norm,
            }
            key = (*_location(row), group)
            if key in vectors:
                raise ValueError(f"item {item_id!r} has duplicate {group} intervention at {key[1:-1]}")
            vectors[key] = effect
            condition_rows.append(row)
            retained += 1

        item_summaries.append({
            "item_id": item_id,
            "target_dimension": len(target_ids),
            "endpoint_direction_norm": endpoint_norm,
            "degenerate_endpoint_direction": endpoint_sq <= _EPS,
            "focused_condition_count": retained,
        })

    interaction_rows: list[dict[str, Any]] = []
    row_index = {(*_location(row), row["group"]): row for row in condition_rows}
    locations = sorted({_location(row) for row in condition_rows})
    for location in locations:
        for interaction, left_group, right_group, combined_group in _INTERACTIONS:
            keys = [(*location, group) for group in (left_group, right_group, combined_group)]
            present = [key in vectors for key in keys]
            if not any(present) or not all(present):
                continue
            left, right, combined = (vectors[key] for key in keys)
            residual = combined - left - right
            combined_row = row_index[keys[2]]
            denominator = float(combined_row["endpoint_direction_norm"]) ** 2
            base = str(combined_row["base"])
            donor_sign = 1.0 if base == "native" else -1.0
            endpoint_projection = None
            if denominator > _EPS:
                # Recover the common endpoint direction from donor-oriented fractions.
                left_fraction = float(row_index[keys[0]]["donor_fraction"])
                right_fraction = float(row_index[keys[1]]["donor_fraction"])
                combined_fraction = float(combined_row["donor_fraction"])
                endpoint_projection = combined_fraction - left_fraction - right_fraction
            residual_norm = float(np.linalg.norm(residual))
            additive_norm = float(np.linalg.norm(left + right))
            interaction_rows.append({
                "item_id": location[0],
                "base": base,
                "kind": location[2],
                "layer_start": location[3],
                "layer_stop": location[4],
                "interaction": interaction,
                "left_group": left_group,
                "right_group": right_group,
                "combined_group": combined_group,
                "left_donor_fraction": row_index[keys[0]]["donor_fraction"],
                "right_donor_fraction": row_index[keys[1]]["donor_fraction"],
                "combined_donor_fraction": combined_row["donor_fraction"],
                "interaction_donor_fraction": endpoint_projection,
                "interaction_magnitude": residual_norm,
                "additive_prediction_magnitude": additive_norm,
                "relative_non_additivity": _safe_ratio(residual_norm, additive_norm),
                "combined_effect_magnitude": float(np.linalg.norm(combined)),
                "donor_direction_sign": donor_sign,
            })

    rankings: list[dict[str, Any]] = []
    ranking_specs = (
        ("donor_fraction", condition_rows, "donor_fraction"),
        ("effect_magnitude", condition_rows, "effect_magnitude"),
        ("interaction_donor_fraction", interaction_rows, "interaction_donor_fraction"),
        ("interaction_magnitude", interaction_rows, "interaction_magnitude"),
    )
    for ranking, rows, metric in ranking_specs:
        usable = [row for row in rows if row[metric] is not None]
        usable.sort(key=lambda row: (-abs(float(row[metric])), str(row["item_id"]), str(row.get("condition", row.get("interaction")))))
        rankings.extend({"ranking": ranking, "rank": rank, **row} for rank, row in enumerate(usable, 1))

    return {
        "schema_version": 1,
        "metadata": {key: scan.get(key) for key in ("pair", "map_name", "map_run_key", "eval_id")},
        "group_slots": {name: sorted(slots) for name, slots in _GROUP_SLOTS.items()},
        "item_summaries": item_summaries,
        "conditions": condition_rows,
        "interactions": interaction_rows,
        "rankings": rankings,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def render_markdown(analysis: Mapping[str, Any], top_n: int = 5) -> str:
    metadata = analysis["metadata"]
    lines = [
        "# Cache content and dynamics analysis",
        "",
        f"- Pair: `{metadata['pair']}`",
        f"- Map: `{metadata['map_name']}`",
        f"- Evaluation: `{metadata['eval_id']}`",
        f"- Items: {len(analysis['item_summaries'])}",
        f"- Focused conditions: {len(analysis['conditions'])}",
        f"- Matched interactions: {len(analysis['interactions'])}",
        "",
        "## Strongest donor fractions",
        "",
    ]
    donor = [row for row in analysis["rankings"] if row["ranking"] == "donor_fraction"][:top_n]
    lines.extend(
        f"- `{row['item_id']}` / `{row['condition']}`: {_format(row['donor_fraction'])} donor fraction, "
        f"{_format(row['effect_magnitude'])} effect magnitude."
        for row in donor
    )
    if not donor:
        lines.append("No focused interventions were present.")
    lines.extend(["", "## Strongest non-additivity", ""])
    interactions = [row for row in analysis["rankings"] if row["ranking"] == "interaction_magnitude"][:top_n]
    lines.extend(
        f"- `{row['item_id']}` / `{row['interaction']}` / {row['kind']} layers "
        f"[{row['layer_start']},{row['layer_stop']}): interaction fraction "
        f"{_format(row['interaction_donor_fraction'])}, magnitude {_format(row['interaction_magnitude'])}, "
        f"relative non-additivity {_format(row['relative_non_additivity'])}."
        for row in interactions
    )
    if not interactions:
        lines.append("No complete content-dynamics interaction triples were present.")
    lines.extend(["", "## Coverage", ""])
    for item in analysis["item_summaries"]:
        lines.append(
            f"- `{item['item_id']}`: {item['focused_condition_count']} focused conditions; endpoint norm "
            f"{_format(item['endpoint_direction_norm'])}; degenerate `{item['degenerate_endpoint_direction']}`."
        )
    return "\n".join(lines).rstrip() + "\n"


def write_analysis(analysis: Mapping[str, Any], output_dir: Path, *, top_n: int = 5) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "conditions.csv", analysis["conditions"])
    _write_csv(output_dir / "interactions.csv", analysis["interactions"])
    _write_csv(output_dir / "rankings.csv", analysis["rankings"])
    _write_csv(output_dir / "item_summaries.csv", analysis["item_summaries"])
    (output_dir / "findings.md").write_text(render_markdown(analysis, top_n=top_n), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="cache_semantics_probe JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args(argv)
    if args.top_n < 1:
        parser.error("--top-n must be positive")
    scan = json.loads(args.input.read_text(encoding="utf-8"))
    write_analysis(analyze_dynamics_interactions(scan), args.output_dir, top_n=args.top_n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
