"""Analyze content/dynamics causal patches from ``cache_semantics_probe`` JSON.

The probe emits interventions in both causal directions.  This analyzer orients
both directions toward the native-to-mapped endpoint change, groups whole-cache,
layer-block, and single-layer interventions, and computes the factorial
content-by-dynamics interaction wherever the matching combined intervention is
present.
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
_FAMILIES = {
    "content_dynamics": {
        "content": frozenset(("q_pre", "k_pre", "v_pre")),
        "dynamics": frozenset(("a", "b")),
        "combined": frozenset(("q_pre", "k_pre", "v_pre", "a", "b")),
    },
    "core_content_dynamics": {
        "content": frozenset(("v_pre",)),
        "dynamics": frozenset(("a", "b")),
        "combined": frozenset(("v_pre", "a", "b")),
    },
}


def _condition(item: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    rows = [row for row in item.get("conditions", []) if row.get("name") == name]
    if len(rows) != 1:
        raise ValueError(f"item {item.get('item_id')!r} must have exactly one {name!r} condition")
    return rows[0]


def _logits(condition: Mapping[str, Any]) -> dict[int, float]:
    ids = [int(value) for value in condition.get("target_token_ids", [])]
    values = [float(value) for value in condition.get("target_logits", [])]
    if not ids or len(ids) != len(values) or len(ids) != len(set(ids)):
        raise ValueError(f"condition {condition.get('name')!r} has malformed target logits")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"condition {condition.get('name')!r} has non-finite target logits")
    return dict(zip(ids, values, strict=True))


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > _EPS else None


def _projection(vector: np.ndarray, full: np.ndarray) -> float | None:
    denominator = float(np.dot(full, full))
    return float(np.dot(vector, full) / denominator) if denominator > _EPS else None


def _region(condition: Mapping[str, Any], *, layer_count: int) -> tuple[str, int, int] | None:
    patch = condition.get("patch")
    if not isinstance(patch, Mapping):
        return None
    start, stop = int(patch["layer_start"]), int(patch["layer_stop"])
    if not 0 <= start < stop <= layer_count:
        raise ValueError(f"condition {condition.get('name')!r} has invalid layer range [{start}, {stop})")
    kind = patch.get("kind")
    if start == 0 and stop == layer_count and kind != "block":
        granularity = "whole_cache"
    elif stop - start == 1 and kind != "block":
        granularity = "layer"
    else:
        granularity = "block"
    return granularity, start, stop


def _role(slots: frozenset[str], family: Mapping[str, frozenset[str]]) -> str | None:
    for role in ("content", "dynamics", "combined"):
        if slots == family[role]:
            return role
    return None


def _roles(patch: Mapping[str, Any], slots: frozenset[str]) -> list[tuple[str, str]]:
    """Resolve factorial roles, preferring probe-emitted semantic aliases."""
    name = str(patch.get("name", ""))
    marker = ":slots="
    if marker in name:
        label = name.split(marker, 1)[1].split(",", 1)[0]
        aliases = {
            "content": [("content_dynamics", "content")],
            "dynamics": [
                ("content_dynamics", "dynamics"),
                ("core_content_dynamics", "dynamics"),
            ],
            "delta": [("content_dynamics", "combined")],
            "core_content": [("core_content_dynamics", "content")],
            "core_content_plus_dynamics": [("core_content_dynamics", "combined")],
        }
        return aliases.get(label, [])
    resolved = []
    for family_name, family in _FAMILIES.items():
        role = _role(slots, family)
        if role is not None:
            resolved.append((family_name, role))
    return resolved


def analyze_content_dynamics(scan: Mapping[str, Any]) -> dict[str, Any]:
    """Return per-item whole-cache, block, layer, and factorial interaction effects."""
    items = scan.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("scan must contain a non-empty items list")
    seen_ids: set[str] = set()
    effect_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []

    for item in items:
        item_id = str(item.get("item_id", ""))
        if not item_id or item_id in seen_ids:
            raise ValueError(f"missing or duplicate item ID {item_id!r}")
        seen_ids.add(item_id)
        native_map = _logits(_condition(item, "native"))
        mapped_map = _logits(_condition(item, "mapped"))
        endpoint_ids = sorted(native_map.keys() & mapped_map.keys())
        if not endpoint_ids:
            raise ValueError(f"item {item_id!r} has no shared endpoint target tokens")
        native = np.asarray([native_map[token_id] for token_id in endpoint_ids], dtype=np.float64)
        mapped = np.asarray([mapped_map[token_id] for token_id in endpoint_ids], dtype=np.float64)
        full = mapped - native
        layer_count = max(
            (int(row["layer"]) for row in item.get("geometry", []) if isinstance(row, Mapping)),
            default=-1,
        ) + 1
        patches = [row for row in item["conditions"] if isinstance(row.get("patch"), Mapping)]
        if layer_count <= 0:
            layer_count = max(int(row["patch"]["layer_stop"]) for row in patches)

        indexed: dict[tuple[str, str, str, int, int, str], tuple[dict[str, Any], np.ndarray]] = {}
        for condition in patches:
            patch = condition["patch"]
            slots = frozenset(str(value) for value in patch.get("slots", []))
            region = _region(condition, layer_count=layer_count)
            if region is None:
                continue
            granularity, start, stop = region
            condition_map = _logits(condition)
            missing = sorted(set(endpoint_ids) - condition_map.keys())
            if missing:
                raise ValueError(f"item {item_id!r} condition {condition.get('name')!r} misses target IDs {missing}")
            vector = np.asarray([condition_map[token_id] for token_id in endpoint_ids], dtype=np.float64)
            base = str(condition.get("base", patch.get("base", "")))
            if base == "native":
                effect = vector - native
            elif base == "mapped":
                effect = mapped - vector
            else:
                raise ValueError(f"condition {condition.get('name')!r} has invalid base {base!r}")
            direction = f"{base}_base"
            for family_name, role in _roles(patch, slots):
                key = (family_name, direction, granularity, start, stop)
                if (key + (role,)) in indexed:
                    raise ValueError(f"item {item_id!r} has duplicate {family_name}/{role} patch at {key[1:]}")
                row = {
                    "item_id": item_id,
                    "family": family_name,
                    "role": role,
                    "direction": direction,
                    "granularity": granularity,
                    "layer_start": start,
                    "layer_stop": stop,
                    "condition": str(condition.get("name")),
                    "effect_norm": float(np.linalg.norm(effect)),
                    "projection_fraction_on_full": _projection(effect, full),
                    "cosine_with_full": _cosine(effect, full),
                    "target_token_count": len(endpoint_ids),
                }
                effect_rows.append(row)
                indexed[key + (role,)] = (row, effect)

        keys = {(family, direction, granularity, start, stop) for family, direction, granularity, start, stop, _ in indexed}
        for key in sorted(keys):
            family, direction, granularity, start, stop = key
            roles = {role: indexed.get(key + (role,)) for role in ("content", "dynamics", "combined")}
            if any(value is None for value in roles.values()):
                continue
            content = roles["content"][1]  # type: ignore[index]
            dynamics = roles["dynamics"][1]  # type: ignore[index]
            combined = roles["combined"][1]  # type: ignore[index]
            interaction = combined - content - dynamics
            additive = content + dynamics
            interaction_rows.append({
                "item_id": item_id,
                "family": family,
                "direction": direction,
                "granularity": granularity,
                "layer_start": start,
                "layer_stop": stop,
                "content_effect_norm": float(np.linalg.norm(content)),
                "dynamics_effect_norm": float(np.linalg.norm(dynamics)),
                "combined_effect_norm": float(np.linalg.norm(combined)),
                "additive_prediction_norm": float(np.linalg.norm(additive)),
                "interaction_norm": float(np.linalg.norm(interaction)),
                "interaction_fraction_of_combined": (
                    float(np.linalg.norm(interaction) / np.linalg.norm(combined))
                    if float(np.linalg.norm(combined)) > _EPS else None
                ),
                "interaction_projection_fraction_on_full": _projection(interaction, full),
                "combined_projection_fraction_on_full": _projection(combined, full),
                "additive_combined_cosine": _cosine(additive, combined),
            })

    counts: dict[str, int] = {}
    for row in interaction_rows:
        counts[row["granularity"]] = counts.get(row["granularity"], 0) + 1
    return {
        "schema_version": "1.0",
        "source": {key: scan.get(key) for key in ("pair", "map_name", "map_run_key", "eval_id", "endpoint_selection")},
        "item_ids": sorted(seen_ids),
        "effects": sorted(effect_rows, key=lambda row: (row["item_id"], row["family"], row["direction"], row["granularity"], row["layer_start"], row["role"])),
        "interactions": interaction_rows,
        "interaction_counts_by_granularity": dict(sorted(counts.items())),
    }


def render_markdown(analysis: Mapping[str, Any]) -> str:
    lines = ["# Content/dynamics causal interactions", ""]
    lines.append(f"Items: **{len(analysis['item_ids'])}**. Complete factorial contrasts: **{len(analysis['interactions'])}**.")
    lines.extend(["", "| Item | Family | Direction | Scale | Layers | Combined projection | Interaction norm | Interaction / combined |", "|---|---|---|---|---:|---:|---:|---:|"])
    for row in analysis["interactions"]:
        ratio = row["interaction_fraction_of_combined"]
        projection = row["combined_projection_fraction_on_full"]
        lines.append(
            f"| {row['item_id']} | {row['family']} | {row['direction']} | {row['granularity']} | "
            f"[{row['layer_start']},{row['layer_stop']}) | "
            f"{'n/a' if projection is None else f'{projection:.4g}'} | {row['interaction_norm']:.4g} | "
            f"{'n/a' if ratio is None else f'{ratio:.4g}'} |"
        )
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, help="cache_semantics_probe JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    scan = json.loads(args.scan.read_text(encoding="utf-8"))
    analysis = analyze_content_dynamics(scan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(args.output_dir / "effects.csv", analysis["effects"])
    _write_csv(args.output_dir / "interactions.csv", analysis["interactions"])
    (args.output_dir / "findings.md").write_text(render_markdown(analysis), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
