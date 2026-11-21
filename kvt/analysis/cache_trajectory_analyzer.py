"""Summarize ``cache_trajectory_probe`` JSON without loading models or GPUs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_METRICS = ("kl_reference_to_condition", "js_divergence", "logprob", "entropy")
_DEFAULT_COLLAPSE_FRACTION = 0.5


def _finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _reference_key(reference: Mapping[str, Any], index: int) -> str:
    condition = str(reference.get("reference_condition", ""))
    if not condition:
        raise ValueError(f"reference {index} has no reference_condition")
    seed = reference.get("seed")
    return f"{condition}:seed={seed}" if seed is not None else condition


def _condition_name(condition: Mapping[str, Any]) -> str:
    spec = condition.get("condition")
    if not isinstance(spec, Mapping) or not spec.get("name"):
        raise ValueError("condition trajectory has no condition.name")
    return str(spec["name"])


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("trajectory must contain at least one step")
    area = sum((left + right) / 2 for left, right in zip(values, values[1:], strict=False))
    maximum = max(values)
    return {
        "step_0": values[0],
        "area": area,
        "mean": sum(values) / len(values),
        "max": maximum,
        "max_step": values.index(maximum),
    }


def _persistence(values: Sequence[float], fraction: float) -> dict[str, float | int | None]:
    """Describe persistence relative to the absolute step-0 effect.

    Collapse is the first later step at or below ``fraction * abs(step_0)``.
    Recovery is the first subsequent step above that threshold.  A zero step-0
    effect uses threshold zero and therefore has no collapse/recovery.
    """
    magnitudes = [abs(value) for value in values]
    threshold = magnitudes[0] * fraction
    collapse = None
    recovery = None
    if threshold > 0:
        collapse = next((step for step, value in enumerate(magnitudes[1:], 1) if value <= threshold), None)
        if collapse is not None:
            recovery = next(
                (step for step, value in enumerate(magnitudes[collapse + 1 :], collapse + 1) if value > threshold),
                None,
            )
    persistent = sum(value > threshold for value in magnitudes) if threshold > 0 else 0
    return {
        "collapse_fraction": fraction,
        "collapse_threshold": threshold,
        "persistent_steps": persistent,
        "persistence_fraction": persistent / len(values),
        "collapse_step": collapse,
        "recovery_step": recovery,
    }


def analyze_trajectory(
    probe: Mapping[str, Any], *, collapse_fraction: float = _DEFAULT_COLLAPSE_FRACTION
) -> dict[str, Any]:
    """Analyze one serialized :class:`TrajectoryProbeResult` document."""
    if not math.isfinite(collapse_fraction) or not 0 < collapse_fraction < 1:
        raise ValueError("collapse_fraction must be finite and in (0, 1)")
    items = probe.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("probe must contain a non-empty items list")

    item_ids: set[str] = set()
    step_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for item in items:
        item_id = str(item.get("item_id", ""))
        if not item_id or item_id in item_ids:
            raise ValueError(f"missing or duplicate item_id {item_id!r}")
        item_ids.add(item_id)
        references = item.get("references")
        if not isinstance(references, list) or not references:
            raise ValueError(f"item {item_id!r} must contain references")
        reference_keys: set[str] = set()
        for reference_index, reference in enumerate(references):
            reference_key = _reference_key(reference, reference_index)
            if reference_key in reference_keys:
                raise ValueError(f"item {item_id!r} has duplicate reference {reference_key!r}")
            reference_keys.add(reference_key)
            reference_condition = str(reference["reference_condition"])
            conditions = reference.get("conditions")
            if not isinstance(conditions, list) or not conditions:
                raise ValueError(f"reference {reference_key!r} must contain conditions")
            by_name: dict[str, list[dict[str, Any]]] = {}
            expected_steps: list[int] | None = None
            for condition in conditions:
                name = _condition_name(condition)
                if name in by_name:
                    raise ValueError(f"reference {reference_key!r} has duplicate condition {name!r}")
                steps = condition.get("steps")
                if not isinstance(steps, list) or not steps:
                    raise ValueError(f"condition {name!r} must contain steps")
                step_numbers = [int(step.get("step", -1)) for step in steps]
                if step_numbers != list(range(len(steps))):
                    raise ValueError(f"condition {name!r} steps must be contiguous from zero")
                if expected_steps is None:
                    expected_steps = step_numbers
                elif step_numbers != expected_steps:
                    raise ValueError(f"reference {reference_key!r} conditions have mismatched steps")
                by_name[name] = steps

            reference_steps = by_name.get(reference_condition)
            if reference_steps is None:
                raise ValueError(f"reference condition {reference_condition!r} has no trajectory")
            reference_token_ids = reference.get("token_ids")
            if not isinstance(reference_token_ids, list) or len(reference_token_ids) != len(reference_steps):
                raise ValueError(f"reference {reference_key!r} token_ids must match its trajectory length")
            forced_token_ids = [int(step["forced_token_id"]) for step in reference_steps]
            if [int(token_id) for token_id in reference_token_ids] != forced_token_ids:
                raise ValueError(f"reference {reference_key!r} token_ids do not match its forced trajectory")
            for name, steps in by_name.items():
                metric_values: dict[str, list[float]] = {metric: [] for metric in _METRICS}
                effect_values: dict[str, list[float]] = {metric: [] for metric in _METRICS}
                for step, reference_step in zip(steps, reference_steps, strict=True):
                    alignment = ("position_id", "forced_token_id", "tokens_forced_before", "is_continuation_boundary")
                    mismatched = [field for field in alignment if step.get(field) != reference_step.get(field)]
                    if mismatched:
                        raise ValueError(
                            f"condition {name!r} does not share reference {reference_key!r} forced trajectory "
                            f"at step {step['step']}: mismatched {', '.join(mismatched)}"
                        )
                    values = {
                        metric: _finite(step[metric], f"{item_id}/{reference_key}/{name}/{metric}")
                        for metric in _METRICS
                    }
                    reference_values = {
                        metric: _finite(
                            reference_step[metric], f"{item_id}/{reference_key}/{reference_condition}/{metric}"
                        )
                        for metric in _METRICS
                    }
                    effects = {
                        "kl_reference_to_condition": values["kl_reference_to_condition"],
                        "js_divergence": values["js_divergence"],
                        "logprob": values["logprob"] - reference_values["logprob"],
                        "entropy": values["entropy"] - reference_values["entropy"],
                    }
                    row = {
                        "item_id": item_id,
                        "reference_key": reference_key,
                        "reference_condition": reference_condition,
                        "seed": reference.get("seed"),
                        "condition": name,
                        "step": int(step["step"]),
                        "position_id": int(step["position_id"]),
                        "forced_token_id": int(step["forced_token_id"]),
                        "forced_token_text": str(step.get("forced_token_text", "")),
                        **values,
                        **{f"{metric}_effect_vs_reference": value for metric, value in effects.items()},
                    }
                    step_rows.append(row)
                    for metric in _METRICS:
                        metric_values[metric].append(values[metric])
                        effect_values[metric].append(effects[metric])
                summary = {
                    "item_id": item_id,
                    "reference_key": reference_key,
                    "reference_condition": reference_condition,
                    "seed": reference.get("seed"),
                    "condition": name,
                    "step_count": len(steps),
                }
                for metric in _METRICS:
                    for key, value in _summary(metric_values[metric]).items():
                        summary[f"{metric}_{key}"] = value
                    for key, value in _summary(effect_values[metric]).items():
                        summary[f"{metric}_effect_{key}"] = value
                    for key, value in _persistence(effect_values[metric], collapse_fraction).items():
                        summary[f"{metric}_{key}"] = value
                summary_rows.append(summary)

            if "native" in by_name and "mapped" in by_name:
                for native, mapped in zip(by_name["native"], by_name["mapped"], strict=True):
                    comparison = {
                        "item_id": item_id,
                        "reference_key": reference_key,
                        "reference_condition": reference_condition,
                        "seed": reference.get("seed"),
                        "step": int(native["step"]),
                        "position_id": int(native["position_id"]),
                    }
                    for metric in _METRICS:
                        native_value = _finite(native[metric], f"native/{metric}")
                        mapped_value = _finite(mapped[metric], f"mapped/{metric}")
                        comparison[f"native_{metric}"] = native_value
                        comparison[f"mapped_{metric}"] = mapped_value
                        comparison[f"mapped_minus_native_{metric}"] = mapped_value - native_value
                    comparison_rows.append(comparison)

    metadata = {key: probe.get(key) for key in ("pair", "map_name", "map_run_key", "eval_id", "sampling")}
    return {
        "metadata": metadata,
        "collapse_fraction": collapse_fraction,
        "item_ids": sorted(item_ids),
        "stepwise": step_rows,
        "summaries": summary_rows,
        "mapped_native_comparisons": comparison_rows,
    }


def render_markdown(analysis: Mapping[str, Any]) -> str:
    """Render a concise, deterministic human-readable summary."""
    metadata = analysis["metadata"]
    lines = [
        "# Cache trajectory summary",
        "",
        f"- Pair: `{metadata.get('pair')}`",
        f"- Map: `{metadata.get('map_name')}`",
        f"- Items: {len(analysis['item_ids'])}",
        f"- Collapse threshold: {float(analysis['collapse_fraction']):.0%} of absolute step-0 effect",
        "",
        "| Item | Reference | Condition | Steps | JS step 0 | JS mean | JS max | JS persistence | Collapse | Recovery | Logprob effect mean |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["summaries"]:
        lines.append(
            f"| `{row['item_id']}` | `{row['reference_key']}` | `{row['condition']}` | {row['step_count']} | "
            f"{row['js_divergence_step_0']:.4g} | {row['js_divergence_mean']:.4g} | "
            f"{row['js_divergence_max']:.4g} | {row['js_divergence_persistence_fraction']:.0%} | "
            f"{row['js_divergence_collapse_step'] if row['js_divergence_collapse_step'] is not None else '-'} | "
            f"{row['js_divergence_recovery_step'] if row['js_divergence_recovery_step'] is not None else '-'} | "
            f"{row['logprob_effect_mean']:.4g} |"
        )
    lines.extend(
        [
            "",
            "Areas use trapezoidal integration over unit-spaced decode steps. Logprob and entropy effects are condition minus reference; KL and JS are already reference-relative.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="cache_trajectory_probe JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--collapse-fraction", type=float, default=_DEFAULT_COLLAPSE_FRACTION)
    args = parser.parse_args(argv)
    probe = json.loads(args.input.read_text(encoding="utf-8"))
    analysis = analyze_trajectory(probe, collapse_fraction=args.collapse_fraction)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(args.output_dir / "stepwise.csv", analysis["stepwise"])
    _write_csv(args.output_dir / "summaries.csv", analysis["summaries"])
    _write_csv(args.output_dir / "mapped_native_comparisons.csv", analysis["mapped_native_comparisons"])
    (args.output_dir / "findings.md").write_text(render_markdown(analysis), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
