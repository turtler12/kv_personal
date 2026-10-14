"""Strict, offline reporting for dense-ladder downstream evaluations.

The reporter deliberately treats absent experiments as missing data.  It never
fills matrix cells with zero and never combines prompt, metric, sample, budget,
or study-type cohorts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "dense-ladder-eval.v1"
NODES = (
    "H0.6",
    "H1.7",
    "H4",
    "H8",
    "H14",
    "H32",
    "B0.6",
    "B1.7",
    "B4",
    "B8",
    "B14",
    "I4",
)
MAPPED_REGIMES = ("trained_pair", "zero_shot_weight_variant")
MODES = ("native", "no_source", "mapped_unaware", "mapped_aware", "wrong_cache")
REGIMES = (*MAPPED_REGIMES, "native", "no_source", "wrong_cache")
COHORT_FIELDS = (
    "sample_manifest_sha",
    "prompt_protocol",
    "metric_protocol",
    "study_type",
    "phase1_steps",
    "phase2_steps",
)
REQUIRED_FIELDS = (
    "schema",
    *COHORT_FIELDS,
    "source_node",
    "target_node",
    "adapter_train_source",
    "adapter_train_target",
    "checkpoint_sha",
    "task",
    "id",
    "mode",
    "regime",
    "correct",
    "prediction",
    "valid",
)


@dataclass(frozen=True)
class Cohort:
    sample_manifest_sha: str
    prompt_protocol: str
    metric_protocol: str
    study_type: str
    phase1_steps: int
    phase2_steps: int

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "Cohort":
        return cls(*(row[name] for name in COHORT_FIELDS))

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in COHORT_FIELDS}

    @property
    def slug(self) -> str:
        readable = "__".join(
            str(value) for value in (
                self.study_type,
                self.prompt_protocol,
                self.metric_protocol,
                f"p1-{self.phase1_steps}",
                f"p2-{self.phase2_steps}",
                self.sample_manifest_sha[:12],
            )
        )
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", readable).strip("-")


def _merge_provenance(raw: Mapping[str, Any]) -> dict[str, Any]:
    row = dict(raw)
    if "schema" not in row and "schema_version" in row:
        row["schema"] = row["schema_version"]
    provenance = row.pop("provenance", None)
    if provenance is not None:
        if not isinstance(provenance, Mapping):
            raise ValueError("provenance must be an object")
        for key, value in provenance.items():
            if key in row and row[key] != value:
                raise ValueError(f"conflicting top-level and provenance value for {key}")
            row.setdefault(key, value)
    if "sample_manifest_sha" not in row and "sample_manifest_sha256" in row:
        row["sample_manifest_sha"] = row["sample_manifest_sha256"]
    if row.get("mode") in ("native", "no_source"):
        row.setdefault("adapter_train_source", None)
        row.setdefault("adapter_train_target", None)
        row.setdefault("checkpoint_sha", None)
    return row


def _iter_json(path: Path) -> Iterable[Mapping[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise ValueError(f"{path}:{line_number}: row must be an object")
            yield value
        return
    if isinstance(value, list):
        values = value
    elif isinstance(value, Mapping) and isinstance(value.get("rows"), list):
        values = value["rows"]
    elif isinstance(value, Mapping):
        values = [value]
    else:
        raise ValueError(f"{path}: expected an object, array, or JSONL")
    for item in values:
        if not isinstance(item, Mapping):
            raise ValueError(f"{path}: row must be an object")
        yield item


def load_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load JSON/JSONL rows, flatten provenance, and reject ambiguous scoring."""
    rows: list[dict[str, Any]] = []
    for path_like in paths:
        path = Path(path_like)
        for raw in _iter_json(path):
            row = _merge_provenance(raw)
            missing = [name for name in REQUIRED_FIELDS if name not in row]
            if missing:
                raise ValueError(f"{path}: missing fields: {', '.join(missing)}")
            if row["schema"] != SCHEMA:
                raise ValueError(f"unsupported schema: {row['schema']!r}")
            if row["source_node"] not in NODES or row["target_node"] not in NODES:
                raise ValueError("unknown source_node or target_node")
            if row["mode"] not in MODES or row["regime"] not in REGIMES:
                raise ValueError("unknown mode or regime")
            if not isinstance(row["correct"], bool) or not isinstance(row["valid"], bool):
                raise ValueError("correct and valid must be booleans")
            if row["correct"] and not row["valid"]:
                raise ValueError("an invalid prediction cannot be correct")
            for field in ("phase1_steps", "phase2_steps"):
                if not isinstance(row[field], int) or row[field] < 0:
                    raise ValueError(f"{field} must be a non-negative integer")
            if row["mode"] in ("mapped_unaware", "mapped_aware") and row["regime"] not in MAPPED_REGIMES:
                raise ValueError("mapped modes require a mapped regime")
            if row["mode"] in ("native", "no_source", "wrong_cache") and row["regime"] != row["mode"]:
                raise ValueError(f"{row['mode']} mode requires the same-named regime")
            rows.append(row)
    if not rows:
        raise ValueError("no evaluation rows")
    _reject_semantic_duplicates(rows)
    return rows


def _reject_semantic_duplicates(rows: Sequence[Mapping[str, Any]]) -> None:
    seen: set[tuple[Any, ...]] = set()
    baselines: set[tuple[Any, ...]] = set()
    for row in rows:
        identity = (
            Cohort.from_row(row),
            row["source_node"], row["target_node"],
            row["adapter_train_source"], row["adapter_train_target"],
            row["checkpoint_sha"], row["task"], str(row["id"]),
            row["mode"], row["regime"],
        )
        if identity in seen:
            raise ValueError(f"duplicate score row for {identity[6:]}")
        seen.add(identity)
        if row["mode"] in ("native", "no_source"):
            baseline_key = (
                Cohort.from_row(row), row["target_node"], row["task"],
                str(row["id"]), row["mode"],
            )
            if baseline_key in baselines:
                raise ValueError(
                    "native/no_source baselines must be stored once per receiver example"
                )
            baselines.add(baseline_key)


def split_cohorts(rows: Sequence[Mapping[str, Any]]) -> dict[Cohort, list[Mapping[str, Any]]]:
    result: dict[Cohort, list[Mapping[str, Any]]] = {}
    for row in rows:
        result.setdefault(Cohort.from_row(row), []).append(row)
    return result


def _task_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for row in rows:
        result.setdefault(str(row["task"]), []).append(float(row["correct"]))
    return result


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _stratified_bootstrap(
    task_values: Mapping[str, Sequence[float]], *, iterations: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    samples: list[float] = []
    tasks = sorted(task_values)
    for _ in range(iterations):
        task_means = []
        for task in tasks:
            values = task_values[task]
            drawn = [values[rng.randrange(len(values))] for _ in values]
            task_means.append(sum(drawn) / len(drawn))
        samples.append(sum(task_means) / len(task_means))
    return _quantile(samples, 0.025), _quantile(samples, 0.975)


def accuracy_summary(
    rows: Sequence[Mapping[str, Any]], *, iterations: int = 2000, seed: int = 20261008
) -> dict[str, Any]:
    if not rows:
        raise ValueError("accuracy requires at least one row")
    tasks = _task_scores(rows)
    task_accuracy = {task: sum(values) / len(values) for task, values in tasks.items()}
    macro = sum(task_accuracy.values()) / len(task_accuracy)
    micro = sum(sum(values) for values in tasks.values()) / sum(len(v) for v in tasks.values())
    low, high = _stratified_bootstrap(tasks, iterations=iterations, seed=seed)
    return {
        "macro_accuracy": macro,
        "micro_accuracy": micro,
        "macro_ci95_low": low,
        "macro_ci95_high": high,
        "task_accuracy": task_accuracy,
        "tasks": len(tasks),
        "examples": sum(len(v) for v in tasks.values()),
        "valid_examples": sum(bool(row["valid"]) for row in rows),
        "truncated_examples": sum(bool(row.get("truncated", False)) for row in rows),
    }


def paired_delta_summary(
    mapped: Sequence[Mapping[str, Any]],
    native: Sequence[Mapping[str, Any]],
    *,
    iterations: int = 2000,
    seed: int = 20261008,
) -> dict[str, Any] | None:
    """Return mapped-minus-native macro delta, or None when pairing is incomplete."""
    mapped_by_key = {(str(r["task"]), str(r["id"])): r for r in mapped}
    native_by_key = {(str(r["task"]), str(r["id"])): r for r in native}
    if len(mapped_by_key) != len(mapped) or len(native_by_key) != len(native):
        raise ValueError("duplicate task/id within paired comparison")
    if mapped_by_key.keys() != native_by_key.keys():
        return None
    if not mapped_by_key:
        return None
    by_task: dict[str, list[float]] = {}
    for key in sorted(mapped_by_key):
        task, _ = key
        by_task.setdefault(task, []).append(
            float(mapped_by_key[key]["correct"]) - float(native_by_key[key]["correct"])
        )
    task_deltas = {task: sum(v) / len(v) for task, v in by_task.items()}
    delta = sum(task_deltas.values()) / len(task_deltas)
    low, high = _stratified_bootstrap(by_task, iterations=iterations, seed=seed)
    return {
        "macro_delta_to_native": delta,
        "delta_ci95_low": low,
        "delta_ci95_high": high,
        "paired_examples": len(mapped_by_key),
        "paired_tasks": len(by_task),
    }


def normalized_recovery_summary(
    mapped: Sequence[Mapping[str, Any]],
    native: Sequence[Mapping[str, Any]],
    no_source: Sequence[Mapping[str, Any]],
    *,
    iterations: int = 2000,
    seed: int = 20261008,
) -> dict[str, Any] | None:
    """Return (mapped-no_source)/(native-no_source) with exact triple pairing."""
    arms = []
    for rows in (mapped, native, no_source):
        indexed = {(str(row["task"]), str(row["id"])): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError("duplicate task/id within recovery comparison")
        arms.append(indexed)
    mapped_by_key, native_by_key, no_source_by_key = arms
    if not mapped_by_key or not (
        mapped_by_key.keys() == native_by_key.keys() == no_source_by_key.keys()
    ):
        return None
    triples: dict[str, list[tuple[float, float, float]]] = {}
    for task, item_id in sorted(mapped_by_key):
        key = (task, item_id)
        triples.setdefault(task, []).append(
            (
                float(mapped_by_key[key]["correct"]),
                float(native_by_key[key]["correct"]),
                float(no_source_by_key[key]["correct"]),
            )
        )

    def recovery(selected: Mapping[str, Sequence[tuple[float, float, float]]]) -> float | None:
        task_means = []
        for values in selected.values():
            count = len(values)
            task_means.append(tuple(sum(value[i] for value in values) / count for i in range(3)))
        mapped_macro, native_macro, no_source_macro = (
            sum(value[i] for value in task_means) / len(task_means) for i in range(3)
        )
        denominator = native_macro - no_source_macro
        if abs(denominator) < 1e-12:
            return None
        return (mapped_macro - no_source_macro) / denominator

    point = recovery(triples)
    if point is None:
        return {
            "normalized_recovery": None,
            "recovery_ci95_low": None,
            "recovery_ci95_high": None,
            "recovery_pairing_complete": True,
        }
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(iterations):
        drawn = {
            task: [values[rng.randrange(len(values))] for _ in values]
            for task, values in triples.items()
        }
        value = recovery(drawn)
        if value is not None:
            samples.append(value)
    return {
        "normalized_recovery": point,
        "recovery_ci95_low": _quantile(samples, 0.025) if samples else None,
        "recovery_ci95_high": _quantile(samples, 0.975) if samples else None,
        "recovery_pairing_complete": True,
    }


def _only_one_adapter(rows: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
    identities = {
        (row["adapter_train_source"], row["adapter_train_target"], row["checkpoint_sha"])
        for row in rows
    }
    if len(identities) != 1:
        raise ValueError("a matrix cell cannot pool multiple adapter checkpoints")
    return next(iter(identities))


def summarize_cohort(
    rows: Sequence[Mapping[str, Any]], *, iterations: int = 2000
) -> dict[str, Any]:
    rows = [_merge_provenance(row) for row in rows]
    _reject_semantic_duplicates(rows)
    cohorts = split_cohorts(rows)
    if len(cohorts) != 1:
        raise ValueError("refusing to mix cohorts in one summary or plot")
    cohort = next(iter(cohorts))
    native_by_target: dict[str, list[Mapping[str, Any]]] = {}
    no_source_by_target: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["mode"] == "native":
            native_by_target.setdefault(str(row["target_node"]), []).append(row)
        elif row["mode"] == "no_source":
            no_source_by_target.setdefault(str(row["target_node"]), []).append(row)
    native_summary = {
        target: accuracy_summary(values, iterations=iterations)
        for target, values in sorted(native_by_target.items(), key=lambda item: NODES.index(item[0]))
    }
    cells: list[dict[str, Any]] = []
    for regime in MAPPED_REGIMES:
        grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for row in rows:
            if row["mode"] == "mapped_unaware" and row["regime"] == regime:
                grouped.setdefault((str(row["source_node"]), str(row["target_node"])), []).append(row)
        for (source, target), values in sorted(
            grouped.items(), key=lambda item: (NODES.index(item[0][0]), NODES.index(item[0][1]))
        ):
            train_source, train_target, checkpoint_sha = _only_one_adapter(values)
            result = {
                "source_node": source,
                "target_node": target,
                "regime": regime,
                "adapter_train_source": train_source,
                "adapter_train_target": train_target,
                "checkpoint_sha": checkpoint_sha,
                **accuracy_summary(values, iterations=iterations),
            }
            paired = paired_delta_summary(
                values, native_by_target.get(target, []), iterations=iterations
            )
            result["pairing_complete"] = paired is not None
            if paired is not None:
                result.update(paired)
            else:
                result.update({
                    "macro_delta_to_native": None,
                    "delta_ci95_low": None,
                    "delta_ci95_high": None,
                    "paired_examples": 0,
                    "paired_tasks": 0,
                })
            recovered = normalized_recovery_summary(
                values,
                native_by_target.get(target, []),
                no_source_by_target.get(target, []),
                iterations=iterations,
            )
            if recovered is None:
                result.update({
                    "normalized_recovery": None,
                    "recovery_ci95_low": None,
                    "recovery_ci95_high": None,
                    "recovery_pairing_complete": False,
                })
            else:
                result.update(recovered)
            cells.append(result)
    return {"schema": "dense-ladder-report.v1", "cohort": cohort.as_dict(), "cells": cells, "native": native_summary}


def completion_coverage(
    summary: Mapping[str, Any], planned_edges: Sequence[Mapping[str, Any]] | None
) -> dict[str, Any]:
    observed = {
        (cell["source_node"], cell["target_node"], cell["regime"])
        for cell in summary["cells"]
    }
    if planned_edges is None:
        return {"planned": None, "observed": len(observed), "fraction": None, "missing": []}
    planned = set()
    for edge in planned_edges:
        source = str(edge.get("source_node", edge.get("source", "")))
        target = str(edge.get("target_node", edge.get("target", "")))
        regime = str(edge["regime"])
        if source not in NODES or target not in NODES or regime not in MAPPED_REGIMES:
            raise ValueError(f"invalid planned evaluation edge: {edge!r}")
        planned.add((source, target, regime))
    missing = sorted(planned - observed, key=lambda v: (v[2], NODES.index(v[0]), NODES.index(v[1])))
    return {
        "planned": len(planned),
        "observed": len(planned & observed),
        "fraction": (len(planned & observed) / len(planned)) if planned else None,
        "missing": [dict(zip(("source_node", "target_node", "regime"), item)) for item in missing],
    }


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _write_csv(path: Path, cells: Sequence[Mapping[str, Any]]) -> None:
    fields = (
        "source_node", "target_node", "regime", "adapter_train_source",
        "adapter_train_target", "checkpoint_sha", "macro_accuracy", "micro_accuracy",
        "macro_ci95_low", "macro_ci95_high", "macro_delta_to_native",
        "delta_ci95_low", "delta_ci95_high", "pairing_complete", "tasks", "examples",
        "normalized_recovery", "recovery_ci95_low", "recovery_ci95_high",
        "recovery_pairing_complete", "valid_examples", "truncated_examples",
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, dir=path.parent) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cells)
        handle.flush()
        os.fsync(handle.fileno())
        temp_name = handle.name
    os.replace(temp_name, path)


def _render_matrix(summary: Mapping[str, Any], regime: str, metric: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    values = np.full((len(NODES), len(NODES)), np.nan)
    for cell in summary["cells"]:
        if cell["regime"] == regime and cell[metric] is not None:
            values[NODES.index(cell["source_node"]), NODES.index(cell["target_node"])] = cell[metric]
    diverging = metric in ("macro_delta_to_native", "normalized_recovery")
    cmap = plt.get_cmap("coolwarm" if diverging else "viridis").copy()
    cmap.set_bad("#d9d9d9")
    fig, axis = plt.subplots(figsize=(11, 9), constrained_layout=True)
    finite = values[~np.isnan(values)]
    bound = max(1.0, float(np.abs(finite).max())) if diverging and finite.size else 1.0
    image = axis.imshow(values, cmap=cmap, vmin=(-bound if diverging else 0), vmax=bound)
    axis.set_xticks(range(len(NODES)), NODES, rotation=45, ha="right")
    axis.set_yticks(range(len(NODES)), NODES)
    axis.set_xlabel("Receiver model")
    axis.set_ylabel("Source model")
    title_metric = {
        "macro_accuracy": "macro accuracy",
        "macro_delta_to_native": "macro accuracy delta to native",
        "normalized_recovery": "normalized recovered signal",
    }[metric]
    axis.set_title(f"{regime.replace('_', ' ')}: {title_metric}\nGray = unmeasured")
    for row in range(len(NODES)):
        for column in range(len(NODES)):
            if not math.isnan(values[row, column]):
                axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, label=title_metric)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _render_native(summary: Mapping[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = [node for node in NODES if node in summary["native"]]
    values = [summary["native"][node]["macro_accuracy"] for node in targets]
    lows = [values[i] - summary["native"][node]["macro_ci95_low"] for i, node in enumerate(targets)]
    highs = [summary["native"][node]["macro_ci95_high"] - values[i] for i, node in enumerate(targets)]
    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.bar(targets, values, yerr=[lows, highs], color="#4472c4", capsize=3)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Equal-task macro accuracy")
    axis.set_xlabel("Receiver model")
    axis.set_title("Native receiver controls (95% task-stratified bootstrap CI)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _atomic_render(renderer: Any, summary: Mapping[str, Any], path: Path, *args: Any) -> None:
    """Render a figure beside its destination, then atomically publish it."""
    with tempfile.NamedTemporaryFile(
        suffix=path.suffix, prefix=f".{path.stem}.", dir=path.parent, delete=False
    ) as handle:
        temp_path = Path(handle.name)
    try:
        renderer(summary, *args, temp_path)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def build_cohort(
    rows: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    planned_edges: Sequence[Mapping[str, Any]] | None = None,
    iterations: int = 2000,
) -> dict[str, Any]:
    """Build CSV, JSON, PNG, and SVG artifacts for exactly one cohort."""
    summary = summarize_cohort(rows, iterations=iterations)
    summary["coverage"] = completion_coverage(summary, planned_edges)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_text(output / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_csv(output / "cells.csv", summary["cells"])
    artifacts = ["summary.json", "cells.csv"]
    for regime in MAPPED_REGIMES:
        for metric, suffix in (
            ("macro_accuracy", "accuracy"),
            ("macro_delta_to_native", "delta-native"),
            ("normalized_recovery", "recovered-signal"),
        ):
            for extension in ("png", "svg"):
                name = f"matrix-{regime}-{suffix}.{extension}"
                _atomic_render(_render_matrix, summary, output / name, regime, metric)
                artifacts.append(name)
    for extension in ("png", "svg"):
        name = f"native-controls.{extension}"
        _atomic_render(_render_native, summary, output / name)
        artifacts.append(name)
    manifest = {
        "schema": "dense-ladder-artifacts.v1",
        "cohort": summary["cohort"],
        "artifacts": artifacts,
        "summary_sha256": hashlib.sha256((output / "summary.json").read_bytes()).hexdigest(),
    }
    _atomic_text(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def build(
    paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    planned_edges: Sequence[Mapping[str, Any]] | None = None,
    iterations: int = 2000,
) -> dict[str, Any]:
    """Partition inputs into cohorts and build each cohort independently."""
    rows = load_rows(paths)
    root = Path(output_dir)
    manifests = []
    for cohort, cohort_rows in sorted(split_cohorts(rows).items(), key=lambda item: item[0].slug):
        manifest = build_cohort(
            cohort_rows, root / cohort.slug, planned_edges=planned_edges, iterations=iterations
        )
        manifests.append({"directory": cohort.slug, **manifest})
    result = {"schema": "dense-ladder-build.v1", "cohorts": manifests}
    _atomic_text(root / "index.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--planned-edges", type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args(argv)
    planned = json.loads(args.planned_edges.read_text()) if args.planned_edges else None
    result = build(
        args.inputs,
        args.output_dir,
        planned_edges=planned,
        iterations=args.bootstrap_iterations,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
