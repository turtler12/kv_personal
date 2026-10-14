"""Per-task accuracy and native-delta matrices for the 44-edge ladder plan."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from . import plot
from .overview import MODEL_LABELS
from .registry import evaluation_edges


TASKS = ("arc_challenge", "mmlu_redux", "medqa", "openbookqa")
TASK_LABELS = {
    "arc_challenge": "ARC-Challenge",
    "mmlu_redux": "MMLU-Redux",
    "medqa": "MedQA",
    "openbookqa": "OpenBookQA",
}


def _planned() -> list[dict[str, str]]:
    return [
        {
            "source_node": str(edge["source"]),
            "target_node": str(edge["target"]),
            "adapter_train_source": str(edge["train_source"]),
            "adapter_train_target": str(edge["train_target"]),
            "regime": str(edge["regime"]),
        }
        for edge in evaluation_edges()
    ]


def summarize_tasks(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return all 44 planned edges for each task, including explicit missing rows."""
    cohorts = plot.split_cohorts(rows)
    if len(cohorts) != 1:
        raise ValueError("refusing to mix cohorts in one per-task plot")
    native: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    mapped: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        task = str(row["task"])
        if task not in TASKS:
            continue
        target = str(row["target_node"])
        if row["mode"] == "native":
            native.setdefault((target, task), []).append(row)
        elif row["mode"] == "mapped_unaware" and row["regime"] in plot.MAPPED_REGIMES:
            key = (str(row["source_node"]), target, str(row["regime"]), task)
            mapped.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for task in TASKS:
        for edge in _planned():
            key = (edge["source_node"], edge["target_node"], edge["regime"], task)
            mapped_rows = mapped.get(key, [])
            native_rows = native.get((edge["target_node"], task), [])
            mapped_accuracy = (
                sum(bool(row["correct"]) for row in mapped_rows) / len(mapped_rows)
                if mapped_rows else None
            )
            native_accuracy = (
                sum(bool(row["correct"]) for row in native_rows) / len(native_rows)
                if native_rows else None
            )
            paired = (
                plot.paired_delta_summary(mapped_rows, native_rows, iterations=200)
                if mapped_rows and native_rows else None
            )
            output.append({
                **edge,
                "task": task,
                "observed": bool(mapped_rows),
                "correct": sum(bool(row["correct"]) for row in mapped_rows),
                "total": len(mapped_rows),
                "mapped_accuracy": mapped_accuracy,
                "native_accuracy": native_accuracy,
                "delta_to_native": (
                    paired["macro_delta_to_native"] if paired is not None else None
                ),
                "pairing_complete": paired is not None,
            })
    return output


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", delete=False, dir=path.parent
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = handle.name
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=path.parent
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = handle.name
    os.replace(temporary, path)


def _render(
    destination: Path,
    records: Sequence[Mapping[str, Any]],
    cohort: plot.Cohort,
    *,
    metric: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    import numpy as np

    delta = metric == "delta_to_native"
    figure, axes = plt.subplots(2, 2, figsize=(17, 14), constrained_layout=False)
    planned = {(edge["source_node"], edge["target_node"]): edge for edge in _planned()}
    observed_cells = len({
        (str(row["source_node"]), str(row["target_node"]))
        for row in records if row["observed"]
    })
    color_map = plt.get_cmap("coolwarm" if delta else "viridis").copy()
    color_map.set_bad(alpha=0)
    last_image = None
    for axis, task in zip(axes.flat, TASKS, strict=True):
        # 0 = unplanned, 1 = planned but not yet observed.
        background = np.zeros((len(plot.NODES), len(plot.NODES)))
        for source, target in planned:
            background[plot.NODES.index(source), plot.NODES.index(target)] = 1
        axis.imshow(
            background,
            cmap=ListedColormap(["#b8b8b8", "#e5e5e5"]),
            vmin=0,
            vmax=1,
        )
        values = np.full((len(plot.NODES), len(plot.NODES)), np.nan)
        for record in records:
            if record["task"] != task or record[metric] is None:
                continue
            row = plot.NODES.index(str(record["source_node"]))
            column = plot.NODES.index(str(record["target_node"]))
            values[row, column] = 100 * float(record[metric])
        last_image = axis.imshow(
            values,
            cmap=color_map,
            vmin=-100 if delta else 0,
            vmax=100,
        )
        for source, target in planned:
            row = plot.NODES.index(source)
            column = plot.NODES.index(target)
            edge = planned[(source, target)]
            trained = edge["regime"] == "trained_pair"
            axis.add_patch(Rectangle(
                (column - 0.48, row - 0.48), 0.96, 0.96,
                fill=False,
                edgecolor="#111111" if trained else "#ffffff",
                linewidth=2.1 if trained else 0.8,
                linestyle="-" if trained else ":",
            ))
            value = values[row, column]
            if not math.isnan(value):
                if delta:
                    label = f"{value:+.0f}"
                    text_color = "white" if abs(value) > 42 else "black"
                else:
                    label = f"{value:.0f}"
                    text_color = "white" if value < 58 else "black"
                axis.text(
                    column, row, label, ha="center", va="center",
                    fontsize=8, color=text_color, fontweight="semibold",
                )
        axis.set_xticks(
            range(len(plot.NODES)), [MODEL_LABELS[node] for node in plot.NODES],
            rotation=48, ha="right", fontsize=8,
        )
        axis.set_yticks(
            range(len(plot.NODES)), [MODEL_LABELS[node] for node in plot.NODES],
            fontsize=8,
        )
        axis.set_xlabel("Receiver model")
        axis.set_ylabel("Source model")
        axis.set_title(TASK_LABELS[task], loc="left", fontsize=12, fontweight="bold")
    assert last_image is not None
    color_axis = figure.add_axes((0.875, 0.19, 0.018, 0.61))
    color_bar = figure.colorbar(last_image, cax=color_axis)
    color_bar.set_label(
        "Mapped − native accuracy (percentage points)" if delta
        else "Mapped accuracy (%)"
    )
    title = (
        "Per-task degradation from receiver-native accuracy"
        if delta else "Per-task downstream accuracy across planned KV translations"
    )
    figure.suptitle(title, fontsize=17, fontweight="bold", y=0.985)
    figure.text(
        0.5, 0.952,
        f"{cohort.study_type.upper()} • phase I/II {cohort.phase1_steps}/{cohort.phase2_steps} steps • "
        f"{observed_cells}/44 edges observed • "
        f"{'fixed −100 to +100 pp scale' if delta else 'fixed 0–100% scale'}",
        ha="center", fontsize=10.5,
    )
    figure.text(
        0.5, 0.022,
        "Black solid border = directly trained adapter • white dotted border = zero-shot weight substitution • "
        "light gray = planned/pending • dark gray = outside the 44-edge plan",
        ha="center", fontsize=9,
    )
    figure.text(
        0.5, 0.006,
        f"Prompt: {cohort.prompt_protocol} • Metric: {cohort.metric_protocol}. "
        "Delta cells require exactly matched task/question IDs.",
        ha="center", fontsize=8, color="#444444",
    )
    figure.subplots_adjust(left=0.10, right=0.84, bottom=0.12, top=0.91, wspace=0.25, hspace=0.30)
    figure.savefig(destination, dpi=190)
    plt.close(figure)


def _atomic_figure(
    destination: Path,
    records: Sequence[Mapping[str, Any]],
    cohort: plot.Cohort,
    *,
    metric: str,
) -> None:
    with tempfile.NamedTemporaryFile(
        suffix=destination.suffix, prefix=f".{destination.stem}.",
        dir=destination.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        _render(temporary, records, cohort, metric=metric)
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def build_task_plots(
    paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    cohort_slug: str | None = None,
) -> dict[str, Any]:
    rows = plot.load_rows(paths)
    cohorts = plot.split_cohorts(rows)
    if cohort_slug is None:
        if len(cohorts) != 1:
            available = ", ".join(sorted(cohort.slug for cohort in cohorts))
            raise ValueError(f"multiple cohorts present; select --cohort from: {available}")
        cohort, selected = next(iter(cohorts.items()))
    else:
        matches = [(key, value) for key, value in cohorts.items() if key.slug == cohort_slug]
        if len(matches) != 1:
            raise ValueError(f"cohort slug not found or ambiguous: {cohort_slug}")
        cohort, selected = matches[0]
    records = summarize_tasks(selected)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_csv(output / "per-task-cells.csv", records)
    for stem, metric in (
        ("per-task-accuracy", "mapped_accuracy"),
        ("per-task-delta-native", "delta_to_native"),
    ):
        for extension in ("png", "svg"):
            _atomic_figure(
                output / f"{stem}.{extension}", records, cohort, metric=metric
            )
    observed = len({
        (str(record["source_node"]), str(record["target_node"]))
        for record in records if record["observed"]
    })
    paired = len({
        (str(record["source_node"]), str(record["target_node"]))
        for record in records if record["pairing_complete"]
    })
    manifest = {
        "schema": "dense-ladder-task-plots.v1",
        "cohort": cohort.as_dict(),
        "planned_edges": 44,
        "observed_edges": observed,
        "paired_delta_edges": paired,
        "tasks": list(TASKS),
        "artifacts": [
            "per-task-accuracy.png", "per-task-accuracy.svg",
            "per-task-delta-native.png", "per-task-delta-native.svg",
            "per-task-cells.csv",
        ],
    }
    _atomic_json(output / "manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cohort")
    args = parser.parse_args(argv)
    result = build_task_plots(args.inputs, args.output_dir, cohort_slug=args.cohort)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
