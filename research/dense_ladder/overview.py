"""Render an author-friendly overview of a completed dense-ladder cohort.

This module consumes retained evaluation rows.  It never invents values for
unfinished edges: absent trained adapters and zero-shot substitutions remain
visibly gray and are counted as missing in the figure subtitle.
"""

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
from .registry import TRAIN_EDGES, evaluation_edges


MODEL_LABELS = {
    "H0.6": "0.6B Post",
    "H1.7": "1.7B Post",
    "H4": "4B Post",
    "H8": "8B Post",
    "H14": "14B Post",
    "H32": "32B Post",
    "B0.6": "0.6B Base",
    "B1.7": "1.7B Base",
    "B4": "4B Base",
    "B8": "8B Base",
    "B14": "14B Base",
    "I4": "4B Instruct-2507",
}
ARM_STYLES = {
    "native": ("Native receiver", "#252525", "o"),
    "mapped_unaware": ("Translated KV", "#2878b5", "s"),
    "no_source": ("No source", "#e07a1f", "^"),
    "wrong_cache": ("Wrong cache", "#9b59b6", "D"),
}


def _edge_label(source: str, target: str) -> str:
    source_size = MODEL_LABELS[source].split()[0].removesuffix("B")
    target_size = MODEL_LABELS[target].split()[0]
    return f"{source_size}→{target_size}"


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[str, list[Mapping[str, Any]]],
    dict[str, list[Mapping[str, Any]]],
    dict[tuple[str, str, str], list[Mapping[str, Any]]],
    dict[tuple[str, str], list[Mapping[str, Any]]],
]:
    native: dict[str, list[Mapping[str, Any]]] = {}
    no_source: dict[str, list[Mapping[str, Any]]] = {}
    mapped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    wrong: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        target = str(row["target_node"])
        mode = str(row["mode"])
        if mode == "native":
            native.setdefault(target, []).append(row)
        elif mode == "no_source":
            no_source.setdefault(target, []).append(row)
        elif mode == "mapped_unaware":
            key = (str(row["source_node"]), target, str(row["regime"]))
            mapped.setdefault(key, []).append(row)
        elif mode == "wrong_cache":
            key = (str(row["source_node"]), target)
            wrong.setdefault(key, []).append(row)
    return native, no_source, mapped, wrong


def _accuracy(rows: Sequence[Mapping[str, Any]], iterations: int) -> dict[str, Any] | None:
    return plot.accuracy_summary(rows, iterations=iterations) if rows else None


def _arm_records(
    rows: Sequence[Mapping[str, Any]], *, iterations: int
) -> list[dict[str, Any]]:
    native, no_source, mapped, wrong = _group_rows(rows)
    records: list[dict[str, Any]] = []
    for source, target in TRAIN_EDGES:
        selected = {
            "native": native.get(target, []),
            "mapped_unaware": mapped.get((source, target, "trained_pair"), []),
            "no_source": no_source.get(target, []),
            "wrong_cache": wrong.get((source, target), []),
        }
        native_rows = selected["native"]
        for arm, arm_rows in selected.items():
            accuracy = _accuracy(arm_rows, iterations)
            paired = (
                plot.paired_delta_summary(arm_rows, native_rows, iterations=iterations)
                if arm != "native" and arm_rows and native_rows
                else None
            )
            record = {
                "source_node": source,
                "target_node": target,
                "edge_label": _edge_label(source, target),
                "arm": arm,
                "observed": accuracy is not None,
                "macro_accuracy": None,
                "macro_ci95_low": None,
                "macro_ci95_high": None,
                "micro_accuracy": None,
                "examples": 0,
                "macro_delta_to_native": None,
                "delta_ci95_low": None,
                "delta_ci95_high": None,
                "pairing_complete": arm == "native" and accuracy is not None,
            }
            if accuracy is not None:
                record.update({key: accuracy[key] for key in (
                    "macro_accuracy", "macro_ci95_low", "macro_ci95_high",
                    "micro_accuracy", "examples",
                )})
            if paired is not None:
                record.update(paired)
                record["pairing_complete"] = True
            records.append(record)
    return records


def _task_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        mode = str(row["mode"])
        if mode not in ARM_STYLES:
            continue
        source = str(row["source_node"])
        target = str(row["target_node"])
        if mode == "mapped_unaware" and row["regime"] not in plot.MAPPED_REGIMES:
            continue
        grouped.setdefault((source, target, mode, str(row["task"])), []).append(row)
    result = []
    for (source, target, arm, task), values in sorted(grouped.items()):
        correct = sum(bool(row["correct"]) for row in values)
        result.append({
            "source_node": source,
            "target_node": target,
            "arm": arm,
            "task": task,
            "correct": correct,
            "total": len(values),
            "accuracy": correct / len(values),
        })
    return result


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = list(rows[0]) if rows else ["source_node", "target_node", "arm", "task"]
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", delete=False, dir=path.parent
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = handle.name
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=path.parent
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = handle.name
    os.replace(temporary, path)


def _render(
    destination: Path,
    summary: Mapping[str, Any],
    arm_records: Sequence[Mapping[str, Any]],
    *,
    question_count: int,
    task_count: int,
    coverage: Mapping[str, int],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, (edge_axis, heat_axis) = plt.subplots(
        1, 2, figsize=(19, 9.5), gridspec_kw={"width_ratios": (1.18, 1)},
        constrained_layout=False,
    )
    positions = np.arange(len(TRAIN_EDGES), dtype=float)
    offsets = {
        "native": -0.24,
        "mapped_unaware": -0.08,
        "no_source": 0.08,
        "wrong_cache": 0.24,
    }
    by_key = {
        (record["source_node"], record["target_node"], record["arm"]): record
        for record in arm_records
    }
    for index, (source, target) in enumerate(TRAIN_EDGES):
        mapped_record = by_key[(source, target, "mapped_unaware")]
        if not mapped_record["observed"]:
            edge_axis.axvspan(index - 0.43, index + 0.43, color="#ececec", zorder=0)
        for arm, (label, color, marker) in ARM_STYLES.items():
            record = by_key[(source, target, arm)]
            if not record["observed"]:
                continue
            value = float(record["macro_accuracy"])
            low = value - float(record["macro_ci95_low"])
            high = float(record["macro_ci95_high"]) - value
            edge_axis.errorbar(
                index + offsets[arm], value * 100, yerr=[[low * 100], [high * 100]],
                fmt=marker, color=color, markerfacecolor=color, markersize=5.5,
                capsize=2.5, linewidth=1.2, label=label if index == 0 else None,
                zorder=3,
            )
        if mapped_record["pairing_complete"]:
            delta = 100 * float(mapped_record["macro_delta_to_native"])
            delta_low = 100 * float(mapped_record["delta_ci95_low"])
            delta_high = 100 * float(mapped_record["delta_ci95_high"])
            edge_axis.text(
                index, 2.0, f"ΔN {delta:+.0f}\n[{delta_low:+.0f},{delta_high:+.0f}]",
                ha="center", va="bottom", fontsize=6.7, color="#275d86",
            )
    edge_axis.set_xticks(positions, [_edge_label(*edge) for edge in TRAIN_EDGES], rotation=48, ha="right")
    edge_axis.set_xlim(-0.55, len(TRAIN_EDGES) - 0.45)
    edge_axis.set_ylim(0, 100)
    edge_axis.set_ylabel("Equal-task macro accuracy (%)")
    edge_axis.set_xlabel("Trained adjacent adapter direction")
    edge_axis.set_title(
        "A  Trained adapters and controls\n"
        "Points: 95% task-stratified bootstrap CI; ΔN: paired delta to native (pp)",
        loc="left", fontsize=12, fontweight="bold",
    )
    edge_axis.grid(axis="y", color="#d8d8d8", linewidth=0.7)
    edge_axis.legend(frameon=False, ncol=2, loc="upper center")

    values = np.full((len(plot.NODES), len(plot.NODES)), np.nan)
    for cell in summary["cells"]:
        if cell["regime"] == "zero_shot_weight_variant":
            values[plot.NODES.index(cell["source_node"]), plot.NODES.index(cell["target_node"])] = (
                100 * float(cell["macro_accuracy"])
            )
    color_map = plt.get_cmap("viridis").copy()
    color_map.set_bad("#d9d9d9")
    image = heat_axis.imshow(values, cmap=color_map, vmin=0, vmax=100)
    heat_axis.set_xticks(range(len(plot.NODES)), [MODEL_LABELS[node] for node in plot.NODES], rotation=48, ha="right")
    heat_axis.set_yticks(range(len(plot.NODES)), [MODEL_LABELS[node] for node in plot.NODES])
    heat_axis.set_xlabel("Receiver model")
    heat_axis.set_ylabel("Source model")
    heat_axis.set_title(
        "B  Zero-shot weight-variant reuse\nGray cells were not measured",
        loc="left", fontsize=12, fontweight="bold",
    )
    for row_index in range(len(plot.NODES)):
        for column_index in range(len(plot.NODES)):
            value = values[row_index, column_index]
            if math.isnan(value):
                continue
            heat_axis.text(
                column_index, row_index, f"{value:.0f}", ha="center", va="center",
                fontsize=7, color="white" if value < 58 else "black",
            )
    color_bar = figure.colorbar(image, ax=heat_axis, fraction=0.047, pad=0.04)
    color_bar.set_label("Equal-task macro accuracy (%)")

    cohort = summary["cohort"]
    figure.suptitle(
        "Dense latent KV translation across the Qwen3 model ladder",
        fontsize=17, fontweight="bold", y=0.985,
    )
    subtitle = (
        f"{str(cohort['study_type']).upper()} • phase I/II budget "
        f"{cohort['phase1_steps']}/{cohort['phase2_steps']} steps • "
        f"{question_count} held-out questions across {task_count} MC tasks • "
        f"coverage {coverage['trained_observed']}/10 trained, "
        f"{coverage['variant_observed']}/34 zero-shot variant cells"
    )
    figure.text(0.5, 0.945, subtitle, ha="center", va="center", fontsize=10.5)
    figure.text(
        0.5, 0.012,
        "Common same-chat-wire comparison isolates checkpoint-weight changes; Base models are not evaluated with a native Base prompt. "
        f"Prompt: {cohort['prompt_protocol']} • Metric: {cohort['metric_protocol']}",
        ha="center", va="bottom", fontsize=8.5, color="#444444",
    )
    figure.subplots_adjust(left=0.06, right=0.96, bottom=0.21, top=0.89, wspace=0.30)
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def _atomic_figure(
    destination: Path,
    summary: Mapping[str, Any],
    arm_records: Sequence[Mapping[str, Any]],
    *,
    question_count: int,
    task_count: int,
    coverage: Mapping[str, int],
) -> None:
    with tempfile.NamedTemporaryFile(
        suffix=destination.suffix, prefix=f".{destination.stem}.",
        dir=destination.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        _render(
            temporary, summary, arm_records, question_count=question_count,
            task_count=task_count, coverage=coverage,
        )
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def build_overview(
    paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    cohort_slug: str | None = None,
    iterations: int = 2000,
) -> dict[str, Any]:
    rows = plot.load_rows(paths)
    cohorts = plot.split_cohorts(rows)
    if cohort_slug is None:
        if len(cohorts) != 1:
            available = ", ".join(sorted(cohort.slug for cohort in cohorts))
            raise ValueError(f"multiple cohorts present; select --cohort from: {available}")
        cohort, selected = next(iter(cohorts.items()))
    else:
        matched = [(cohort, values) for cohort, values in cohorts.items() if cohort.slug == cohort_slug]
        if len(matched) != 1:
            raise ValueError(f"cohort slug not found or ambiguous: {cohort_slug}")
        cohort, selected = matched[0]
    summary = plot.summarize_cohort(selected, iterations=iterations)
    summary["coverage"] = plot.completion_coverage(summary, evaluation_edges())
    arms = _arm_records(selected, iterations=iterations)
    tasks = _task_records(selected)
    trained_observed = sum(
        cell["regime"] == "trained_pair" for cell in summary["cells"]
    )
    variant_observed = sum(
        cell["regime"] == "zero_shot_weight_variant" for cell in summary["cells"]
    )
    coverage = {
        "trained_observed": trained_observed,
        "trained_planned": 10,
        "variant_observed": variant_observed,
        "variant_planned": 34,
        "all_observed": summary["coverage"]["observed"],
        "all_planned": summary["coverage"]["planned"],
    }
    native_rows = [row for row in selected if row["mode"] == "native"]
    question_count = len({(str(row["task"]), str(row["id"])) for row in native_rows})
    task_count = len({str(row["task"]) for row in native_rows})
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_csv(output / "overview-edges.csv", arms)
    _atomic_csv(output / "overview-per-task.csv", tasks)
    for extension in ("png", "svg"):
        _atomic_figure(
            output / f"overview.{extension}", summary, arms,
            question_count=question_count, task_count=task_count, coverage=coverage,
        )
    result = {
        "schema": "dense-ladder-overview.v1",
        "cohort": cohort.as_dict(),
        "coverage": coverage,
        "questions": question_count,
        "tasks": task_count,
        "artifacts": [
            "overview.png", "overview.svg", "overview-edges.csv", "overview-per-task.csv"
        ],
    }
    _atomic_json(output / "overview.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cohort")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args(argv)
    result = build_overview(
        args.inputs, args.output_dir, cohort_slug=args.cohort,
        iterations=args.bootstrap_iterations,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
