#!/usr/bin/env python3
"""Score and visualize Q25 full-benchmark campaign results.

This is an analysis-only, CPU script. It consumes one or more canonical case
JSONLs and one or more result JSONLs produced by ``runner.py`` and writes a JSON
report, tidy CSV, and publication-style PNG.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ARMS = ("native-3b", "native-7b", "transfer-3b-72b", "native-72b")
TRANSFER = "transfer-3b-72b"
BASELINES = ("native-3b", "native-7b")
DEFAULT_SEED = 20261024
DEFAULT_RESAMPLES = 20_000


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def _load_sibling(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_cases(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            case_id = row.get("id") or row.get("case_id") or row.get("exact_id")
            if not isinstance(case_id, str) or not case_id:
                raise ValueError(f"{path}: case lacks a non-empty id")
            if case_id in cases and cases[case_id] != row:
                raise ValueError(f"conflicting canonical case id {case_id!r}")
            cases[case_id] = row
    if not cases:
        raise ValueError("no canonical cases loaded")
    return cases


def load_results(paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        for row in read_jsonl(path):
            key = (str(row.get("case_id", "")), str(row.get("arm", "")))
            if not all(key):
                raise ValueError(f"{path}: result requires case_id and arm")
            if key in seen:
                raise ValueError(f"duplicate result pair {key}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("no result rows loaded")
    return rows


def output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if not isinstance(output, Mapping):
        return str(output or "")
    for key in ("text", "response", "generated_text", "completion", "answer"):
        value = output.get(key)
        if isinstance(value, str):
            return value
    nested = output.get("output")
    return output_text(nested) if nested is not None else ""


def _source(case: Mapping[str, Any]) -> Mapping[str, Any]:
    source = case.get("source")
    return source if isinstance(source, Mapping) else case


def _dataset(case: Mapping[str, Any], task: str) -> str:
    source = _source(case)
    return str(source.get("dataset", case.get("dataset", task))).lower()


def _expected_atoms(case: Mapping[str, Any]) -> list[str]:
    source = _source(case)
    source_expected = source.get("expected")
    if isinstance(source_expected, Mapping):
        source_expected = source_expected.get("expected_answer_atoms", source_expected.get("answer"))
    value = source.get(
        "expected_answer_atoms",
        case.get("expected_answer_atoms", source_expected if source_expected is not None else case.get("expected")),
    )
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [str(item) for item in value]
    return []


def score_result(row: Mapping[str, Any], case: Mapping[str, Any]) -> dict[str, Any]:
    task = str(row.get("task") or case.get("task") or _source(case).get("dataset") or "unknown")
    output = row.get("output", {})
    text = output_text(output)
    dataset = _dataset(case, task)

    if dataset in {"mrcr", "locomo"} or task.lower() in {"mrcr", "locomo"}:
        adapters = _load_sibling("q25_full_dataset_adapters_analysis", "dataset_adapters.py")
        details = dict(adapters.score_answer(text, _source(case)))
        return {"score": float(details["score"]), "metric": str(details.get("metric", "score")), "details": details}

    if task.lower().startswith("niah_") or "ruler" in task.lower():
        atoms = _expected_atoms(case)
        if atoms:
            from research.router.research.real_kv_transfer.ruler_recall import _score

            details = dict(_score(atoms, text))
            details["containment"] = float(details["official_ruler_containment_score"]) / 100.0
            return {"score": float(details["f1"]), "metric": "atom_exact_set_f1", "details": details}

    if task.lower() == "zebralogic" or dataset == "zebralogic":
        from kvt.reason import REASON_BENCHES, ReasonItem
        import kvt.reason_benches  # noqa: F401 - registers repository reason benchmarks

        bench = REASON_BENCHES["zebralogic"]
        source = _source(case)
        expected = source.get(
            "expected_answer",
            source.get("expected", source.get("answer", case.get("expected_answer", case.get("expected")))),
        )
        item = ReasonItem(
            id=str(case.get("id") or row.get("case_id")),
            context=str(source.get("context", case.get("prefix", ""))),
            question=str(source.get("query", source.get("question", case.get("probe", "")))),
            answer=str(expected),
            meta=dict(source.get("metadata", source.get("meta", {})) or {}),
        )
        extracted = bench.extract(text)
        correct = bool(bench.check(extracted, item))
        return {"score": float(correct), "metric": "reason_bench_correct", "details": {"extracted": extracted, "expected": item.answer, "correct": correct}}

    if not isinstance(output, Mapping) or "correct" not in output:
        raise ValueError(f"{row.get('case_id')}/{row.get('arm')}: standard MC output lacks output.correct")
    correct = output["correct"]
    if isinstance(correct, bool):
        score = float(correct)
    elif isinstance(correct, (int, float)) and math.isfinite(float(correct)):
        score = float(correct)
    else:
        raise ValueError(f"{row.get('case_id')}/{row.get('arm')}: invalid output.correct")
    return {"score": score, "metric": "correct", "details": {"correct": correct}}


@dataclass(frozen=True)
class Scored:
    case_id: str
    task: str
    arm: str
    score: float
    metric: str
    details: dict[str, Any]


def report_task(row: Mapping[str, Any], case: Mapping[str, Any]) -> str:
    raw_task = str(row.get("task") or case.get("task") or "unknown")
    dataset = _dataset(case, raw_task)
    if dataset in {"mrcr", "locomo"}:
        return dataset
    if raw_task.lower().startswith("niah_") or "ruler" in raw_task.lower():
        return "ruler"
    aliases = {
        "bamboo_paperqa_16k": "bamboo_paperqa",
        "longbench2_28k": "longbench_v2",
    }
    return aliases.get(raw_task.lower(), raw_task.lower())


def score_rows(results: Sequence[Mapping[str, Any]], cases: Mapping[str, Mapping[str, Any]]) -> list[Scored]:
    scored: list[Scored] = []
    for row in results:
        case_id = str(row["case_id"])
        if case_id not in cases:
            raise ValueError(f"result references missing canonical case {case_id!r}")
        case = cases[case_id]
        task = report_task(row, case)
        result = score_result(row, case)
        scored.append(Scored(case_id, task, str(row["arm"]), float(result["score"]), str(result["metric"]), dict(result["details"])))
    return scored


def aggregates(scored: Sequence[Scored]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in scored:
        groups[(row.task, row.arm)].append(row.score)
        groups[("__overall__", row.arm)].append(row.score)
    return [
        {"task": task, "arm": arm, "n": len(values), "mean_score": float(np.mean(values))}
        for (task, arm), values in sorted(groups.items())
    ]


def paired_bootstrap(scored: Sequence[Scored], *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    lookup = {(r.case_id, r.arm): r for r in scored}
    tasks = sorted({r.task for r in scored}) + ["__overall__"]
    out: list[dict[str, Any]] = []
    for task_index, task in enumerate(tasks):
        task_ids = sorted({r.case_id for r in scored if task == "__overall__" or r.task == task})
        for baseline_index, baseline in enumerate(BASELINES):
            transfer_ids = {case_id for case_id in task_ids if (case_id, TRANSFER) in lookup}
            baseline_ids = {case_id for case_id in task_ids if (case_id, baseline) in lookup}
            if not transfer_ids and not baseline_ids:
                continue
            if transfer_ids != baseline_ids:
                missing_transfer = sorted(baseline_ids - transfer_ids)
                missing_baseline = sorted(transfer_ids - baseline_ids)
                raise ValueError(
                    f"unpaired {task} contrast against {baseline}: "
                    f"missing transfer={missing_transfer}, missing baseline={missing_baseline}"
                )
            paired = sorted(transfer_ids)
            diffs = np.asarray([lookup[(case_id, TRANSFER)].score - lookup[(case_id, baseline)].score for case_id in paired], dtype=float)
            rng = np.random.default_rng(np.random.SeedSequence([seed, task_index, baseline_index]))
            boot = np.empty(resamples, dtype=float)
            chunk = 2_000
            for start in range(0, resamples, chunk):
                stop = min(start + chunk, resamples)
                indices = rng.integers(0, len(diffs), size=(stop - start, len(diffs)))
                boot[start:stop] = diffs[indices].mean(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975])
            out.append({
                "task": task, "contrast": f"{TRANSFER}-minus-{baseline}", "transfer_arm": TRANSFER,
                "baseline_arm": baseline, "n_pairs": len(paired), "delta": float(diffs.mean()),
                "ci95_low": float(low), "ci95_high": float(high), "resamples": resamples, "seed": seed,
            })
    return out


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, aggs: Sequence[Mapping[str, Any]], deltas: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["record_type", "task", "arm", "n", "mean_score", "contrast", "baseline_arm", "transfer_arm", "n_pairs", "delta", "ci95_low", "ci95_high", "resamples", "seed"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in aggs:
            writer.writerow({"record_type": "score", **row})
        for row in deltas:
            writer.writerow({"record_type": "delta", **row})


def plot_report(path: Path, aggs: Sequence[Mapping[str, Any]], deltas: Sequence[Mapping[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preferred = [
        "hellaswag", "piqa", "arc_challenge", "zebralogic", "quality", "contractnli",
        "bamboo_paperqa", "longhealth", "longbench_v2", "mrcr", "ruler", "locomo",
    ]
    observed = {str(r["task"]) for r in aggs if r["task"] != "__overall__"}
    tasks = [task for task in preferred if task in observed] + sorted(observed - set(preferred))
    score_map = {(str(r["task"]), str(r["arm"])): float(r["mean_score"]) for r in aggs}
    labels = {
        "native-3b": "3B native", "native-7b": "7B native",
        "transfer-3b-72b": "3B→72B transfer", "native-72b": "72B native",
    }
    colors = {"native-3b": "#9AA0A6", "native-7b": "#4C78A8", TRANSFER: "#E45756", "native-72b": "#202124"}
    markers = {"native-3b": "o", "native-7b": "^", TRANSFER: "D", "native-72b": "s"}
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, max(5.2, .43 * len(tasks) + 1.5)),
        gridspec_kw={"width_ratios": [1.08, 1], "wspace": .34},
    )
    y = np.arange(len(tasks))
    offsets = {"native-3b": -.18, "native-7b": -.06, TRANSFER: .06, "native-72b": .18}
    for arm in ARMS:
        values = np.asarray([score_map.get((task, arm), np.nan) for task in tasks])
        ax1.scatter(
            values, y + offsets[arm], s=30 if arm == TRANSFER else 24,
            marker=markers[arm], color=colors[arm], edgecolor="white", linewidth=.45,
            label=labels[arm], zorder=3,
        )
    ax1.set_yticks(y, [task.replace("_", " ") for task in tasks])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.01)
    ax1.set_xlabel("Benchmark score")
    ax1.set_title("A   Score by benchmark", loc="left", fontweight="bold", fontsize=10)
    ax1.grid(axis="x", color="#DADCE0", linewidth=.55, alpha=.75)
    ax1.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.01))

    delta_map = {(str(r["task"]), str(r["baseline_arm"])): r for r in deltas}
    for baseline, offset, marker, face in (
        ("native-3b", -.09, "o", colors[TRANSFER]),
        ("native-7b", .09, "o", "white"),
    ):
        rows = [delta_map.get((task, baseline)) for task in tasks]
        present = [(index, row) for index, row in enumerate(rows) if row is not None]
        if not present:
            continue
        yy = np.asarray([index + offset for index, _ in present])
        values = np.asarray([float(row["delta"]) for _, row in present])
        lows = np.asarray([float(row["ci95_low"]) for _, row in present])
        highs = np.asarray([float(row["ci95_high"]) for _, row in present])
        ax2.errorbar(
            values, yy, xerr=np.vstack([values - lows, highs - values]), fmt=marker,
            color=colors[TRANSFER], markerfacecolor=face, markeredgecolor=colors[TRANSFER],
            ecolor="#777777", elinewidth=.85, capsize=2.2, markersize=4.7,
            label=f"transfer − {labels[baseline]}", zorder=3,
        )
    ax2.axvline(0, color="#202124", linewidth=.8, linestyle="--")
    ax2.set_yticks(y, [""] * len(tasks))
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired score difference")
    ax2.set_title("B   Transfer gain (95% CI)", loc="left", fontweight="bold", fontsize=10)
    ax2.grid(axis="x", color="#DADCE0", linewidth=.55, alpha=.75)
    ax2.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.01))
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
        ax2.spines[spine].set_visible(False)
    ax1.spines["left"].set_color("#777777")
    ax1.spines["bottom"].set_color("#777777")
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color("#777777")
    fig.subplots_adjust(top=.84, bottom=.12, left=.17, right=.98)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def analyze(case_paths: Sequence[Path], result_paths: Sequence[Path], output_prefix: Path, *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    cases = load_cases(case_paths)
    scored = score_rows(load_results(result_paths), cases)
    aggs = aggregates(scored)
    deltas = paired_bootstrap(scored, resamples=resamples, seed=seed)
    payload = {
        "schema_version": "q25-full-analysis-v1", "case_files": [str(p) for p in case_paths],
        "result_files": [str(p) for p in result_paths], "bootstrap": {"resamples": resamples, "seed": seed, "confidence": 0.95, "method": "paired percentile"},
        "aggregates": aggs, "deltas": deltas,
        "scored_rows": [{"case_id": r.case_id, "task": r.task, "arm": r.arm, "score": r.score, "metric": r.metric, "details": r.details} for r in scored],
    }
    write_json(output_prefix.with_suffix(".json"), payload)
    write_csv(output_prefix.with_suffix(".csv"), aggs, deltas)
    plot_report(output_prefix.with_suffix(".png"), aggs, deltas)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, action="append", required=True, help="campaign result JSONL; repeatable")
    parser.add_argument("--cases", type=Path, action="append", required=True, help="canonical case JSONL; repeatable")
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    analyze(args.cases, args.results, args.output_prefix, resamples=args.resamples, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
