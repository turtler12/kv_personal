#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TASKS = ("humaneval", "mbpp", "bcb")
LABELS = {"humaneval": "HumanEval", "mbpp": "MBPP", "bcb": "BigCodeBench"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def raw_summary(path: Path) -> dict[str, dict[str, int]]:
    counts: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    for row in read_jsonl(path):
        if row.get("type") != "result":
            continue
        task = str(row.get("task"))
        counts[task] += 1
        if row.get("error"):
            errors[task] += 1
    return {task: {"rows": counts[task], "endpoint_errors": errors[task]} for task in TASKS}


def score_summary(*paths: Path) -> dict[str, dict[str, float | int | None]]:
    scores: defaultdict[str, list[float]] = defaultdict(list)
    for path in paths:
        for row in read_jsonl(path):
            task = str(row.get("task"))
            if task in TASKS and row.get("score") is not None:
                scores[task].append(float(row["score"]))
    return {
        task: {
            "scored": len(scores[task]),
            "accuracy": (sum(scores[task]) / len(scores[task])) if scores[task] else None,
        }
        for task in TASKS
    }


def terminal_summary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    stats = payload.get("stats") or {}
    evals = stats.get("evals") or {}
    evaluation = next(iter(evals.values()), {})
    metrics = evaluation.get("metrics") or []
    return {
        "official_unique_tasks": int(payload.get("n_total_trials") or 0),
        "completed": int(stats.get("n_completed_trials") or 0),
        "errors": int(stats.get("n_errored_trials") or 0),
        "pass_rate": metrics[0].get("mean") if metrics else None,
        "early_stop_floor": 0.20,
        "early_stopped": int(stats.get("n_completed_trials") or 0) >= 10
        and metrics
        and float(metrics[0].get("mean") or 0) < 0.20,
    }


def build(root: Path) -> dict[str, Any]:
    results = root / "results"
    native = {
        "label": "Native small Qwen3.5-4B",
        "raw": raw_summary(results / "native-small-n100.jsonl"),
        "scores": score_summary(
            results / "native-small-scores.jsonl", results / "native-small-bcb-scores.jsonl"
        ),
        "terminal_bench": terminal_summary(results / "terminal-native-partial.json"),
    }
    mapped = {
        "label": "Mapped Qwen3.5-4B KV to Qwen3.8-27B",
        "raw": raw_summary(results / "mapped-generic-repair1-n100.jsonl"),
        "scores": score_summary(results / "mapped-scores.jsonl", results / "mapped-bcb-scores.jsonl"),
        "terminal_bench": terminal_summary(results / "terminal-mapped-partial.json"),
    }
    return {
        "campaign": "qwen27_terminal_coding_20261113",
        "coding_target_per_task": 100,
        "terminal_bench_population": 89,
        "arms": {"native_small": native, "mapped_27b": mapped},
        "notes": [
            "Coding accuracy is from canonical execution scorers, not generation-time summaries.",
            "Endpoint and harness failures are reported separately from model-quality failures.",
            "Terminal-Bench arms stop after at least 10 scored trials when pass rate remains below 20%.",
        ],
    }


def percent(value: float | None) -> str:
    return "pending" if value is None else f"{100 * value:.1f}%"


def markdown(data: dict[str, Any]) -> str:
    arms = data["arms"]
    lines = [
        "# Native-small vs mapped-27B coding benchmarks",
        "",
        "## Canonical coding results",
        "",
        "| Benchmark | Native small | Mapped 27B path | Native N | Mapped N |",
        "|---|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        native = arms["native_small"]["scores"][task]
        mapped = arms["mapped_27b"]["scores"][task]
        lines.append(
            f"| {LABELS[task]} | {percent(native['accuracy'])} | {percent(mapped['accuracy'])} | "
            f"{native['scored']} | {mapped['scored']} |"
        )
    lines += ["", "## Terminal-Bench 2.0", "", "| Arm | Scored | Pass rate | Infra errors | Status |", "|---|---:|---:|---:|---|"]
    for key in ("native_small", "mapped_27b"):
        arm = arms[key]
        tb = arm["terminal_bench"]
        if tb is None:
            lines.append(f"| {arm['label']} | 0 | pending | 0 | active/pending |")
        else:
            status = "early-stopped below frozen 20% floor" if tb["early_stopped"] else "completed/active"
            lines.append(
                f"| {arm['label']} | {tb['completed']} | {percent(tb['pass_rate'])} | {tb['errors']} | {status} |"
            )
    lines += [
        "",
        "Terminal-Bench 2.0 contains 89 unique tasks. The planned 100-trial result was 89 unique tasks plus 11 matched repeats, but the frozen quality rule permits early stopping after 10 scored trials below 20%.",
        "",
        "## Data-quality checks",
        "",
    ]
    for key in ("native_small", "mapped_27b"):
        arm = arms[key]
        for task in TASKS:
            raw = arm["raw"][task]
            lines.append(
                f"- {arm['label']} {LABELS[task]}: {raw['rows']} generated rows, "
                f"{raw['endpoint_errors']} endpoint errors, {arm['scores'][task]['scored']} canonically scored."
            )
    lines += ["", "## Interpretation", "", *[f"- {note}" for note in data["notes"]], ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data = build(args.root)
    (args.root / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.root / "RESULTS.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
