#!/usr/bin/env python3
"""Summarize the four-arm domain-ablation pilot from collected local artifacts.

The report is descriptive and development-only.  It tolerates missing and
partially collected runs, and never reads a remote host.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


ARMS = ("G", "D", "C", "M")
HOSTS = ("experiments", "lily")
RUN_NAME = "pilot-v1-{arm}-20261006"
SCHEMA = "onetriangle.domain-ablation-pilot-summary.v1"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.is_file():
        return rows, errors
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"{path}:{line_number}: {error}")
            continue
        if not isinstance(value, dict):
            errors.append(f"{path}:{line_number}: expected object")
            continue
        rows.append(value)
    return rows, errors


def optional_json(path: Path, errors: list[str]) -> Any | None:
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"{path}: {error}")
        return None


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def weighted_mean(pairs: Iterable[tuple[float | None, int]]) -> float | None:
    total = 0.0
    weight = 0
    for value, count in pairs:
        if value is None or count <= 0:
            continue
        total += value * count
        weight += count
    return total / weight if weight else None


def domain_metrics(evaluation: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in evaluation.get("rows", []):
        if isinstance(row, Mapping) and isinstance(row.get("domain"), str):
            buckets[str(row["domain"])].append(row)
    result: dict[str, dict[str, Any]] = {}
    for domain, rows in sorted(buckets.items()):
        supervised = [
            int(row.get("supervised_tokens", 0))
            if isinstance(row.get("supervised_tokens"), int)
            else 0
            for row in rows
        ]
        windows = [
            row.get("continuation_windows", {}).get("all", {})
            if isinstance(row.get("continuation_windows"), Mapping)
            else {}
            for row in rows
        ]
        mapped_nll = weighted_mean(
            (
                finite_number(window.get("mapped_nll")),
                int(window.get("tokens", 0))
                if isinstance(window.get("tokens"), int)
                else 0,
            )
            for window in windows
        )
        native_nll = weighted_mean(
            (
                finite_number(window.get("native_nll")),
                int(window.get("tokens", 0))
                if isinstance(window.get("tokens"), int)
                else 0,
            )
            for window in windows
        )
        result[domain] = {
            "records": len(rows),
            "supervised_tokens": sum(supervised),
            "teacher_kl": weighted_mean(
                (finite_number(row.get("teacher_kl")), count)
                for row, count in zip(rows, supervised, strict=True)
            ),
            "mapped_nll": mapped_nll,
            "native_nll": native_nll,
            "mapped_minus_native_nll": (
                mapped_nll - native_nll
                if mapped_nll is not None and native_nll is not None
                else None
            ),
        }
    return result


def evaluation_summary(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    window = evaluation.get("continuation_windows", {}).get("all", {})
    if not isinstance(window, Mapping):
        window = {}
    mapped_nll = finite_number(window.get("mapped_nll"))
    native_nll = finite_number(window.get("native_nll"))
    return {
        "step": int(evaluation["step"]),
        "records": int(evaluation.get("records", 0)),
        "supervised_tokens": int(evaluation.get("supervised_tokens", 0)),
        "teacher_kl": finite_number(evaluation.get("token_weighted_teacher_kl")),
        "mapped_nll": mapped_nll,
        "native_nll": native_nll,
        "mapped_minus_native_nll": (
            mapped_nll - native_nll
            if mapped_nll is not None and native_nll is not None
            else None
        ),
        "objective_loss": finite_number(evaluation.get("token_weighted_loss")),
        "by_domain": domain_metrics(evaluation),
    }


def training_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    steps = [int(row["step"]) for row in rows if isinstance(row.get("step"), int)]

    def series(name: str) -> list[float]:
        return [value for row in rows if (value := finite_number(row.get(name))) is not None]

    losses = series("loss")
    kls = series("teacher_kl")
    gradients = series("gradient_norm_before_clip")
    return {
        "rows": len(rows),
        "first_step": min(steps) if steps else None,
        "last_step": max(steps) if steps else None,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "teacher_kl_first": kls[0] if kls else None,
        "teacher_kl_last": kls[-1] if kls else None,
        "gradient_norm_max": max(gradients) if gradients else None,
    }


def find_run(collected: Path, arm: str) -> tuple[str | None, Path | None]:
    candidates = [
        (host, collected / host / "runs" / RUN_NAME.format(arm=arm))
        for host in HOSTS
    ]
    existing = [(host, path) for host, path in candidates if path.is_dir()]
    if not existing:
        return None, None
    existing.sort(
        key=lambda item: sum(
            (item[1] / name).is_file()
            for name in ("dev-evaluations.json", "training-metrics.jsonl", "DONE.json")
        ),
        reverse=True,
    )
    return existing[0]


def summarize_run(collected: Path, arm: str) -> dict[str, Any]:
    host, path = find_run(collected, arm)
    if path is None:
        return {
            "arm": arm,
            "host": None,
            "state": "missing",
            "path": None,
            "done": None,
            "training": training_summary([]),
            "evaluations": [],
            "selection": None,
            "errors": [],
        }
    errors: list[str] = []
    done = optional_json(path / "DONE.json", errors)
    evaluations_raw = optional_json(path / "dev-evaluations.json", errors)
    if evaluations_raw is None:
        evaluations_raw = []
    if not isinstance(evaluations_raw, list):
        errors.append(f"{path / 'dev-evaluations.json'}: expected list")
        evaluations_raw = []
    evaluations = []
    seen_steps = set()
    for value in evaluations_raw:
        if not isinstance(value, Mapping) or not isinstance(value.get("step"), int):
            errors.append(f"{path / 'dev-evaluations.json'}: invalid evaluation entry")
            continue
        if int(value["step"]) in seen_steps:
            errors.append(f"{path / 'dev-evaluations.json'}: duplicate step {value['step']}")
            continue
        seen_steps.add(int(value["step"]))
        evaluations.append(evaluation_summary(value))
    evaluations.sort(key=lambda item: item["step"])
    train_rows, train_errors = read_jsonl(path / "training-metrics.jsonl")
    errors.extend(train_errors)
    observed_best = min(
        (
            (item["objective_loss"], item["step"])
            for item in evaluations
            if item["objective_loss"] is not None
        ),
        default=(None, None),
    )
    final_step = evaluations[-1]["step"] if evaluations else None
    best_step = (
        int(done["best_step"])
        if isinstance(done, Mapping) and isinstance(done.get("best_step"), int)
        else observed_best[1]
    )
    for item in evaluations:
        labels = []
        if item["step"] == 0:
            labels.append("untrained")
        if item["step"] == best_step:
            labels.append("selected_best" if done else "observed_best_so_far")
        if item["step"] == final_step:
            labels.append("final" if done else "latest_observed")
        item["checkpoint_labels"] = labels
    return {
        "arm": arm,
        "host": host,
        "state": "complete" if isinstance(done, Mapping) and done.get("status") == "complete" else "partial",
        "path": str(path),
        "done": done,
        "training": training_summary(train_rows),
        "evaluations": evaluations,
        "selection": {
            "best_step": best_step,
            "final_observed_step": final_step,
            "best_is_untrained": best_step == 0 if best_step is not None else None,
            "source": "DONE.json" if done else "minimum observed development objective so far",
        },
        "errors": errors,
    }


def arm_from_argv(argv: Any) -> str | None:
    if not isinstance(argv, list):
        return None
    wire = " ".join(str(value) for value in argv)
    match = re.search(r"pilot-v1-([GDCM])(?:-20261006)?(?:\b|/)", wire)
    return match.group(1) if match else None


def stage_from_argv(argv: Any) -> str | None:
    if not isinstance(argv, list):
        return None
    return next(
        (
            str(value)
            for value in argv
            if str(value) in {"capture", "train", "smoke", "evaluate"}
        ),
        None,
    )


def collect_timings(collected: Path) -> list[dict[str, Any]]:
    timings = []
    for host in HOSTS:
        directory = collected / host / "jobs" / "pilot-screen-v1"
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.exit.json")):
            try:
                receipt = read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            started = finite_number(receipt.get("started_unix"))
            finished = finite_number(receipt.get("finished_unix"))
            timings.append(
                {
                    "host": host,
                    "index": receipt.get("index"),
                    "arm": arm_from_argv(receipt.get("argv")),
                    "stage": stage_from_argv(receipt.get("argv")),
                    "exit_code": receipt.get("exit_code"),
                    "timed_out": receipt.get("timed_out"),
                    "started_unix": started,
                    "finished_unix": finished,
                    "wall_seconds": finished - started if started is not None and finished is not None else None,
                    "argv": receipt.get("argv"),
                    "receipt": str(path),
                }
            )
    return timings


def build_summary(collected: Path) -> dict[str, Any]:
    runs = [summarize_run(collected, arm) for arm in ARMS]
    return {
        "schema": SCHEMA,
        "scope": "development-only held-out continuation diagnostics",
        "complete": all(run["state"] == "complete" for run in runs),
        "runs": runs,
        "command_timings": collect_timings(collected),
        "interpretation_limits": [
            "All reported quality metrics are from the shared development set; sealed test data is not summarized.",
            "The selected-best step is chosen on this same development set and is not an unbiased estimate of generalization.",
            "This pilot uses one seed and reports descriptive values without confidence intervals or significance claims.",
            "Teacher KL and continuation NLL are cache-transfer diagnostics, not end-task quality or product-value measurements.",
            "Raw NLL differs with intrinsic domain difficulty; compare mapped NLL with its paired native-target NLL and gap before comparing domains.",
            "Per-domain rows share model checkpoints and corpus construction choices; treat them as descriptive slices, not independent experiments.",
            "Command wall times include the complete queued command and host conditions; they are operational durations, not isolated training throughput benchmarks.",
        ],
    }


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value)


def markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# KV mapper domain-ablation pilot",
        "",
        "Development-only descriptive diagnostics. Lower teacher KL and mapped NLL are better within this fixed protocol.",
        "",
        "## Run status",
        "",
        "| Arm | Host | State | Logged updates | Last train step | Best dev step | Final observed step |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in summary["runs"]:
        lines.append(
            "| {arm} | {host} | {state} | {rows} | {last} | {best} | {final} |".format(
                arm=run["arm"],
                host=run["host"] or "—",
                state=run["state"],
                rows=run["training"]["rows"],
                last=fmt(run["training"]["last_step"]),
                best=fmt((run.get("selection") or {}).get("best_step")),
                final=fmt((run.get("selection") or {}).get("final_observed_step")),
            )
        )
    lines.extend(
        [
            "",
            "## Development continuation metrics by domain and step",
            "",
            "| Arm | Step | Checkpoint | Eval domain | Records | Teacher KL | Mapped NLL | Native NLL | NLL gap |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    metric_rows = 0
    for run in summary["runs"]:
        for evaluation in run["evaluations"]:
            labels = ", ".join(evaluation.get("checkpoint_labels", [])) or "intermediate"
            for domain, values in evaluation["by_domain"].items():
                metric_rows += 1
                lines.append(
                    f"| {run['arm']} | {evaluation['step']} | {labels} | {domain} | "
                    f"{values['records']} | {fmt(values['teacher_kl'])} | "
                    f"{fmt(values['mapped_nll'])} | {fmt(values['native_nll'])} | "
                    f"{fmt(values['mapped_minus_native_nll'])} |"
                )
    if not metric_rows:
        lines.append("| — | — | no development evaluations collected yet | — | — | — | — | — | — |")
    lines.extend(["", "## Collected command timings", ""])
    if summary["command_timings"]:
        lines.extend(
            [
                "| Host | Queue index | Arm | Stage | Exit | Timed out | Wall seconds |",
                "| --- | ---: | --- | --- | ---: | --- | ---: |",
            ]
        )
        for timing in summary["command_timings"]:
            lines.append(
                f"| {timing['host']} | {fmt(timing['index'])} | {timing['arm'] or '—'} | "
                f"{timing['stage'] or '—'} | "
                f"{fmt(timing['exit_code'])} | {fmt(timing['timed_out'])} | {fmt(timing['wall_seconds'])} |"
            )
    else:
        lines.append("No completed `pilot-screen-v1` command receipts have been collected yet.")
    lines.extend(["", "## Interpretation limits", ""])
    lines.extend(f"- {item}" for item in summary["interpretation_limits"])
    errors = [
        error
        for run in summary["runs"]
        for error in run.get("errors", [])
    ]
    if errors:
        lines.extend(["", "## Collection warnings", ""])
        lines.extend(f"- {error}" for error in errors)
    return "\n".join(lines) + "\n"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collected", type=Path, default=script_dir / "collected")
    parser.add_argument("--json-output", type=Path, default=script_dir / "pilot-summary.json")
    parser.add_argument("--markdown-output", type=Path, default=script_dir / "PILOT-SUMMARY.md")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = build_summary(args.collected)
    atomic_write(args.json_output, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    atomic_write(args.markdown_output, markdown(summary))
    print(json.dumps({
        "complete": summary["complete"],
        "json": str(args.json_output),
        "markdown": str(args.markdown_output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
