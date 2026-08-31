#!/usr/bin/env python3
"""Prepare and select repair-32 schedules using target NLL on selection data."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

CANDIDATES = (
    "min8-max32",
    "min4-max32",
    "min2-max32",
    "min4-max16",
    "min2-max16",
    "min4-max24",
)
BASELINE = "min8-max32"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(directory: Path, output: Path) -> None:
    payloads = {
        name: json.loads((directory / f"{name}.json").read_text())
        for name in CANDIDATES
    }
    template = dict(payloads[BASELINE])
    combined = []
    for candidate_index, name in enumerate(CANDIDATES):
        rows = payloads[name]["results"]
        if len(rows) != 8 or sorted(int(row["prompt_index"]) for row in rows) != list(range(8)):
            raise ValueError(f"{name} must contain exactly eight selection prompts")
        for row in rows:
            copied = dict(row)
            copied["repetition"] = candidate_index
            copied["schedule_candidate"] = name
            combined.append(copied)
    template["results"] = combined
    template["repetitions"] = len(CANDIDATES)
    template["schedule_candidate_by_repetition"] = {
        str(index): name for index, name in enumerate(CANDIDATES)
    }
    template["selection_only"] = True
    output.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "rows": len(combined)}))


def select(directory: Path, nll_path: Path, output: Path) -> None:
    speed = json.loads((directory / "summary.json").read_text())
    nll = json.loads(nll_path.read_text())
    by_candidate: dict[str, list[float]] = {name: [] for name in CANDIDATES}
    for row in nll["rows"]:
        index = int(row["repetition"])
        by_candidate[CANDIDATES[index]].append(float(row["target_nll"]))
    if any(len(values) != 8 for values in by_candidate.values()):
        raise ValueError("target-NLL artifact must cover every candidate and prompt")
    speed_by_name = {row["name"]: row for row in speed["results"]}
    baseline = by_candidate[BASELINE]
    rows = []
    for name in CANDIDATES:
        values = by_candidate[name]
        deltas = [value - reference for value, reference in zip(values, baseline)]
        source = speed_by_name[name]
        rows.append(
            {
                "name": name,
                "minimum_proposal_length": source["minimum_proposal_length"],
                "maximum_proposal_length": source["maximum_proposal_length"],
                "mean_target_nll": statistics.fmean(values),
                "mean_target_nll_delta_vs_baseline": statistics.fmean(deltas),
                "non_worse_target_nll_point_estimate": statistics.fmean(deltas) <= 0,
                "median_total_latency_ms": source["median_total_latency_ms"],
                "median_effective_tps": source["median_effective_tps"],
                "mapped_verifier_acceptance": source["mapped_verifier_acceptance"],
                "exact_token_arrays_vs_baseline": source["exact_token_arrays_vs_baseline"],
            }
        )
    eligible = [row for row in rows if row["non_worse_target_nll_point_estimate"]]
    selected = min(eligible, key=lambda row: row["median_total_latency_ms"])
    result = {
        "format": "qwen3-4b-to-32b-repair32-quality-aware-schedule-selection-v1",
        "status": "complete",
        "selection_data": "Previously opened eight-prompt policy-selection split; not confirmation evidence.",
        "selection_rule": "Among schedules with target-NLL point estimate no worse than adaptive 8→32, select the lowest median total latency. Confirm the selected policy on disjoint prompts.",
        "baseline": BASELINE,
        "selected_candidate": selected["name"],
        "selected": selected,
        "results": rows,
        "artifacts": {
            "speed_summary": {
                "path": str(directory / "summary.json"),
                "sha256": sha256(directory / "summary.json"),
            },
            "target_nll": {"path": str(nll_path), "sha256": sha256(nll_path)},
        },
        "limitations": [
            "This is a one-run, eight-prompt policy-selection screen.",
            "The NLL eligibility test uses a point estimate rather than an independent confidence gate.",
            "Changing proposal schedules can change approximate mapped-verifier output; final confirmation is required.",
        ],
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "selected": selected["name"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "select"))
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--nll", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.directory, args.output)
    else:
        if args.nll is None:
            parser.error("--nll is required in select mode")
        select(args.directory, args.nll, args.output)


if __name__ == "__main__":
    main()
