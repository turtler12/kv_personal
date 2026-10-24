#!/usr/bin/env python3
"""Build hidden-state diagnostics from frozen cases, results, and NPZ captures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from diagnostics import DiagnosticConfig, analyze_records, load_capture_npz, plot_report, write_artifacts


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_captures(path: Path) -> dict[str, dict[str, dict]]:
    captures: dict[str, dict[str, dict]] = {}
    for item in sorted(path.glob("*.npz")):
        record = load_capture_npz(item)
        metadata = record["metadata"]
        case_id, arm = str(metadata["case_id"]), str(metadata["capture_arm"])
        if arm not in {"mapped", "native"}:
            raise ValueError(f"{item}: capture_arm must be mapped or native")
        if arm in captures.setdefault(case_id, {}):
            raise ValueError(f"duplicate {case_id}/{arm} capture")
        captures[case_id][arm] = record
    return captures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, nargs="+")
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-layers", type=int)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--spectrum-rank", type=int, default=16)
    parser.add_argument("--context-bins", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = DiagnosticConfig(seed=args.seed, max_cases=args.max_cases, max_tokens=args.max_tokens,
                           max_layers=args.max_layers, sink_tokens=args.sink_tokens,
                           spectrum_rank=args.spectrum_rank, context_bins=args.context_bins)
    cases = read_jsonl(args.cases)
    rows = [row for path in args.results for row in read_jsonl(path)]
    report = analyze_records(cases, rows, load_captures(args.captures), cfg)
    write_artifacts(report, args.output_dir)
    plot_report(report, args.output_dir / "diagnostics.png")
    print(json.dumps({"cases": len(report["cases"]), "output_dir": str(args.output_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()
