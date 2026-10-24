#!/usr/bin/env python3
"""CPU-only CLI for the controlled Qwen2.5 context-quality suite."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("q25_context_quality_core", HERE / "core.py")
assert _SPEC and _SPEC.loader
core = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(core)


def _tokenizer(model: str) -> Any:
    from kvt.registry import load_tokenizer
    return load_tokenizer(model)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    official = sub.add_parser("prepare-official", help="import pinned official RULER JSONL cells")
    official.add_argument("--input", action="append", type=Path, required=True)
    official.add_argument("--task", action="append", required=True)
    official.add_argument("--length", action="append", type=int, required=True)
    official.add_argument("--output", type=Path, required=True)

    synthetic = sub.add_parser("prepare-synthetic", help="build explicitly synthetic needle extensions")
    synthetic.add_argument("--corpus", type=Path, required=True)
    synthetic.add_argument("--output", type=Path, required=True)
    synthetic.add_argument("--model", default="q25-3B")
    synthetic.add_argument("--lengths", nargs="+", type=int, default=list(core.LENGTHS))
    synthetic.add_argument("--cases-per-length", type=int, default=20)
    synthetic.add_argument("--seed", type=int, default=25072)

    plan = sub.add_parser("plan", help="write stable case-level shards and shard case files")
    plan.add_argument("--cases", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--shard-dir", type=Path, required=True)
    plan.add_argument("--shards", type=int, required=True)

    score = sub.add_parser("score", help="score q25-full runner JSONL and compute paired bootstrap CIs")
    score.add_argument("--cases", type=Path, required=True)
    score.add_argument("--results", type=Path, nargs="+", required=True)
    score.add_argument("--scored", type=Path, required=True)
    score.add_argument("--analysis", type=Path, required=True)
    score.add_argument("--paper", type=Path, required=True)
    score.add_argument("--bootstrap-samples", type=int, default=10000)
    score.add_argument("--seed", type=int, default=25072)
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == "prepare-official":
        if not (len(args.input) == len(args.task) == len(args.length)):
            raise ValueError("--input, --task, and --length counts must match")
        cases = []
        for path, task, length in zip(args.input, args.task, args.length, strict=True):
            source_rows = core.read_jsonl(path, include_source_lines=True)
            cases.extend(core.prepare_official_rows(source_rows, task=task, context_length=length,
                                                    source=str(path)))
        core.validate_case_matrix(cases)
        core.write_jsonl(args.output, cases)
        return 0
    if args.command == "prepare-synthetic":
        cases = core.synthetic_needle_cases(args.corpus.read_text(), _tokenizer(args.model), lengths=args.lengths,
                                            cases_per_length=args.cases_per_length, seed=args.seed)
        core.validate_case_matrix(cases)
        core.write_jsonl(args.output, cases)
        return 0
    if args.command == "plan":
        cases = core.read_jsonl(args.cases)
        value = core.make_plan(cases, shards=args.shards)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        for shard in range(args.shards):
            core.write_jsonl(args.shard_dir / f"cases.shard-{shard:03d}-of-{args.shards:03d}.jsonl",
                             core.shard_cases(cases, value, shard))
        return 0
    cases = core.read_jsonl(args.cases)
    results = [row for path in args.results for row in core.read_jsonl(path)]
    scored = core.score_results(cases, results)
    analysis = core.analyze(scored, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    core.write_jsonl(args.scored, scored)
    args.analysis.parent.mkdir(parents=True, exist_ok=True)
    args.analysis.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    args.paper.parent.mkdir(parents=True, exist_ok=True)
    args.paper.write_text(core.render_paper_markdown(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
