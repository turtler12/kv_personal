#!/usr/bin/env python3
"""Materialize, validate, stage, and summarize the Q25 drift-mitigation campaign."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core import (DEFAULT_BASE, MIN_TRANSFER_CONTEXT_TOKENS, atomic_json, materialize,
                  read_metrics, route_request, select_refresh, select_runs, summarize_metrics,
                  validate_materialized)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    make = sub.add_parser("materialize", help="write deterministic run configs and policy")
    make.add_argument("--base", type=Path, default=DEFAULT_BASE)
    make.add_argument("--output-dir", type=Path, default=HERE / "generated")
    make.add_argument("--onpolicy-frac", type=float, default=0.25)

    validate = sub.add_parser("validate", help="verify frozen-base provenance and generated content")
    validate.add_argument("--base", type=Path, default=DEFAULT_BASE)
    validate.add_argument("--output-dir", type=Path, default=HERE / "generated")

    select = sub.add_parser("select", help="select deterministic smoke or gated promotion runs")
    select.add_argument("--stage", choices=("smoke", "promote"), required=True)
    select.add_argument("--metrics", type=Path, help="required for meaningful promotion selection")
    select.add_argument("--output", type=Path)

    summary = sub.add_parser("summarize", help="aggregate candidate metrics and apply promotion gates")
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument("--output", type=Path)

    refresh = sub.add_parser("refresh", help="select the adaptive native refresh window")
    refresh.add_argument("--tier", choices=("low", "medium", "high"))
    refresh.add_argument("--drift-score", type=float)
    refresh.add_argument("--attention-divergence", type=float)
    refresh.add_argument("--hidden-divergence", type=float)
    refresh.add_argument("--disabled", action="store_true", help="preserve frozen baseline behavior")

    route = sub.add_parser("route", help="route one request to transfer or native decode")
    route.add_argument("--context-tokens", type=int, required=True)
    route.add_argument("--no-reusable-context", action="store_true",
                       help="the request has no context prefix that can be prefilled once and reused")
    route.add_argument("--min-context-tokens", type=int, default=MIN_TRANSFER_CONTEXT_TOKENS)
    route.add_argument("--tier", choices=("low", "medium", "high"), default="high")
    return root


def emit(value: object, output: Path | None = None) -> None:
    if output:
        atomic_json(output, value)
    else:
        print(json.dumps(value, indent=2, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "materialize":
        emit(materialize(args.base, args.output_dir, args.onpolicy_frac))
        return 0
    if args.command == "validate":
        errors = validate_materialized(args.base, args.output_dir)
        emit({"valid": not errors, "errors": errors})
        return 1 if errors else 0
    if args.command == "select":
        metrics = read_metrics(args.metrics) if args.metrics else []
        emit({"stage": args.stage, "runs": select_runs(args.stage, metrics)}, args.output)
        return 0
    if args.command == "summarize":
        emit(summarize_metrics(read_metrics(args.input)), args.output)
        return 0
    if args.command == "route":
        emit(route_request(context_tokens=args.context_tokens,
                           reusable_context=not args.no_reusable_context,
                           tier=args.tier, min_context_tokens=args.min_context_tokens))
        return 0
    signals = None
    values = (args.drift_score, args.attention_divergence, args.hidden_divergence)
    if any(value is not None for value in values):
        if not all(value is not None for value in values):
            raise SystemExit("all three risk signals must be supplied together")
        signals = {"drift_score": values[0], "attention_divergence": values[1],
                   "hidden_divergence": values[2]}
    emit(select_refresh(signals, tier=args.tier, enabled=not args.disabled))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
