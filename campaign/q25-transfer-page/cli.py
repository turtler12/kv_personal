#!/usr/bin/env python3
"""CLI for repeatable Qwen2.5 transfer-page performance measurements."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from core import ARMS, ARM_ORDER, CONTEXT_LENGTHS, RunConfig, aggregate, read_jsonl, run_campaign, write_json_atomic


def load_backend(spec: str, args: argparse.Namespace):
    module_name, separator, attribute = spec.partition(":")
    if not separator:
        raise ValueError("backend must be module:function")
    factory = getattr(importlib.import_module(module_name), attribute)
    return factory(args)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--backend", default="kvt_backend:create_backend")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--manifest", type=Path)
    run.add_argument("--summary", type=Path)
    run.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXT_LENGTHS))
    run.add_argument("--arms", nargs="+", choices=ARM_ORDER, default=list(ARM_ORDER))
    run.add_argument("--repetitions", type=int, default=30)
    run.add_argument("--warmups", type=int, default=5)
    run.add_argument("--decode-tokens", type=int, default=32)
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--dtype", default="bfloat16")
    run.add_argument("--source-device", default="cuda:0")
    run.add_argument("--target-device", default="cuda:1")
    run.add_argument("--sweep", type=Path, default=Path("sweeps/1018_g2n8_3b.json"))
    run.add_argument("--resource-factory", help="module:function, same contract as q25-full-benchmark/kvt_factory.py")
    report = sub.add_parser("summarize")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--output", type=Path)
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == "summarize":
        value = aggregate(read_jsonl(args.input))
        if args.output:
            write_json_atomic(args.output, value)
        else:
            print(json.dumps(value, indent=2, sort_keys=True))
        return 0
    config = RunConfig(args.repetitions, args.warmups, args.decode_tokens, args.seed,
                       args.dtype, args.source_device, args.target_device)
    selected = [ARMS[name] for name in ARM_ORDER if name in args.arms]
    manifest = args.manifest or args.output.with_suffix(".manifest.json")
    backend = load_backend(args.backend, args)
    rows = run_campaign(backend, args.output, manifest, Path.cwd(), config, args.contexts, selected)
    write_json_atomic(args.summary or args.output.with_suffix(".summary.json"), aggregate(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
