"""kvt command-line interface: learn | evaluate-lm | evaluate-benchmark | timing | frontier | plot."""

from __future__ import annotations

import argparse
import json
from typing import Any

from . import runs, tables
from .benchmarks import get_specs, list_benchmarks, load_benchmark_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kvt", description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--json", action="store_true", help="print compact JSON instead of a table")
    sub = parser.add_subparsers(dest="command", required=True)

    p_learn = sub.add_parser("learn", help="cache or fit a ridge mapper for A->B")
    p_learn.add_argument("--prefill", required=True)
    p_learn.add_argument("--decode", required=True, action="append")
    p_learn.add_argument("--k", type=int, default=None, help="fix k (skip held-out selection)")
    p_learn.add_argument("--calibration", default="fineweb-1k",
                         help="calibration preset (kvt.calibration.CALIBRATIONS), e.g. quality-4k")
    p_learn.add_argument("--stream", action="store_true",
                         help="streamed sufficient-statistics fit (any amount of calibration data, constant "
                              "memory; both models must fit on the GPU)")
    p_learn.add_argument("--k-candidates", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16, 20],
                         help="k values for --stream: all fit in one pass (no early stop)")
    p_learn.add_argument("--fit-device", default=None,
                         help="device for the ridge fit (default: --device); 'cpu' for large calibration sets")

    p_lm = sub.add_parser("evaluate-lm", help="LM metrics A->B vs B->B")
    p_lm.add_argument("--prefill", required=True)
    p_lm.add_argument("--decode", required=True)
    p_lm.add_argument("--prompts", type=int, default=50)
    p_lm.add_argument("--k", type=int, default=5)

    p_bench = sub.add_parser("evaluate-benchmark", help="QA accuracy A-A / A-B / B-B")
    p_bench.add_argument("--prefill", required=True)
    p_bench.add_argument("--decode", required=True, action="append")
    p_bench.add_argument("--benchmarks", nargs="+", default=["piqa"])
    p_bench.add_argument("--examples", type=int, default=None)
    p_bench.add_argument("--include-direct", action="store_true")
    p_bench.add_argument(
        "--transfer-split", choices=["ctx", "full", "both"], default="both",
        help="for context+question benchmarks: A prefills the context only (ctx), the whole "
             "prompt (full), or run both A->B arms",
    )
    p_bench.add_argument(
        "--option-format", choices=["text", "letters", "chat"], default="text",
        help="score each option's text (default) or list options A-D in the prompt and score "
             "the letter; letters results cache under <benchmark>_abcd",
    )
    p_bench.add_argument("--native-sink", type=int, default=0,
                         help="ctx mode: B computes the first S context tokens natively (attention sink)")
    p_bench.add_argument("--native-window", type=int, default=0,
                         help="ctx mode: B natively processes the last W context tokens (earlier hand-off)")
    p_bench.add_argument("--calibration", default="fineweb-1k",
                         help="mapper calibration preset; non-default arms are labelled A->B...@<name>")
    p_bench.add_argument("--k", type=int, default=None,
                         help="use this cached k instead of the held-out-NRMSE selection (arms get '@k<k>')")
    p_bench.add_argument("--key-renorm", action="store_true",
                         help="re-apply the decode model's per-head key RMSNorm (k_norm) to mapped keys "
                              "before its RoPE (undoes ridge shrinkage of key norms); arms get '+kn'")
    p_bench.add_argument("--with-timing", action="store_true",
                         help="after scoring, also run `kvt timing` (end-to-end TTFT) for the same pair(s) "
                              "and benchmarks; skipped for CPU-offloaded models (timings would be meaningless)")
    p_bench.add_argument("--timing-samples", type=int, default=12)

    p_time = sub.add_parser(
        "timing", help="cached end-to-end TTFT per arm (incl. A prefill) on exactly the scored prompts")
    p_time.add_argument("--prefill", required=True)
    p_time.add_argument("--decode", required=True, action="append")
    p_time.add_argument("--benchmarks", nargs="+", required=True,
                        help="time exactly the prompts evaluate-benchmark scores for these benchmarks")
    p_time.add_argument("--option-format", choices=["text", "letters", "chat"], default="text")
    p_time.add_argument("--examples", type=int, default=None, help="same as evaluate-benchmark --examples")
    p_time.add_argument("--samples", type=int, default=12, help="scored prompts timed per benchmark")
    p_time.add_argument("--warmups", type=int, default=5)
    p_time.add_argument("--repetitions", type=int, default=20)

    p_sel = sub.add_parser("select-k", help="canonical k selection (held-out boundary NLL, original pipeline)")
    p_sel.add_argument("--prefill", required=True)
    p_sel.add_argument("--decode", required=True, action="append")
    p_sel.add_argument("--candidates", nargs="+", type=int, default=[1, 2, 4])
    p_sel.add_argument("--calibration", default="fineweb-1k")

    p_front = sub.add_parser("frontier", help="accuracy-vs-latency frontier plot per benchmark")
    p_front.add_argument("--benchmarks", nargs="+", required=True)
    p_front.add_argument("--models", nargs="+", default=["0.6B", "1.7B", "4B", "8B"])
    p_front.add_argument("--out-dir", default="/workspace/kvt/plots")

    p_plot = sub.add_parser("plot", help="heatmap of (prefill x decode) accuracy per benchmark")
    p_plot.add_argument("--benchmarks", nargs="+", default=["piqa", "hellaswag"])
    p_plot.add_argument("--models", nargs="+", default=["0.6B", "1.7B", "4B"])
    p_plot.add_argument("--out-dir", default="/workspace/kvt/plots")
    return parser


def _emit(payload: dict[str, Any], table: str | None, *, as_json: bool, command: str) -> None:
    run_dir = runs.new_run_dir(command)
    runs.write_result(run_dir, payload)
    if table is not None:
        runs.write_table(run_dir, table)
    if as_json:
        print(json.dumps(payload, sort_keys=True))
    else:
        if table is not None:
            print(table)
        print(f"\nwrote {run_dir}/result.json")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # imports deferred so `kvt --help` / unit tests don't require torch
    if args.command == "learn":
        from .learn import learn

        records = []
        for decode in args.decode:
            from .calibration import CALIBRATIONS

            if args.stream:
                from .learn_stream import learn_streamed

                lm = learn_streamed(args.prefill, decode, calibration=CALIBRATIONS[args.calibration],
                                    k_candidates=args.k_candidates, device=args.device, dtype=args.dtype)
            else:
                lm = learn(args.prefill, decode, k=args.k, device=args.device, dtype=args.dtype,
                           calibration=CALIBRATIONS[args.calibration], fit_device=args.fit_device)
            records.append({"prefill": args.prefill, "decode": decode, "k": lm.selected_k, "path": lm.path})
            print(f"{args.prefill} -> {decode}: k={lm.selected_k} {lm.path}")
        _emit({"command": "learn", "mappers": records}, None, as_json=args.json, command="learn")
        return 0
    if args.command == "evaluate-lm":
        from .evaluate_lm import evaluate_lm

        report = evaluate_lm(
            args.prefill, args.decode, prompts=args.prompts, k=args.k,
            device=args.device, dtype=args.dtype,
        )
        _emit(report, tables.render_lm_table(report), as_json=args.json, command="evaluate-lm")
        return 0
    if args.command == "evaluate-benchmark":
        from .evaluate_benchmark import evaluate_benchmark

        unknown = [b for b in args.benchmarks if b not in list_benchmarks()]
        if unknown:
            raise SystemExit(f"unknown benchmark(s): {unknown}; available: {list_benchmarks()}")
        report = evaluate_benchmark(
            args.benchmarks, args.prefill, args.decode, examples=args.examples,
            include_direct=args.include_direct, device=args.device, dtype=args.dtype,
            transfer_splits=("ctx", "full") if args.transfer_split == "both" else (args.transfer_split,),
            option_format=args.option_format,
            native_sink=args.native_sink, native_window=args.native_window,
            calibration=args.calibration, key_renorm=args.key_renorm, k=args.k,
        )
        _emit(report, tables.render_benchmark_table(report), as_json=args.json,
              command="evaluate-benchmark")
        if args.with_timing:
            from .decode import empty_cuda
            from .registry import gpu_budget_gb
            from .timing import run_timing

            empty_cuda()  # scoring models are already released per decode model

            for decode in args.decode:
                offloaded = [m for m in (args.prefill, decode) if gpu_budget_gb(m) is not None]
                if offloaded:
                    print(f"[timing] skipped {args.prefill}->{decode}: {offloaded} CPU-offloaded "
                          f"(rerun `kvt timing` without KVT_MAX_GPU_GB)")
                    continue
                timing = run_timing(args.prefill, decode, args.benchmarks, option_format=args.option_format,
                                    examples=args.examples, samples=args.timing_samples,
                                    device=args.device, dtype=args.dtype)
                _emit(timing, tables.render_timing_table(timing), as_json=args.json, command="timing")
        return 0
    if args.command == "timing":
        from .timing import run_timing

        for decode in args.decode:
            report = run_timing(
                args.prefill, decode, args.benchmarks, option_format=args.option_format,
                examples=args.examples, samples=args.samples,
                warmups=args.warmups, repetitions=args.repetitions, device=args.device, dtype=args.dtype,
            )
            _emit(report, tables.render_timing_table(report), as_json=args.json, command="timing")
        return 0
    if args.command == "select-k":
        from .select_k import select_k

        for decode in args.decode:
            res = select_k(args.prefill, decode, candidates=args.candidates, calibration=args.calibration,
                           device=args.device, dtype=args.dtype)
            print(json.dumps({k: res[k] for k in ("selected_k", "selection_rule")}))
        return 0
    if args.command == "frontier":
        from .frontier import frontier_points, plot_frontier

        for bench in args.benchmarks:
            spec_name = bench[: -len("_abcd")] if bench.endswith("_abcd") else bench
            rows = load_benchmark_rows(get_specs([spec_name])[0], examples=10)
            chance = sum(1 / len(r.choices) for r in rows) / len(rows)
            path = plot_frontier(bench, args.models, f"{args.out_dir}/frontier-{bench}.png",
                                 chance=chance, subtitle="Qwen3, RTX 4090, bf16")
            print(path or f"{bench}: no points (missing accuracy or timing)")
            for p in frontier_points(bench, args.models):
                print(f"  {p['kind']:6s} {p['name']:12s} acc={p['acc']:.3f} n={p['n']:4d} ttft={p['ms']:.1f}ms")
        return 0
    if args.command == "plot":
        from .plot import plot_benchmarks

        paths = plot_benchmarks(args.benchmarks, args.models, args.out_dir)
        for path in paths:
            print(path)
        if args.json:
            print(json.dumps({"command": "plot", "paths": paths}, sort_keys=True))
        return 0
    return 1


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
