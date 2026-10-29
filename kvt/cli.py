"""kvt command-line interface: learn | evaluate-lm | evaluate-benchmark | timing | frontier | plot."""

from __future__ import annotations

import argparse
from pathlib import Path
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
    p_learn.add_argument("--run-config", default=None,
                         help="JSON file with a full typed run config (kvt/runconfig.py RunConfig.to_dict()); "
                              "replaces --map-method/--calibration/stage flags")
    p_learn.add_argument("--calibration", default=None,
                         help="calibration preset (kvt.calibration.CALIBRATIONS), e.g. quality-4k")
    p_learn.add_argument("--stream", action="store_true",
                         help="streamed sufficient-statistics fit (any amount of calibration data, constant "
                              "memory; both models must fit on the GPU)")
    p_learn.add_argument("--k-candidates", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16, 20],
                         help="k values for --stream: all fit in one pass (no early stop)")
    p_learn.add_argument("--fit-device", default=None,
                         help="device for the ridge fit (default: --device); 'cpu' for large calibration sets. "
                              "heterofold: captures stay in host RAM; default/'cpu' = original CPU Recolor "
                              "fit, 'cuda:N' = chunk-streamed float64 moments on that GPU (fast, equal to float tol.)")
    p_learn.add_argument("--map-method", choices=["ridge", "heterofold", "ridge_distill", "rwridge"], default=None,
                         help="mapping method: 'ridge' (reconstruction), 'heterofold' (moment match "
                              "+ attention-output calibration), 'ridge_distill' (KV-Lingo: ridge "
                              "init + logit-KL self-distillation), or 'rwridge' (ridge with per-sample, "
                              "per-head weights = B's long-range attention mass; needs docs > 1024 "
                              "tokens, e.g. fineweb-16k-s16). Not supported with --stream.")
    p_learn.add_argument("--no-calibrate", dest="calibrate", action="store_false", default=True,
                         help="heterofold/ridge_distill: fit the base only, skip the (slow) calibration/distillation")
    p_learn.add_argument("--distill-smoke", action="store_true",
                         help="ridge_distill: tiny distillation config (few docs/steps) for a fast GPU "
                              "pipeline check; not a real distillation")
    p_learn.add_argument("--center-ridge", action="store_true",
                         help="ridge_distill: use the centered/affine ridge base (like the 'ridge' "
                              "method) instead of the paper-faithful no-bias uncentered map")
    p_learn.add_argument("--distill-docs", type=int, default=None,
                         help="ridge_distill: number of FineWeb self-distillation docs (Stage 2); "
                              "overrides the config default. For the n_train doc-count sweep.")
    p_learn.add_argument("--distill-rank", type=int, default=None,
                         help="ridge_distill: low-rank residual rank for Stage 2 (0 = full weights); "
                              "overrides the config default. Smaller rank regularises the adapter.")
    p_learn.add_argument("--distill-steps", type=int, default=None,
                         help="ridge_distill: number of Stage-2 AdamW steps; overrides the config "
                              "default (scale with --distill-docs to keep epochs constant).")
    p_learn.add_argument("--attn-smoke", action="store_true",
                         help="heterofold: tiny attention-calibration config (few docs/epochs) for a "
                              "fast GPU pipeline check; not a real calibration")
    p_learn.add_argument("--distill-seq-len", type=int, default=None,
                         help="ridge_distill: FineWeb doc length (tokens) for Stage-2 self-distillation "
                              "(paper trains on up to 16k-token prefixes); default 1024.")
    p_learn.add_argument("--distill-loss-kl", type=float, default=None,
                         help="ridge_distill: weight of the final-logit KL (default 1 = KVLingo)")
    p_learn.add_argument("--distill-loss-attn-out", type=float, default=None,
                         help="ridge_distill: weight of per-layer attention-output relative MSE (default 0)")
    p_learn.add_argument("--distill-loss-attn-map", type=float, default=None,
                         help="ridge_distill: weight of per-layer attention-distribution KL (default 0; eager attn)")
    p_learn.add_argument("--distill-loss-hidden", type=float, default=None,
                         help="ridge_distill: weight of per-layer hidden-state relative MSE (default 0)")
    p_learn.add_argument("--distill-loss-every", type=int, default=None,
                         help="ridge_distill: apply per-layer losses to every N-th layer (+ the last); default 1")
    p_learn.add_argument("--distill-draw-len", type=int, default=None,
                         help="ridge_distill: select distill docs among those reaching this many tokens, then "
                              "truncate to --distill-seq-len (same docs across distill lengths).")
    p_learn.add_argument("--distill-cont", type=int, default=None,
                         help="ridge_distill: supervised continuation length per doc (default 128).")
    p_learn.add_argument("--distill-anchor-tokens", type=int, default=None,
                         help="ridge_distill: anchor-aware distillation (1017): B natively recomputes the last m "
                              "prefix tokens over the mapped cache inside the objective (train/deploy match for "
                              "the eval --native-window m arm); held-out selection runs anchored too. Default 0.")
    p_learn.add_argument("--attn-tail", type=int, default=None,
                         help="heterofold: calibration query-window size (default 64); larger pairs "
                              "well with a longer-context calibration preset")
    p_learn.add_argument("--attn-cal-epochs", type=int, default=None,
                         help="heterofold: passes over the calibration docs (default 4); steps = epochs x docs")
    p_learn.add_argument("--attn-cal-train", type=int, default=None,
                         help="heterofold: number of (disjoint) calibration training docs (default 50)")
    p_learn.add_argument("--attn-cal-seq-len", type=int, default=None,
                         help="heterofold: calibration-doc length in tokens (default: the base preset's)")
    p_learn.add_argument("--attn-cal-heldout", type=int, default=None,
                         help="heterofold: number of held-out calibration docs for checkpoint selection "
                              "(default 25)")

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
    p_bench.add_argument("--native-window-frac", type=float, default=0.0,
                         help="ctx mode: per-document native window m=int(L*frac) of the L context tokens "
                              "(clamped to L-1); 1.0 = recompute (almost) everything; arms get '+winf<frac>'")
    p_bench.add_argument("--calibration", default=None,
                         help="mapper calibration preset; non-default arms are labelled A->B...@<name>")
    p_bench.add_argument("--k", type=int, default=None,
                         help="use this cached k instead of the held-out-NRMSE selection (arms get '@k<k>')")
    p_bench.add_argument("--run-config", default=None,
                         help="JSON run config (kvt/runconfig.py): evaluates its mapper (sets --calibration "
                              "rc-<run_hash> and --map-method from the config)")
    p_bench.add_argument("--fit-missing", action="store_true",
                         help="closed-form ridge only: fit a missing mapper instead of failing (learned-stage "
                              "mappers must always be fitted by `kvt learn` with their full config)")
    p_bench.add_argument("--map-method", choices=["ridge", "heterofold", "ridge_distill", "rwridge"], default=None,
                         help="which mapper family to evaluate (its own canonical selection/digest)")
    p_bench.add_argument("--mapper-file", default=None,
                         help="evaluate a mapper from the reasoning store (kvt/reason_distill.py) by name; arm label "
                              "A->B(ctx)@file:<name>, rows keyed by its digest (no store lookup)")
    p_bench.add_argument("--key-renorm", action="store_true",
                         help="re-apply the decode model's per-head key RMSNorm (k_norm) to mapped keys "
                              "before its RoPE (undoes ridge shrinkage of key norms); arms get '+kn'")
    p_bench.add_argument("--head-norm-stats", default=None,
                         help="ctx mode: JSON of B's native per-(layer, head, K/V) mean log-RMS "
                              "(tools/capture_headnorm.py); mapped heads are rescaled so their RMS "
                              "geometric mean matches it; arms get '+hnm<digest>'")
    p_bench.add_argument("--with-timing", action="store_true",
                         help="after scoring, also run `kvt timing` (end-to-end TTFT) for the same pair(s) "
                              "and benchmarks; skipped for CPU-offloaded models (timings would be meaningless)")
    p_bench.add_argument("--timing-samples", type=int, default=12)
    p_bench.add_argument("--gpus", default="all",
                         help="'all' (default) or N: shard this eval's questions (whole documents) over the "
                              "first N visible GPUs, one worker each, then report from the merged cache. "
                              "1 = single-process on --device")
    p_bench.add_argument("--latency", dest="latency", action="store_true", default=False,
                         help="also time every scored prompt inline (single-shot TTFT per arm, cached per GPU). "
                              "NOT the canonical protocol -- for reported speedups use `kvt timing`")
    p_bench.add_argument("--no-latency", dest="latency", action="store_false", help=argparse.SUPPRESS)
    p_bench.add_argument("--shard", default=None, help=argparse.SUPPRESS)  # "i/n": internal worker mode

    p_time = sub.add_parser(
        "timing", help="canonical split-GPU TTFT (A on cuda:0, B on cuda:1, 10 warmups + 30 reps, p50) "
             "on exactly the scored prompts")
    p_time.add_argument("--prefill", required=True)
    p_time.add_argument("--decode", required=True, action="append")
    p_time.add_argument("--benchmarks", nargs="+", required=True,
                        help="time exactly the prompts evaluate-benchmark scores for these benchmarks")
    p_time.add_argument("--calibration", required=True, help="calibration preset / rc-<hash> of the timed mapper")
    p_time.add_argument("--map-method", required=True, choices=["ridge", "heterofold", "ridge_distill", "rwridge"])
    p_time.add_argument("--option-format", choices=["text", "letters", "chat"], default="text")
    p_time.add_argument("--examples", type=int, default=None, help="same as evaluate-benchmark --examples")
    p_time.add_argument("--samples", type=int, default=12, help="scored prompts timed per benchmark")
    p_time.add_argument("--warmups", type=int, default=10)
    p_time.add_argument("--repetitions", type=int, default=30, help=">= 30 (research split-GPU protocol)")
    p_time.add_argument("--source-device", default="cuda:0", help="prefill model A (split-GPU protocol)")
    p_time.add_argument("--target-device", default="cuda:1", help="decode model B + mapper")

    p_sel = sub.add_parser("select-k", help="canonical k selection (held-out boundary NLL, original pipeline)")
    p_sel.add_argument("--prefill", required=True)
    p_sel.add_argument("--decode", required=True, action="append")
    p_sel.add_argument("--candidates", nargs="+", type=int, default=[1, 2, 4])
    p_sel.add_argument("--calibration", required=True, help="calibration preset of the fitted candidates")
    p_sel.add_argument("--force", action="store_true",
                       help="recompute the canonical decision even if the stored one covers the same candidates")
    p_sel.add_argument("--map-method", choices=["ridge", "rwridge"], required=True)

    p_front = sub.add_parser("frontier", help="accuracy-vs-latency frontier plot per benchmark")
    p_front.add_argument("--benchmarks", nargs="+", required=True)
    p_front.add_argument("--models", nargs="+", default=["0.6B", "1.7B", "4B", "8B"])
    p_front.add_argument("--out-dir", default=None, help="default: $KVT_PLOT_ROOT, else $KVT_ROOT/plots")

    p_plot = sub.add_parser("plot", help="heatmap of (prefill x decode) accuracy per benchmark")
    p_plot.add_argument("--benchmarks", nargs="+", default=["piqa", "hellaswag"])
    p_plot.add_argument("--models", nargs="+", default=["0.6B", "1.7B", "4B"])
    p_plot.add_argument("--out-dir", default=None, help="default: $KVT_PLOT_ROOT, else $KVT_ROOT/plots")

    p_task = sub.add_parser("task-adapter", help="prepare, train, and package a user task-specific KV adapter")
    task_sub = p_task.add_subparsers(dest="task_action", required=True)
    p = task_sub.add_parser("init", help="create a task-adapter project")
    p.add_argument("--project", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--bench", default=None, help="default: user_<normalised name>")
    p.add_argument("--variant", choices=["B0", "B1", "B2", "B3", "B4"], default="B0")
    p = task_sub.add_parser("prepare", help="validate JSONL, make group-disjoint splits, and publish task data")
    p.add_argument("--project", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--test-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-new", type=int, default=4096)
    for action in ("plan", "train", "evaluate", "status", "package"):
        p = task_sub.add_parser(action)
        p.add_argument("--project", required=True)
        if action == "train":
            p.add_argument("--no-resume", action="store_true")
        if action == "evaluate":
            p.add_argument("--generic-cfg", required=True, help="registered generic mapper, for example rc-<hash>")
            p.add_argument("--n", type=int, default=100)
            p.add_argument("--batch", default="auto")
            p.add_argument("--max-new", type=int, default=None)
            p.add_argument("--seed", type=int, default=0)
        if action == "package":
            p.add_argument("--destination", default=None)
    p = task_sub.add_parser("generate", help="generate one answer from a portable adapter package")
    p.add_argument("--artifact", required=True)
    p.add_argument("--context", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--max-new", type=int, default=1024)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)

    p_service = sub.add_parser("task-service", help="multi-customer task-adapter service with API keys")
    service_sub = p_service.add_subparsers(dest="service_action", required=True)
    p = service_sub.add_parser("issue-key", help="issue a customer API key (the secret prints once)")
    p.add_argument("--root", required=True)
    p.add_argument("--customer", required=True)
    p.add_argument("--max-projects", type=int, default=8)
    p.add_argument("--max-train-runs-per-day", type=int, default=24)
    p = service_sub.add_parser("revoke-key")
    p.add_argument("--root", required=True)
    p.add_argument("--key-id", required=True)
    for action in ("create-project", "prepare", "train", "evaluate", "package", "status", "usage", "generate", "run"):
        p = service_sub.add_parser(action)
        p.add_argument("--root", required=True)
        p.add_argument("--api-key", default=None, help="default: $KVT_API_KEY")
        if action != "usage":
            p.add_argument("--project", required=True)
        if action in ("create-project", "run"):
            p.add_argument("--data", required=True)
            p.add_argument("--variant", choices=["B0", "B1", "B2", "B3", "B4"], default="B0")
            p.add_argument("--prefill", default="1.7B")
            p.add_argument("--decode", default="8B")
        if action in ("prepare", "run"):
            p.add_argument("--test-size", type=int, default=100)
            p.add_argument("--seed", type=int, default=0)
        if action == "evaluate":
            p.add_argument("--generic-cfg", required=True)
            p.add_argument("--n", type=int, default=100)
        if action == "run":
            p.add_argument("--generic-cfg", default=None, help="generic mapper for the 4-arm report; omit to skip")
        if action in ("package", "run"):
            p.add_argument("--destination", default=None)
        if action == "generate":
            p.add_argument("--context", required=True)
            p.add_argument("--query", required=True)
            p.add_argument("--max-new", type=int, default=1024)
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


def _gpu_count(spec: str) -> int:
    from .decode import _torch

    available = _torch().cuda.device_count()
    wanted = available if spec == "all" else int(spec)
    return max(1, min(wanted, available))


def _strip_flags(argv: list[str], flags: dict[str, bool]) -> list[str]:
    """Drop `flags` (name -> takes a value) from argv, in both `--f v` and `--f=v` forms."""

    out, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        name = tok.split("=", 1)[0]
        if name in flags:
            skip = flags[name] and "=" not in tok
            continue
        out.append(tok)
    return out


def _run_shards(argv: list[str] | None, args: argparse.Namespace, gpus: int) -> None:
    """Multi-GPU evaluate-benchmark: one worker per GPU (cuda:0..gpus-1), each on a disjoint
    document-grouped shard, writing private cache shard files; then merge them into the cache.

    Workers never write a shared file (see kvt.cache), and mappers are fitted here first, so
    nothing races. Results are per-question identical to a single-GPU run.
    """

    import os
    import subprocess
    import sys
    import uuid

    from . import cache as cache_mod
    from .evaluate_benchmark import ensure_mappers

    ensure_mappers(args.prefill, args.decode, calibration=args.calibration, k=args.k,
                   device=args.device, dtype=args.dtype, map_method=args.map_method, fit_missing=args.fit_missing)
    run = uuid.uuid4().hex[:8]
    log_dir = runs.new_run_dir(f"evaluate-benchmark-shards-{run}")
    base = _strip_flags(list(sys.argv[1:] if argv is None else argv),
                        {"--device": True, "--gpus": True, "--shard": True, "--with-timing": False,
                         "--json": False})
    procs = []
    for i in range(gpus):
        cmd = [sys.executable, "-m", "kvt", "--device", f"cuda:{i}", *base, "--gpus", "1",
               "--shard", f"{i}/{gpus}"]
        log = open(log_dir / f"shard-{i}.log", "w")  # noqa: SIM115 - closed after wait()
        env = {**os.environ, "KVT_CACHE_SHARD": f"{run}-{i}", "PYTHONUNBUFFERED": "1"}
        procs.append((i, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    print(f"[gpus] {gpus} shard workers, run {run}, logs {log_dir}", flush=True)
    failed = []
    for i, proc, log in procs:
        if proc.wait() != 0:
            failed.append(i)
        log.close()
    merged = cache_mod.merge_shards(run)
    print(f"[gpus] merged {merged} cached results from {gpus} shards", flush=True)
    if failed:
        print(f"[gpus] shard(s) {failed} FAILED (see {log_dir}); their remaining rows run on "
              f"{args.device} now", flush=True)


def _git_commit() -> str:
    """HEAD of the checkout this kvt runs from ('' if unavailable) -- recorded with every fit."""
    import subprocess
    from pathlib import Path

    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def learn_stage_configs(args: Any) -> tuple[Any, Any]:
    """(attn_calib_config, distill_config) of a parsed `kvt learn` command (also used by `kvt.tokcache warm`)."""
    if args.attn_smoke:
        attn_cfg: Any = {"cal_train": 4, "cal_heldout": 2, "epochs": 1, "tail_window": 16,
                         "max_train_docs": 4}
    else:
        overrides = {}
        if args.attn_tail is not None:
            overrides["tail_window"] = args.attn_tail
        if args.attn_cal_train is not None:
            overrides["cal_train"] = args.attn_cal_train
        if args.attn_cal_epochs is not None:
            overrides["epochs"] = args.attn_cal_epochs
        if args.attn_cal_heldout is not None:
            overrides["cal_heldout"] = args.attn_cal_heldout
        if args.attn_cal_seq_len is not None:
            overrides["cal_seq_len"] = args.attn_cal_seq_len
        attn_cfg = overrides or None
    import dataclasses as _dc

    from .distill import DISTILL_CONFIGS, DistillConfig
    base_distill = DISTILL_CONFIGS["distill-smoke"] if args.distill_smoke else DistillConfig()
    _distill_over = {"center_ridge": args.center_ridge}
    if args.distill_docs is not None:
        _distill_over["distill_docs"] = args.distill_docs
    if args.distill_rank is not None:
        _distill_over["distill_rank"] = args.distill_rank
    if args.distill_steps is not None:
        _distill_over["steps"] = args.distill_steps
    if args.distill_seq_len is not None:
        _distill_over["distill_seq_len"] = args.distill_seq_len
    for _flag, _key in (("distill_loss_kl", "loss_kl"), ("distill_loss_attn_out", "loss_attn_out"),
                        ("distill_loss_attn_map", "loss_attn_map"), ("distill_loss_hidden", "loss_hidden"),
                        ("distill_loss_every", "loss_every")):
        if getattr(args, _flag) is not None:
            _distill_over[_key] = getattr(args, _flag)
    if args.distill_draw_len is not None:
        _distill_over["distill_draw_len"] = args.distill_draw_len
    if args.distill_cont is not None:
        _distill_over["continuation_len"] = args.distill_cont
    if args.distill_anchor_tokens is not None:
        _distill_over["anchor_tokens"] = args.distill_anchor_tokens
    distill_cfg: Any = _dc.replace(base_distill, **_distill_over)
    return attn_cfg, distill_cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "task-service":
        import os

        from .task_service import TaskService

        service = TaskService(args.root)
        if args.service_action == "issue-key":
            secret, record = service.issue_key(args.customer, max_projects=args.max_projects,
                                               max_train_runs_per_day=args.max_train_runs_per_day)
            print(json.dumps({"api_key": secret, "key_id": record.key_id, "customer": record.customer}))
            return 0
        if args.service_action == "revoke-key":
            service.revoke_key(args.key_id)
            print(json.dumps({"revoked": args.key_id}))
            return 0
        api_key = args.api_key or os.environ.get("KVT_API_KEY", "")
        if args.service_action == "run":
            result: Any = service.run(api_key, project=args.project, data=args.data,
                                      test_size=args.test_size, seed=args.seed,
                                      generic_cfg=args.generic_cfg, destination=args.destination,
                                      variant=args.variant, prefill=args.prefill, decode=args.decode,
                                      on_stage=lambda s: print(f"[run] {s}", flush=True))
        elif args.service_action == "usage":
            result: Any = service.usage(api_key)
        elif args.service_action == "create-project":
            result = service.create_project(api_key, project=args.project, data=args.data,
                                            variant=args.variant, prefill=args.prefill, decode=args.decode)
        elif args.service_action == "prepare":
            result = service.prepare(api_key, args.project, test_size=args.test_size, seed=args.seed)
        elif args.service_action == "train":
            result = [record.to_dict() for record in service.train(api_key, args.project)]
        elif args.service_action == "evaluate":
            result = service.evaluate(api_key, args.project, generic_cfg=args.generic_cfg,
                                      n=args.n, device=args.device).to_dict(include_predictions=False)
        elif args.service_action == "package":
            result = {"package": str(service.package(api_key, args.project, args.destination))}
        elif args.service_action == "generate":
            result = {"answer": service.generate(api_key, args.project, context=args.context,
                                                 query=args.query, device=args.device, max_new=args.max_new)}
        else:
            result = service.status(api_key, args.project)
        print(json.dumps(result, indent=None if args.json else 2, sort_keys=True, default=str))
        return 0
    if args.command == "task-adapter":
        from .task_sdk import TaskAdapterProject

        if args.task_action == "generate":
            result = {"answer": TaskAdapterProject.generate_from_package(
                args.artifact, context=args.context, query=args.query, device=args.device,
                max_new=args.max_new, thinking=args.thinking,
            )}
        elif args.task_action == "init":
            project = TaskAdapterProject.create(args.project, name=args.name, bench=args.bench, variant=args.variant)
            result: Any = project.status()
        else:
            project = TaskAdapterProject.open(args.project)
            if args.task_action == "prepare":
                project.ingest_jsonl(args.data)
                result = project.prepare(test_size=args.test_size, seed=args.seed, thinking=args.thinking,
                                         max_new=args.max_new)
            elif args.task_action == "plan":
                result = [command.to_dict() for command in project.training.commands()]
            elif args.task_action == "train":
                result = [record.to_dict() for record in project.train(resume=not args.no_resume)]
            elif args.task_action == "evaluate":
                report = project.evaluate(generic_cfg=args.generic_cfg, n=args.n, batch=args.batch,
                                          max_new=args.max_new, seed=args.seed, device=args.device)
                result = report.to_dict(include_predictions=False)
            elif args.task_action == "package":
                result = {"package": str(project.package(args.destination))}
            else:
                result = project.status()
        print(json.dumps(result, indent=None if args.json else 2, sort_keys=True))
        return 0
    if getattr(args, "out_dir", "x") is None:  # plots: explicit env, never a stale hard-coded path
        import os

        args.out_dir = os.environ.get("KVT_PLOT_ROOT") or str(Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "plots")
    # imports deferred so `kvt --help` / unit tests don't require torch
    if args.command == "learn":
        from .learn import learn

        if not args.run_config and not (args.calibration and args.map_method):
            raise SystemExit("kvt learn: pass --map-method and --calibration <preset> (e.g. fineweb-16k-s16), or "
                             "--run-config <json>; neither the method nor the base documents/stride are ever assumed")
        if args.run_config:  # the config is the whole run: refuse anything that would be silently ignored
            stage_flags = [f for f in vars(args) if f.startswith(("distill_", "attn_")) and getattr(args, f) not in (None, False)]
            conflicts = (["--calibration"] * bool(args.calibration) + ["--stream"] * args.stream
                         + ["--no-calibrate"] * (not args.calibrate) + ["--center-ridge"] * args.center_ridge
                         + ["--map-method"] * bool(args.map_method) + ["--k"] * (args.k is not None)
                         + ["--k-candidates"] * (args.k_candidates != [1, 2, 4, 8, 12, 16, 20])
                         + [f"--{f.replace('_', '-')}" for f in stage_flags])
            if conflicts:
                raise SystemExit(f"kvt learn --run-config: remove {conflicts} (the config defines the whole run)")

        records = []
        for decode in args.decode:
            from .calibration import CALIBRATIONS

            if args.stream:
                if args.map_method != "ridge":
                    raise SystemExit("--stream supports only --map-method ridge")
                from .learn_stream import learn_streamed

                lm = learn_streamed(args.prefill, decode, calibration=CALIBRATIONS[args.calibration],
                                    k_candidates=args.k_candidates, device=args.device, dtype=args.dtype)
            else:
                from . import store
                from .runconfig import RunConfig, from_parsed_args

                if args.run_config:  # typed config: every knob explicit (kvt/runconfig.py); strict
                    import json as _json

                    rc = RunConfig.from_dict(_json.loads(open(args.run_config).read()))
                    from .runconfig import register

                    print(f"run config {register(rc)}: {rc.slug()}", flush=True)
                else:  # legacy preset + flags: resolving the typed config must never block a fit
                    try:
                        rc = from_parsed_args(args)
                    except Exception as e:  # noqa: BLE001
                        print(f"[warn] could not resolve a typed run config ({e!r}); no record/guard", flush=True)
                        rc = None
                prior = store.check_run_config(args.prefill, decode, rc) if rc is not None else None
                sel = None
                if rc is not None:  # the selection file's mtime tells whether this call actually fitted
                    _spec = rc.calibration_spec()
                    sel = store.selection_path(args.prefill, decode, lam=rc.ridge_lambda,
                                               stride=_spec.capture_stride, standardize=False,
                                               calib_key=_spec.key(), method=rc.method)
                def _mapper_mtimes() -> dict[str, float]:  # did THIS call write a mapper file for the slot?
                    if sel is None:
                        return {}
                    stem = sel.name[len("selection-"):-len(".json")]
                    head, rest = "-".join(stem.split("-", 3)[:3]), stem.split("-", 3)[3]
                    return {str(f): f.stat().st_mtime for f in sel.parent.glob(f"mapper-k*-{head}-{rest}.safetensors")}

                mappers_before = _mapper_mtimes()
                from .resume import slot_pending

                # an interrupted fit of this slot (kvt/resume.py) finishes in this call even if it writes no mapper
                resumed_fit = sel is not None and slot_pending(args.prefill, decode, sel)
                if args.run_config:
                    attn_cfg, distill_cfg = rc.stage_configs()
                    lm = learn(args.prefill, decode, k=args.k, device=args.device, dtype=args.dtype,
                               calibration=rc.calibration_spec(), fit_device=args.fit_device,
                               map_method=rc.method, calibrate=rc.calibrate, k_candidates=rc.k_candidates,
                               ridge_lambda=rc.ridge_lambda, seed=rc.seed,
                               attn_calib_config=attn_cfg, distill_config=distill_cfg)
                else:
                    attn_cfg, distill_cfg = learn_stage_configs(args)
                    lm = learn(args.prefill, decode, k=args.k, device=args.device, dtype=args.dtype,
                               calibration=CALIBRATIONS[args.calibration], fit_device=args.fit_device,
                               map_method=args.map_method, calibrate=args.calibrate,
                               attn_calib_config=attn_cfg, distill_config=distill_cfg)
                # provenance next to the selection file (first writer wins: a reused mapper keeps its record).
                # Never let bookkeeping fail a finished fit.
                fitted = _mapper_mtimes() != mappers_before or resumed_fit  # a reuse only rewrites selection files
                if rc is not None and prior is None and fitted:
                    try:
                        import torch as _torch

                        gpu = _torch.cuda.get_device_name(0) if _torch.cuda.is_available() else "cpu"
                        from .layer_selection import RIDGE_SCORER
                        from .learn import _use_moments
                        from .suffstats import SCHEME as _STATS_SCHEME

                        _fit_type = _torch.device(args.fit_device or args.device).type
                        _uses_moments = (
                            (rc.method in ("ridge", "ridge_distill") and _use_moments(_fit_type))
                            or (rc.method == "heterofold"
                                and _use_moments(_torch.device(args.fit_device).type if args.fit_device else "cpu")))
                        store.write_run_config(args.prefill, decode, rc, extra={
                            "stage1_stats": _STATS_SCHEME if _uses_moments else "full-tensor",
                            **({"ridge_scorer": RIDGE_SCORER} if rc.method in ("ridge", "rwridge") else {}),
                            "selected_k": lm.selected_k, "mapper_path": lm.path, "digest": lm.artifact.digest(),
                            "fit_device": args.fit_device or args.device, "dtype": args.dtype, "gpu": gpu,
                            "calibration_preset": "" if args.run_config else args.calibration,
                            "git_commit": _git_commit(), "source": "kvt learn"})
                    except Exception as e:  # noqa: BLE001
                        print(f"[warn] could not write run config record: {e!r}", flush=True)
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
        if args.run_config:  # typed config -> its registered name + method
            import json as _json

            from .runconfig import RunConfig, register

            _rc = RunConfig.from_dict(_json.loads(open(args.run_config).read()))
            name = register(_rc)
            if (args.calibration and args.calibration != name) or (args.map_method and args.map_method != _rc.method):
                raise SystemExit("kvt evaluate-benchmark --run-config: drop --calibration/--map-method (the config "
                                 f"defines them: {name}, {_rc.method})")
            if _rc.ridge_lambda != 0.01:
                raise SystemExit("kvt evaluate-benchmark: evals look mappers up at lambda=0.01; this config has "
                                 f"lambda={_rc.ridge_lambda}")
            args.calibration, args.map_method = name, _rc.method
        if args.mapper_file:
            if args.calibration or args.run_config:
                raise SystemExit("kvt evaluate-benchmark --mapper-file: drop --calibration/--run-config")
            args.calibration = "fineweb-1k"  # unused for the lookup; the arm is labelled @file:<name>
            args.map_method = args.map_method or "ridge_distill"
            args.gpus = "1"  # single process (the file mapper is loaded in-process, not via ensure_mappers)
        if not (args.calibration and args.map_method):
            raise SystemExit("kvt evaluate-benchmark: pass --map-method and --calibration <preset | rc-<hash>>, or "
                             "--run-config <json>")
        from .evaluate_benchmark import evaluate_benchmark

        unknown = [b for b in args.benchmarks if b not in list_benchmarks()]
        if unknown:
            raise SystemExit(f"unknown benchmark(s): {unknown}; available: {list_benchmarks()}")
        eval_kw = dict(
            examples=args.examples, include_direct=args.include_direct, dtype=args.dtype,
            transfer_splits=("ctx", "full") if args.transfer_split == "both" else (args.transfer_split,),
            option_format=args.option_format,
            native_sink=args.native_sink, native_window=args.native_window,
            native_window_frac=args.native_window_frac,
            calibration=args.calibration, key_renorm=args.key_renorm, head_norm_stats=args.head_norm_stats,
            k=args.k, latency=args.latency,
            map_method=args.map_method, fit_missing=args.fit_missing, mapper_file=args.mapper_file,
        )
        if args.shard:  # worker: compute + cache this shard's rows, report nothing
            index, count = (int(x) for x in args.shard.split("/"))
            evaluate_benchmark(args.benchmarks, args.prefill, args.decode, device=args.device,
                               shard=(index, count), **eval_kw)
            print(f"[shard {index}/{count}] done on {args.device}", flush=True)
            return 0
        gpus = _gpu_count(args.gpus)
        if gpus > 1:
            _run_shards(argv, args, gpus)
        # Single GPU, or the report pass after sharding (fully cached -> loads no models; it also
        # finishes any rows a failed worker left behind).
        report = evaluate_benchmark(args.benchmarks, args.prefill, args.decode, device=args.device, **eval_kw)
        table = tables.render_benchmark_table(report)
        if any("latency_gpu" in r for r in report["rows"]):
            table += "\n\n" + tables.render_inline_latency_table(report)
        _emit(report, table, as_json=args.json, command="evaluate-benchmark")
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
                timing = run_timing(args.prefill, decode, args.benchmarks, calibration=args.calibration,
                                    map_method=args.map_method, option_format=args.option_format,
                                    examples=args.examples, samples=args.timing_samples,
                                    dtype=args.dtype)  # split-GPU: cuda:0 (A) + cuda:1 (B)
                _emit(timing, tables.render_timing_table(timing), as_json=args.json, command="timing")
        return 0
    if args.command == "timing":
        from .timing import run_timing

        for decode in args.decode:
            report = run_timing(
                args.prefill, decode, args.benchmarks, calibration=args.calibration, map_method=args.map_method,
                option_format=args.option_format,
                examples=args.examples, samples=args.samples,
                warmups=args.warmups, repetitions=args.repetitions, source_device=args.source_device,
                target_device=args.target_device, dtype=args.dtype,
            )
            _emit(report, tables.render_timing_table(report), as_json=args.json, command="timing")
        return 0
    if args.command == "select-k":
        from .select_k import select_k

        for decode in args.decode:
            res = select_k(args.prefill, decode, candidates=args.candidates, calibration=args.calibration,
                           device=args.device, dtype=args.dtype, map_method=args.map_method, force=args.force)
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
