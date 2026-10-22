"""Stage-2 step profile under TP (perf scout, round 2): ``gpu_validate.stage2`` with phase timers and a
``torch.profiler`` window, rank 0 prints a ``PROFILE`` JSON line.

Phases (CUDA-synchronised wall seconds, summed over the training steps; inclusive: ``losses`` holds ``student`` and
``teacher``, ``student`` holds ``source``): ``source`` (``PairObjective.source``), ``student``
(``PairObjective.student``: map + receiver forward), ``teacher`` (``PairObjective.teacher_hidden``), ``losses``,
``backward`` (``Tensor.backward``), ``grad_sync`` (``GradSync.reduce`` + ``clip``), ``opt`` (``AdamW.step``),
``heldout`` (``PairObjective.heldout_kl``). The profiler window (``--prof-steps`` optimizer steps after
``--prof-skip``) groups CUDA kernel time into nccl / gemm / attention / other and lists the top kernels.

Usage (pod, under the GPU lock)::

    .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/tp/perf_stage2.py \\
        --pair qwen3-1.7b__qwen3-32b --map sup1k --steps 8 --recompute off
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gpu_validate  # noqa: E402

PHASES: dict[str, list[float]] = collections.defaultdict(list)
DEPTH: dict[str, int] = collections.defaultdict(int)


def timed(owner: object, name: str, label: str) -> None:
    """Wrap ``owner.name`` with a CUDA-synchronised wall timer under ``label`` (outermost call only)."""
    fn = getattr(owner, name)

    @functools.wraps(fn)
    def wrap(*a, **k):  # noqa: ANN002, ANN003, ANN202
        if DEPTH[label]:
            return fn(*a, **k)
        DEPTH[label] += 1
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.profiler.record_function(f"phase::{label}"):
                return fn(*a, **k)
        finally:
            torch.cuda.synchronize()
            PHASES[label].append(time.perf_counter() - t0)
            DEPTH[label] -= 1

    setattr(owner, name, wrap)


def kind(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        return "nccl"
    if any(s in n for s in ("gemm", "cutlass", "sm90_xmma", "sm80_xmma", "ampere", "hopper", "nvjet", "cublas")):
        return "gemm"
    if "flash" in n or "fmha" in n or "attention" in n:
        return "attention"
    return "other"


def main() -> None:
    from kvt.train import batching, parallel

    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recompute", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--base-map")
    ap.add_argument("--whole-tgt-cache", action="store_true")
    ap.add_argument("--prof-skip", type=int, default=5, help="optimizer steps before the profiler window")
    ap.add_argument("--prof-steps", type=int, default=2)
    ap.add_argument("--trace", help="chrome trace path prefix (one file per rank)")
    ap.add_argument("--no-cudnn-sdpa", action="store_true", help="A/B: drop cuDNN from kvt's SDPA priority list")
    ap.add_argument("--keep-cudnn", action="store_true",
                    help="A/B BEFORE: stage 2's one-off-length prefills keep cuDNN (kvt.models.base.sdpa_no_cudnn off)")
    args = ap.parse_args()
    if args.keep_cudnn:
        import contextlib

        batching.sdpa_no_cudnn = contextlib.nullcontext
    if args.no_cudnn_sdpa:
        from torch.nn.attention import SDPBackend

        from kvt.models import base as mb

        real_backends = mb.sdpa_backends
        mb.sdpa_backends = lambda index: tuple(b for b in real_backends(index) if b != SDPBackend.CUDNN_ATTENTION)

    PO = batching.PairObjective
    timed(PO, "source", "source")
    timed(PO, "student", "student")
    timed(PO, "teacher_hidden", "teacher")
    timed(PO, "losses", "losses")
    timed(PO, "heldout_kl", "heldout")
    timed(torch.Tensor, "backward", "backward")
    if hasattr(parallel, "GradSync"):
        timed(parallel.GradSync, "reduce", "grad_sync")
        timed(parallel.GradSync, "clip", "grad_clip")
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                  schedule=torch.profiler.schedule(wait=args.prof_skip, warmup=0,
                                                                   active=args.prof_steps, repeat=1))
    step_t: list[float] = []
    real_step = torch.optim.AdamW.step
    last = [time.perf_counter()]

    def step(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        out = real_step(self, *a, **k)
        torch.cuda.synchronize()
        now = time.perf_counter()
        step_t.append(now - last[0])
        last[0] = now
        prof.step()
        return out

    torch.optim.AdamW.step = step   # type: ignore[method-assign]
    prof.start()
    _run_stage2(args)
    prof.stop()
    import os

    if args.trace:
        prof.export_chrome_trace(f"{args.trace}.r{os.environ.get('RANK', '0')}.json")
    if os.environ.get("RANK", "0") != "0":
        return
    by_kind: dict[str, float] = collections.defaultdict(float)
    count: dict[str, int] = collections.defaultdict(int)
    top = []
    window = prof.key_averages() if args.prof_skip < args.steps and args.prof_steps > 0 else []   # no window: none
    for e in window:
        dt = getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0)
        if e.device_type.name != "CUDA" or not dt:
            continue
        by_kind[kind(e.key)] += dt / 1e6
        count[kind(e.key)] += e.count
        top.append((dt / 1e6, e.count, e.key[:90]))
    top.sort(reverse=True)
    print("PROFILE " + json.dumps({
        "world": int(os.environ.get("WORLD_SIZE", "1")), "step_s": [round(s, 3) for s in step_t],
        "phases_total_s": {k: round(sum(v), 3) for k, v in PHASES.items()},
        "phases_n": {k: len(v) for k, v in PHASES.items()},
        "window_steps": args.prof_steps, "kernel_s_by_kind": {k: round(v, 3) for k, v in by_kind.items()},
        "kernel_n_by_kind": dict(count),
        "top_kernels": [[round(a, 3), b, c] for a, b, c in top[:25]]}), flush=True)


def _run_stage2(args: argparse.Namespace) -> None:
    gpu_validate.stage2(argparse.Namespace(pair=args.pair, map=args.map, n=args.n, steps=args.steps, seed=args.seed,
                                           recompute=args.recompute, base_map=args.base_map,
                                           whole_tgt_cache=args.whole_tgt_cache))


if __name__ == "__main__":
    main()
