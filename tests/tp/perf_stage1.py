"""Stage-1 capture profile under TP (perf scout, round 3): ``kvt.perf.Perf``'s synthetic stage-1 docs through the real
``kvt.stats.capture.capture_moments`` (slot cache emptied first, so every doc is a miss: a sharded prefill + gather +
slot-cache write), with phase timers and an optional ``torch.profiler`` window; rank 0 prints a ``PROFILE`` JSON line.

Phases (CUDA-synchronised wall seconds per call, so overlap is removed): ``src_prefill`` / ``tgt_prefill``
(``ModelAdapter.capture_slots``), ``chunk`` (``capture_chunk``: an agree_min), ``gather`` (``gather_slots``),
``moments`` (``MomentAccumulator.add``), ``put`` (``Lookup.put``: waits for the host copies), ``free``
(``free_device_memory``), ``agree`` (``Lookup._agreed``). ``doc_s`` = wall seconds between consecutive docs.

Usage (pod, under the GPU lock)::

    .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/tp/perf_stage1.py \\
        --pair qwen3-1.7b__qwen3-32b --map sup1k --docs 4
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import shutil
import time
from typing import Any

import torch

PHASES: dict[str, list[float]] = collections.defaultdict(list)
DEPTH: dict[str, int] = collections.defaultdict(int)
DOC_T: list[float] = []


def timed(owner: object, name: str, label: str, *, sync: bool = True) -> None:
    """Wrap ``owner.name`` with a (CUDA-synchronised) wall timer under ``label`` (outermost call only)."""
    fn = getattr(owner, name)

    @functools.wraps(fn)
    def wrap(*a: Any, **k: Any) -> Any:
        if DEPTH[label]:
            return fn(*a, **k)
        DEPTH[label] += 1
        if sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.profiler.record_function(f"phase::{label}"):
                return fn(*a, **k)
        finally:
            if sync:
                torch.cuda.synchronize()
            PHASES[label].append(time.perf_counter() - t0)
            DEPTH[label] -= 1

    setattr(owner, name, wrap)


def moments_sha(m: Any) -> str:
    """sha256 of every moment tensor's bytes (bitwise A/B of two runs)."""
    import hashlib

    h = hashlib.sha256()
    for name in sorted(m.groups):
        g = m.groups[name]
        for part in ("G", "xs", "C", "ys", "yy_diag", "yy_block"):
            v = getattr(g, part)
            for k, t in sorted(v.items()) if isinstance(v, dict) else [("", v)]:
                if t is None:
                    continue
                h.update(f"{name}.{part}.{k}".encode())
                h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def kind(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        return "nccl"
    if any(s in n for s in ("gemm", "cutlass", "sm90_xmma", "sm80_xmma", "nvjet", "cublas")):
        return "gemm"
    if "flash" in n or "fmha" in n or "attention" in n:
        return "attention"
    if "copy" in n or "memcpy" in n or "memset" in n:
        return "copy"
    return "other"


def main() -> None:
    from kvt import perf as kperf
    from kvt.config.load import load_pair
    from kvt.dist import tp
    from kvt.pipeline.tensor_parallel import join
    from kvt.stats import capture, moments, slot_cache

    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--docs", type=int, default=4, help="train docs (the first is warm-up)")
    ap.add_argument("--ctx", type=int, default=None, help="context length (default: the method's)")
    ap.add_argument("--no-timers", action="store_true", help="only the per-doc wall time (no phase syncs)")
    ap.add_argument("--prof", action="store_true", help="torch.profiler over doc 2 (kernel time by kind)")
    ap.add_argument("--moments-device", default=None, help="SpeedConfig.moments_device override")
    ap.add_argument("--put-nowait", action="store_true",
                    help="A/B: Lookup.put hands the host copies to the writer without waiting for them first")
    args = ap.parse_args()
    join()
    p = load_pair(args.pair, maps=(args.map,))
    pf = kperf.Perf(p, args.map, 2, None, log=print if tp.is_main else lambda s: None)
    if args.moments_device:
        from dataclasses import replace

        pf.speed = replace(pf.speed, moments_device=args.moments_device)
    if tp.is_main:
        shutil.rmtree(slot_cache.root(), ignore_errors=True)
    tp.agree_min(0)
    prof = None
    if args.prof:
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                                  torch.profiler.ProfilerActivity.CPU],
                                      schedule=torch.profiler.schedule(wait=1, warmup=0, active=1, repeat=1))
    real_free = capture.free_device_memory

    def free() -> None:
        real_free()
        torch.cuda.synchronize()
        DOC_T.append(time.perf_counter())
        if prof is not None:
            prof.step()

    capture.free_device_memory = free
    if args.put_nowait:
        def put(self: Any, path: Any, host: Any) -> None:
            if tp.is_main:
                f = capture._slot_writer().submit(capture._write, self.cache, path, [f for f, _n in host])
                capture._IN_FLIGHT[path] = (f, sum(n for _f, n in host))

        capture.Lookup.put = put
    if not args.no_timers:
        timed(pf.src, "capture_slots", "src_prefill")
        timed(pf.tgt, "capture_slots", "tgt_prefill")
        timed(capture, "gather_slots", "gather")
        timed(capture, "capture_chunk", "chunk")
        timed(moments.MomentAccumulator, "add", "moments")
        timed(capture.Lookup, "put", "put")
        timed(capture.Lookup, "_agreed", "agree")
    if prof is not None:
        prof.start()
    torch.cuda.synchronize()
    DOC_T.append(time.perf_counter())
    _ctx, out, mom, _rel = pf._stage1_context(args.docs, args.ctx)
    mom()
    if prof is not None:
        prof.stop()
    acc_dev = str(next(iter(mom().groups.values())).G.device)
    gaps = [b - a for a, b in zip(DOC_T, DOC_T[1:], strict=False)]
    res: dict[str, Any] = {"tp": tp.world, "rank": tp.rank, "load_s": pf.load_s, **out, "acc_device": acc_dev,
                           "doc_s": [round(g, 3) for g in gaps],
                           "steady_doc_s": round(sum(gaps[1:]) / max(1, len(gaps) - 1), 3),
                           # per doc after the first gap (one doc, or one split-source group of `world` docs)
                           "steady_per_doc_s": round(sum(gaps[1:]) / max(1, args.docs - args.docs // len(gaps)), 3),
                           "moments_sha": moments_sha(mom()),
                           "phases_steady": {k: round(sum(v[len(v) // args.docs:]) / max(1, args.docs - 1), 4)
                                             for k, v in PHASES.items()},
                           "phase_calls": {k: len(v) for k, v in PHASES.items()},
                           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    if prof is not None:
        by: dict[str, float] = collections.defaultdict(float)
        top: dict[str, float] = collections.defaultdict(float)
        for e in prof.key_averages():
            dt = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
            if dt and e.device_type == torch.autograd.DeviceType.CUDA:
                by[kind(e.key)] += dt / 1e6
                top[e.key[:90]] += dt / 1e6
        res["kernel_s"] = {k: round(v, 3) for k, v in by.items()}
        res["top"] = sorted(((round(v, 3), k) for k, v in top.items()), reverse=True)[:15]
        res["phase_cpu"] = {e.key: round(e.cpu_time_total / 1e6, 3) for e in prof.key_averages()
                            if e.key.startswith("phase::")}
    print("PROFILE " + json.dumps(res, default=str), flush=True)
    tp.shutdown()


if __name__ == "__main__":
    main()
