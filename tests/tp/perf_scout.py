"""Decode perf scout for the tensor-parallel GQA stack (round 1, agent tp-perf1). Not a pytest module.

Loads ``--model`` (head-sharded under ``torchrun``; ``--layer-split`` = today's byte-balanced split at TP1), then runs
``PaddedEngine.generate`` on ``--rows`` random prompts of ``--prompt-len`` tokens, ``--new`` greedy tokens each, and
reports, on rank 0: the wall split into prefill (``PaddedEngine._fill``, synced), graph capture (synced) and decode
steps; the GPU time of every CUDA-graph replay (events around ``CUDAGraph.replay``); and, with ``--profile``, a
torch.profiler kernel table of a shorter run grouped into GEMM / NCCL / attention / sampling / other.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from gpu_validate import _load, _requests  # noqa: E402


def _category(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        return "nccl"
    if any(s in n for s in ("gemm", "nvjet", "cutlass", "sm90_xmma", "cublas", "splitk", "gemv")):
        return "gemm"
    if any(s in n for s in ("decode", "attn", "attention", "flash", "paged")):
        return "attention"
    if any(s in n for s in ("topk", "sort", "argmax", "radix", "gather_topk", "cumsum", "scan", "softmax")):
        return "sampling"
    if "triton" in n:
        return "triton_fused"
    return "other"


def _patch_all_reduce(mode: list[str]) -> None:
    """Route ``kvt.dist.group._all_reduce_`` (SUM, in place) of bf16 CUDA tensors up to 16M elements through a torch
    symmetric-memory kernel on the current stream (``kind``), larger ones / other dtypes through NCCL as before."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm

    from kvt.dist import group as grp
    from kvt.dist import tp

    name = dist.group.WORLD.group_name
    buf = symm.empty(1 << 24, dtype=torch.bfloat16, device=tp.device())
    symm.rendezvous(buf, name)
    nccl = grp._all_reduce_

    @torch.compiler.disable
    def ar(t: torch.Tensor) -> torch.Tensor:
        kind = mode[0]
        if (kind == "nccl" or t.dtype != torch.bfloat16 or not t.is_cuda or t.numel() > buf.numel()
                or not t.is_contiguous()):
            return nccl(t)
        b = buf[:t.numel()].view_as(t)
        if kind == "one_shot":
            torch.ops.symm_mem.one_shot_all_reduce_copy_out(b, t, "sum", name, t)
            return t
        b.copy_(t)
        if kind == "two_shot":
            torch.ops.symm_mem.two_shot_all_reduce_(b, "sum", name)
        else:
            torch.ops.symm_mem.multimem_all_reduce_(b, "sum", name)
        t.copy_(b)
        return t

    grp._all_reduce_ = ar


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--graphs", default="auto", type=lambda s: {"true": True, "false": False}.get(s, s))
    ap.add_argument("--layer-split", action="store_true")
    ap.add_argument("--profile", type=int, default=0, help="new tokens of a profiled run (0: none)")
    ap.add_argument("--trace", default="", help="chrome trace path of the profiled run (rank 0)")
    ap.add_argument("--ar", default="nccl", choices=("nccl", "one_shot", "two_shot", "multimem"),
                    help="all-reduce of tensors up to 16M elements (monkeypatched kvt.dist.group._all_reduce_)")
    ap.add_argument("--sync-steps", action="store_true", help="synchronize after every graph replay (GPU idle "
                    "between steps, as when the host is the bottleneck)")
    ap.add_argument("--variants", default="", help="comma list of <ar>[:sync] timed one after the other on one load "
                    "(overrides --ar / --sync-steps)")
    ap.add_argument("--cprofile", action="store_true", help="cProfile rank 0's host during the last variant")
    args = ap.parse_args()

    from kvt.config.load import load_globals
    from kvt.dist import tp
    from kvt.engine import padded
    from kvt.pipeline.tensor_parallel import join

    join()
    variants = [v.split(":") for v in args.variants.split(",")] if args.variants else \
        [[args.ar] + (["sync"] if args.sync_steps else [])]
    mode = [variants[0][0]]
    if any(v[0] != "nccl" for v in variants) and tp.world > 1:
        _patch_all_reduce(mode)
    t0 = time.perf_counter()
    _, a = _load(args.model, "bfloat16", args.layer_split)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    timers: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    replays: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    orig_fill = padded.PaddedEngine._fill

    def fill(self, *a_, **k_):  # noqa: ANN001, ANN002, ANN003, ANN202
        torch.cuda.synchronize()
        s = time.perf_counter()
        out = orig_fill(self, *a_, **k_)
        torch.cuda.synchronize()
        timers["fill_s"] += time.perf_counter() - s
        counts["fills"] += 1
        return out

    padded.PaddedEngine._fill = fill
    orig_cb, orig_ce = torch.cuda.CUDAGraph.capture_begin, torch.cuda.CUDAGraph.capture_end
    cap_t: list[float] = []

    def cb(self, *a_, **k_):  # noqa: ANN001, ANN002, ANN003, ANN202
        cap_t.append(time.perf_counter())
        return orig_cb(self, *a_, **k_)

    def ce(self, *a_, **k_):  # noqa: ANN001, ANN002, ANN003, ANN202
        out = orig_ce(self, *a_, **k_)
        timers["capture_s"] += time.perf_counter() - cap_t.pop()
        counts["captures"] += 1
        return out

    torch.cuda.CUDAGraph.capture_begin, torch.cuda.CUDAGraph.capture_end = cb, ce
    orig_replay = torch.cuda.CUDAGraph.replay
    record, sync = [False], [False]

    prof_box: list = []

    def replay(self):  # noqa: ANN001, ANN202
        if prof_box and not prof_box[1]:   # the profiled run: start at its first decode step (prefill excluded)
            torch.cuda.synchronize()
            prof_box[0].start()
            prof_box[1] = True
        if not record[0]:
            return orig_replay(self)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        h = time.perf_counter()
        orig_replay(self)
        timers["replay_host_s"] += time.perf_counter() - h
        e1.record()
        replays.append((e0, e1))
        if sync[0]:
            torch.cuda.synchronize()
        return None

    torch.cuda.CUDAGraph.replay = replay

    g = torch.Generator().manual_seed(0)
    hi = min(len(a.tok), 100_000)
    rows = [torch.randint(1000, hi, (args.prompt_len,), generator=g).tolist() for _ in range(args.rows)]

    def run(new: int, prefix: str) -> tuple[float, dict]:
        out: dict[str, list[int]] = {}
        eng = padded.PaddedEngine(a, loop=load_globals().loop, slots="auto", cuda_graphs=args.graphs)
        torch.cuda.synchronize()
        s = time.perf_counter()
        eng.generate(_requests(rows, new, prefix), lambda r: out.__setitem__(r.row_id, list(r.ids)),
                     done=frozenset())
        torch.cuda.synchronize()
        import hashlib

        digest = hashlib.sha256(json.dumps(sorted((k[1:], v) for k, v in out.items())).encode()).hexdigest()[:16]
        return time.perf_counter() - s, dict(eng.stats) | {"tokens": sum(len(v) for v in out.values()),
                                                           "tokens_sha": digest}

    run(args.new, "w")   # warm-up: compile, kernel checks, allocator
    for v in variants:
        mode[0], sync[0] = v[0], "sync" in v[1:]
        timers.clear()
        counts.clear()
        replays.clear()
        record[0] = True
        cp = None
        if args.cprofile and v is variants[-1] and tp.is_main:
            import cProfile

            cp = cProfile.Profile()
            cp.enable()
        wall, stats = run(args.new, "d")
        if cp is not None:
            import pstats

            cp.disable()
            pstats.Stats(cp).sort_stats("tottime").print_stats(25)
        record[0] = False
        torch.cuda.synchronize()
        rep_ms = sorted(e0.elapsed_time(e1) for e0, e1 in replays)
        res: dict[str, object] = {
            "model": args.model, "tp": tp.world, "ar": mode[0], "sync_steps": sync[0],
            "load1": open("/proc/loadavg").read().split()[0], "layer_split": args.layer_split,
            "load_s": round(load_s, 1), "rows": args.rows, "prompt_len": args.prompt_len, "new": args.new,
            "wall_s": round(wall, 3), "tok_per_s_incl_prefill": round(stats["tokens"] / wall, 1), "stats": stats,
            "fill_s": round(timers["fill_s"], 3), "capture_s": round(timers["capture_s"], 3),
            "replay_host_ms": round(1000 * timers["replay_host_s"] / max(1, len(replays)), 3),
        }
        dec = wall - timers["fill_s"] - timers["capture_s"]
        res["decode_s"] = round(dec, 3)
        res["decode_ms_per_step"] = round(1000 * dec / max(1, stats["steps"]), 3)
        res["decode_tok_per_s"] = round(stats["live_row_steps"] / dec, 1)
        if rep_ms:
            res["replay_gpu_ms"] = {"n": len(rep_ms), "median": round(rep_ms[len(rep_ms) // 2], 3),
                                    "p10": round(rep_ms[len(rep_ms) // 10], 3),
                                    "p90": round(rep_ms[9 * len(rep_ms) // 10], 3),
                                    "sum_s": round(sum(rep_ms) / 1000, 3)}
        if tp.is_main:
            print("RESULT " + json.dumps(res, default=str), flush=True)
    res = {}
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        prof_box[:] = [prof, False]
        pw, pstats = run(args.profile, "p")
        prof.stop()
        prof_box.clear()
        cat: dict[str, float] = defaultdict(float)
        top: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        for ev in prof.events():
            if ev.device_type == torch.autograd.DeviceType.CUDA and not (ev.name.startswith("## ")
                                                                         or ev.name == "nccl:all_reduce"):
                us = ev.device_time_total if hasattr(ev, "device_time_total") else ev.cuda_time_total
                cat[_category(ev.name)] += us
                top[ev.name][0] += us
                top[ev.name][1] += 1
        n_steps = max(1, pstats["steps"])
        res["profile_ms_per_step"] = {k: round(v / 1000 / n_steps, 3) for k, v in sorted(cat.items(),
                                                                                       key=lambda kv: -kv[1])}
        res["profile"] = {"new": args.profile, "wall_s": round(pw, 3), "steps": pstats["steps"],
                          "gpu_ms_by_category": {k: round(v / 1000, 1) for k, v in sorted(cat.items(),
                                                                                         key=lambda kv: -kv[1])},
                          "top_kernels": [(n[:90], round(v[0] / 1000 / n_steps, 3), round(v[1] / n_steps, 1),
                                           round(v[0] / max(1, v[1]), 1)) for n, v in
                                          sorted(top.items(), key=lambda kv: -kv[1][0])[:25]]}
        if args.trace and tp.is_main:
            prof.export_chrome_trace(args.trace)
    if tp.is_main and res:
        print("PROFILE " + json.dumps(res, default=str), flush=True)
    tp.shutdown()


if __name__ == "__main__":
    main()
