"""What NCCL puts into a captured CUDA graph (round-7 perf scout; not a pytest module). Under ``torchrun``: capture 4
in-place all-reduces of a [32, 12288] bf16 tensor (thread-local capture, as the engine), dump the graph as DOT
(``CUDAGraph.debug_dump``) and print rank 0's node-type counts, then time 176 back-to-back all-reduces in one graph and
the same graph replayed while ``--burn`` busy Python threads load this process's CPUs (host-callback latency)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import threading
import time

import torch
import torch.distributed as dist


def _time(g: torch.cuda.CUDAGraph, reps: int = 10) -> float:
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--burn", type=int, default=0)
    args = ap.parse_args()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    x = torch.randn(32, 12288, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    g.enable_debug_mode()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(4):
            dist.all_reduce(x)
    path = os.path.join(args.out, f"graph_r{rank}_mix{os.environ.get('NCCL_GRAPH_MIXING_SUPPORT', 'default')}.dot")
    g.debug_dump(path)
    kinds = collections.Counter()
    with open(path) as f:
        for line in f:
            m = re.search(r'label="\{?([A-Z_]+)', line)
            if m:
                kinds[m.group(1)] += 1
    g176 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g176, capture_error_mode="thread_local"):
        for _ in range(176):
            dist.all_reduce(x)
    g176.replay()
    torch.cuda.synchronize()
    quiet = _time(g176)
    stop = [False]

    def burn() -> None:
        while not stop[0]:
            sum(i * i for i in range(10_000))

    threads = [threading.Thread(target=burn, daemon=True) for _ in range(args.burn)]
    for t in threads:
        t.start()
    time.sleep(0.5)
    busy = _time(g176) if args.burn else None
    stop[0] = True
    if rank == 0:
        print("NODES " + json.dumps({"mixing": os.environ.get("NCCL_GRAPH_MIXING_SUPPORT", "default"),
                                     "node_kinds_4_allreduces": dict(kinds),
                                     "us_per_allreduce_quiet": round(quiet * 1e3 / 176, 2),
                                     "us_per_allreduce_cpu_busy": None if busy is None else round(busy * 1e3 / 176, 2),
                                     "burn_threads": args.burn}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
