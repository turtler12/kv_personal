"""All-reduce micro-benchmark inside a CUDA graph (tp-perf1 scout; not a pytest module). Under ``torchrun``: per
backend, a graph of ``--n`` (elementwise op -> all-reduce) pairs on a ``[rows, hidden]`` bf16 tensor, timed per
replay; plus whether every rank gets bitwise the same result and its max difference from NCCL's."""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=12288)
    ap.add_argument("--n", type=int, default=176)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", local)
    import torch.distributed._symmetric_memory as symm

    group = dist.group.WORLD.group_name
    numel = args.rows * args.hidden
    buf = symm.empty(numel, dtype=torch.bfloat16, device=dev)
    symm.rendezvous(buf, group)
    g = torch.Generator(device=dev).manual_seed(1234 + rank)
    x0 = torch.randn(args.rows, args.hidden, generator=g, device=dev, dtype=torch.bfloat16)

    def nccl(x: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(x)
        return x

    def one_shot(x: torch.Tensor) -> torch.Tensor:
        torch.ops.symm_mem.one_shot_all_reduce_copy_out(buf[:x.numel()].view_as(x), x, "sum", group, x)
        return x

    def two_shot(x: torch.Tensor) -> torch.Tensor:
        b = buf[:x.numel()].view_as(x)
        b.copy_(x)
        torch.ops.symm_mem.two_shot_all_reduce_(b, "sum", group)
        x.copy_(b)
        return x

    def multimem(x: torch.Tensor) -> torch.Tensor:
        b = buf[:x.numel()].view_as(x)
        b.copy_(x)
        torch.ops.symm_mem.multimem_all_reduce_(b, "sum", group)
        x.copy_(b)
        return x

    ref = nccl(x0.clone())
    for name, fn in (("nccl", nccl), ("one_shot", one_shot), ("two_shot", two_shot), ("multimem", multimem)):
        try:
            once = fn(x0.clone())
            got = [torch.empty_like(once) for _ in range(world)]
            dist.all_gather(got, once)
            same = all(torch.equal(got[0], t) for t in got)
            diff = (once.float() - ref.float()).abs().max().item()
            x = x0.clone()
            for _ in range(3):   # warm-up on a side stream before capture
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    fn(x.mul_(0.5))
                torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                for _ in range(args.n):
                    fn(x.mul_(0.5))
            torch.cuda.synchronize()
            dist.barrier()
            ts = []
            for _ in range(args.iters):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                graph.replay()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            ts.sort()
            med = ts[len(ts) // 2]
            if rank == 0:
                print(f"{name:9s} rows {args.rows} hidden {args.hidden} world {world}: graph {med:.3f} ms / {args.n} "
                      f"= {1000 * med / args.n:.2f} us per (mul + all-reduce); ranks identical {same}; "
                      f"max |diff| vs nccl {diff:.3g}", flush=True)
            del graph
        except Exception as e:   # noqa: BLE001
            if rank == 0:
                print(f"{name:9s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
