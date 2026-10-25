"""All-reduce microbenchmark for decode-sized messages (round-7 perf scout; not a pytest module). Under ``torchrun``:
for each ``[rows, hidden]`` bf16 message, ``--n`` back-to-back in-place SUM all-reduces captured in ONE CUDA graph (as a
graphed decode step runs them), us per all-reduce, for NCCL and for torch's symmetric-memory kernels
(``torch.ops.symm_mem.one_shot_all_reduce`` / ``two_shot_all_reduce_`` / ``multimem_all_reduce_``, NVLink P2P / NVLS),
plus each kernel's max abs difference from NCCL and whether every rank holds bit-identical results."""

from __future__ import annotations

import argparse
import json

import torch
import torch.distributed as dist


def _graph_us(fn, n: int) -> float:  # noqa: ANN001
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    reps = 20
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (reps * n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,8,32,64")
    ap.add_argument("--hidden", default="5120,12288")
    ap.add_argument("--n", type=int, default=176)
    args = ap.parse_args()
    import torch.distributed._symmetric_memory as symm_mem

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    group = dist.group.WORLD.group_name
    symm_mem.enable_symm_mem_for_group(group)
    out = []
    for h in map(int, args.hidden.split(",")):
        for r in map(int, args.rows.split(",")):
            g = torch.Generator(device=dev).manual_seed(1000 + rank)
            x0 = torch.randn(r, h, device=dev, dtype=torch.bfloat16, generator=g)
            ref = x0.clone()
            dist.all_reduce(ref)
            row = {"rows": r, "hidden": h, "world": world}
            x = x0.clone()
            row["nccl_us"] = round(_graph_us(lambda x=x: dist.all_reduce(x), args.n), 2)
            buf = symm_mem.empty(r, h, device=dev, dtype=torch.bfloat16)
            symm_mem.rendezvous(buf, group)
            ops = {"one_shot": lambda b=buf: torch.ops.symm_mem.one_shot_all_reduce(b, "sum", group),
                   "two_shot": lambda b=buf: torch.ops.symm_mem.two_shot_all_reduce_(b, "sum", group),
                   "multimem": lambda b=buf: torch.ops.symm_mem.multimem_all_reduce_(b, "sum", group)}
            for name, op in ops.items():
                try:
                    buf.copy_(x0)
                    got = op()
                    got = buf if got is None else got
                    torch.cuda.synchronize()
                    dist.barrier()
                    diff = (got.float() - ref.float()).abs().max().item()
                    allg = [torch.empty_like(got) for _ in range(world)]
                    dist.all_gather(allg, got.contiguous())
                    same = all(torch.equal(allg[0], t) for t in allg)

                    def call(op=op, b=buf, x=x0) -> None:   # noqa: ANN001
                        b.copy_(x)                         # the step's partial product lands in the buffer
                        op()

                    us = _graph_us(call, args.n)
                    cp = _graph_us(lambda b=buf, x=x0: b.copy_(x), args.n)
                    row[f"{name}_us"] = round(us, 2)
                    row[f"{name}_minus_copy_us"] = round(us - cp, 2)
                    row[f"{name}_maxdiff_vs_nccl"] = diff
                    row[f"{name}_ranks_identical"] = same
                except Exception as e:   # noqa: BLE001
                    row[f"{name}_err"] = str(e).splitlines()[0][:160]
                dist.barrier()
            out.append(row)
    if rank == 0:
        for row in out:
            print("AR " + json.dumps(row), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
