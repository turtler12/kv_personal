"""Skinny-GEMM microbenchmark of the decode step's local projections (round-7 perf scout; not a pytest module). One GPU:
for each ``[rows, in] x [out, in]^T`` bf16 shape of a TP rank's layer (Mistral-128B TP4, Qwen3-32B TP2), ``--n``
back-to-back products captured in a CUDA graph (weights rotated over several copies so L2 never holds them), us per
GEMM and the weight-read bandwidth, for ``F.linear`` on the row-major weight (today), the same with the cuBLASLt
backend, and ``x @ W^T`` on a pre-transposed [in, out] copy; a weight-sized ``copy_`` gives the device's streaming
bandwidth for reference. Max abs difference of each variant's output from today's."""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F  # noqa: N812

SHAPES = {"mistral128b_tp4": {"qkv": (12288, 3584), "o": (3072, 12288), "gate": (12288, 7168),
                              "gate_up": (12288, 14336), "down": (7168, 12288), "lm_head": (12288, 131072)},
          "qwen32b_tp2": {"qkv": (5120, 5120), "o": (4096, 5120), "gate": (5120, 12800), "gate_up": (5120, 25600),
                          "down": (12800, 5120), "lm_head": (5120, 151936)}}


def _us(fn, n: int) -> float:  # noqa: ANN001
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (5 * n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--copies", type=int, default=4)
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = []
    for model, shapes in SHAPES.items():
        for name, (k, n) in shapes.items():
            ws = [torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(args.copies)]
            wts = [w.t().contiguous() for w in ws]
            x = torch.randn(args.rows, k, device=dev, dtype=torch.bfloat16)
            it = {"i": 0}

            def nxt(lst):  # noqa: ANN001, ANN202
                it["i"] = (it["i"] + 1) % len(lst)
                return lst[it["i"]]

            byts = n * k * 2
            row = {"model": model, "proj": name, "in": k, "out": n}
            ref = F.linear(x, ws[0])
            torch.backends.cuda.preferred_blas_library("cublas")
            row["linear_us"] = _us(lambda: F.linear(x, nxt(ws)), args.n)
            torch.backends.cuda.preferred_blas_library("cublaslt")
            row["linear_lt_us"] = _us(lambda: F.linear(x, nxt(ws)), args.n)
            row["linear_lt_maxdiff"] = (F.linear(x, ws[0]) - ref).abs().max().item()
            torch.backends.cuda.preferred_blas_library("cublas")
            row["xwt_us"] = _us(lambda: x @ nxt(wts), args.n)
            row["xwt_maxdiff"] = (x @ wts[0] - ref).abs().max().item()
            dst = torch.empty_like(ws[0])
            row["copy_us"] = _us(lambda: dst.copy_(nxt(ws)), max(4, args.n // 4)) / 2   # read + write: per read
            for key in ("linear_us", "linear_lt_us", "xwt_us", "copy_us"):
                row[key.replace("_us", "_tbs")] = round(byts / row[key] / 1e6, 2)
                row[key] = round(row[key], 1)
            out.append(row)
            print("GEMM " + json.dumps(row), flush=True)
            del ws, wts, dst
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
