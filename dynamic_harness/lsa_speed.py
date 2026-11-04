#!/usr/bin/env python
"""Prefill speed: dense SDPA vs D-LSA flat (training-free) on one GPU, one layer geometry.

Qwen2.5-3B attention geometry (16 q heads, 2 kv heads, head_dim 128), chunked
prefill (8k query chunks against the growing prefix), contexts 32k..512k.

  python -m dynamic_harness.lsa_speed --contexts 32768 131072 262144 524288
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dynamic_harness import lsa_flat


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", type=int, nargs="+",
                    default=[32768, 65536, 131072, 262144, 524288])
    ap.add_argument("--q-heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda"
    rows = []
    for ctx in args.contexts:
        q = torch.randn(1, args.q_heads, ctx, args.head_dim, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, args.kv_heads, ctx, args.head_dim, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, args.kv_heads, ctx, args.head_dim, device=dev, dtype=torch.bfloat16)

        def chunked(enabled: bool) -> None:
            lsa_flat.CFG["enabled"] = enabled
            for qs in range(0, ctx, args.chunk):
                qe = min(qs + args.chunk, ctx)
                # causal chunked prefill: queries [qs:qe] against keys [0:qe]
                lsa_flat.lsa_flat_attention(
                    None, q[:, :, qs:qe], k[:, :, :qe], v[:, :, :qe], None,
                    scaling=args.head_dim ** -0.5)
            lsa_flat.CFG["enabled"] = False

        # NOTE: dense arm via the same entry (falls through to SDPA)
        t_dense = timed(lambda: chunked(False))
        t_lsa = timed(lambda: chunked(True))
        row = {"context": ctx, "dense_s": t_dense, "lsa_flat_s": t_lsa,
               "speedup": t_dense / t_lsa}
        rows.append(row)
        print(f"ctx={ctx:>8,} dense={t_dense:7.2f}s lsa_flat={t_lsa:7.2f}s "
              f"speedup={row['speedup']:.2f}x", flush=True)
        del q, k, v
        torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
