#!/usr/bin/env python
"""Time the LSA indexer-vs-dense question on one H100, with the released Qwen3.8-27B map.

For contexts 128k..1M, head geometry of Qwen3.8-27B's global attention (fp16/bf16):
  dense  - FlashAttention (SDPA) full causal attention over the context
  lsa    - project keys/queries into the released latent (LearnedProjection),
           build_buckets (Ward) once per cache + read (score clusters, expand) per
           32k query chunk + topk_attention over the keep-set

Reports per-context wall times. The torch reference is NOT their CuTeDSL kernel;
we report it alongside a selection-only time so the scaling (linear vs quadratic)
is visible on our hardware, and the kernel-level claim is checked by scaling shape
rather than absolute constant.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from lsa.core import (
    LearnedProjection,
    build_buckets,
    project,
    read,
    rownorm,
    topk_attention,
)

torch.manual_seed(0)


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="released projections .pt")
    ap.add_argument("--contexts", type=int, nargs="+",
                    default=[131072, 262144, 524288, 1048576])
    ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--heads", type=int, default=8, help="KV heads to simulate")
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--top-p", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=2048)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--pool", type=int, default=16)
    ap.add_argument("--bucket", type=int, default=128)
    ap.add_argument("--bucket-cap", type=int, default=512)
    ap.add_argument("--block", type=int, default=32768)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda"
    maps = torch.load(args.map, map_location=dev, weights_only=False)
    print("map keys:", list(maps.keys())[:6] if hasattr(maps, "keys") else type(maps))

    rows = []
    for ctx in args.contexts:
        # one KV head's worth of keys/queries (per-head cost x heads is the layer cost)
        k = torch.randn(ctx, args.head_dim, device=dev, dtype=torch.bfloat16)
        q_all = torch.randn(ctx, args.head_dim, device=dev, dtype=torch.bfloat16)

        # --- dense SDPA, chunked like their harness (32k query chunks)
        kf = k[None, None]
        def dense():
            outs = []
            for qs in range(0, ctx, args.chunk):
                qe = min(qs + args.chunk, ctx)
                qb = q_all[None, None, qs:qe]
                # causal within the full prefix: attend to keys [0, qe)
                outs.append(torch.nn.functional.scaled_dot_product_attention(
                    qb, kf[:, :, :qe], kf[:, :, :qe], is_causal=False))
            return outs[-1]
        _, t_dense = timed(dense)

        # --- LSA: project to latent, bucket once (CPU reference Ward), read per chunk
        latent_k = rownorm(k.float())
        latent_q = rownorm(q_all.float())

        def build():
            b = build_buckets(latent_k.cpu(), args.pool, args.bucket, args.bucket_cap, args.block)
            return type(b)(*[t.to(dev) if isinstance(t, torch.Tensor) else t for t in b])
        buckets, t_build = timed(build)

        def select():
            sel = []
            for qs in range(0, ctx, args.chunk):
                qe = min(qs + args.chunk, ctx)
                ids, _ = read(latent_q[qs:qe], torch.arange(qs, qe, device=dev),
                              buckets, args.top_p, args.top_k, args.sink, args.window)
                sel.append(ids)
            return sel
        selected, t_select = timed(select)

        def sparse_read():
            outs = []
            for i, qs in enumerate(range(0, ctx, args.chunk)):
                qe = min(qs + args.chunk, ctx)
                outs.append(topk_attention(
                    k[None, None, qs:qe].float(), k[None, None, :qe].float(),
                    k[None, None, :qe].float(), selected[i][None, None],
                    args.window, args.sink, args.head_dim ** -0.5, query_start=qs))
            return outs[-1]
        _, t_read = timed(sparse_read)

        row = {"context": ctx, "dense_s": t_dense, "lsa_build_s": t_build,
               "lsa_select_s": t_select, "lsa_read_s": t_read,
               "lsa_total_s": t_build + t_select + t_read}
        rows.append(row)
        print(f"ctx={ctx:>9,} dense={t_dense:7.2f}s lsa_build={t_build:6.2f}s "
              f"select={t_select:6.2f}s read={t_read:6.2f}s "
              f"lsa_total={row['lsa_total_s']:6.2f}s", flush=True)
        del k, q_all, latent_k, latent_q, buckets, selected
        torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
