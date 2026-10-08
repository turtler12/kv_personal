#!/usr/bin/env python3
"""Position-drift diagnostic (1006 sweep): per-absolute-position reconstruction error of fitted maps.

Hypothesis: the RoPE-stripped source K/V content drifts with absolute position, so a map fit on docs
of length L reconstructs the target cache well for positions < L and poorly beyond. Test (no fitting):
take long FineWeb text (the 32k contexts of the needle2 SCREENING rows -- FineWeb haystacks from row
200k; used only as text, nothing is selected on it), capture both models' content caches at stride 1,
apply each map, and report relative squared error ||pred-true||^2/||true||^2 (keys and values,
pooled over layers/heads) per position bucket. Prediction: an error cliff near L for a map fit on L.
Writes a markdown table to stdout and /lambda/nfs/OT/kvt/plots/posdrift_<A>-<B>.png.
usage: python tools/pos_drift.py --pair 1.7B-4B --cfgs ridge ridge4k ridge8k ridge16k hf_d50 hf4k_d50 --docs 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

EDGES = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def main() -> None:
    import torch

    from kvt import store
    from kvt.benchmarks.needle2 import _path as needle2_path
    from kvt.calibration import CALIBRATIONS, capture_content_cache
    from kvt.decode import empty_cuda
    from kvt.mapper import load_mapper_artifact, map_source_cache_to_target_cache
    from kvt.registry import load_model
    from sweep1006 import parse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="1.7B-4B")
    ap.add_argument("--cfgs", nargs="+", default=["ridge", "ridge4k"])
    ap.add_argument("--docs", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    a, b = args.pair.split("-")

    rows = [r for r in json.loads(needle2_path().read_text())["rows"]
            if r["split"] == "screen" and r["length"] == 32768][: args.docs]
    src = load_model(a, device=args.device, dtype="bfloat16")
    toks = [src.tokenizer.encode(r["context"], add_special_tokens=False)[:32768] for r in rows]
    sk, sv = capture_content_cache(src.model, toks, stride=1, dtype="bfloat16")   # [L,1,H,S,D] CPU
    del src; empty_cuda()
    tgt = load_model(b, device=args.device, dtype="bfloat16")
    tk, tv = capture_content_cache(tgt.model, toks, stride=1, dtype="bfloat16")
    del tgt; empty_cuda()
    seqlens = [len(t) for t in toks]
    pos = np.concatenate([np.arange(n) for n in seqlens])            # absolute position of each column
    bucket = np.digitize(pos, EDGES[1:-1])                             # 0..len(EDGES)-2

    results = {}
    for cfg in args.cfgs:
        c = parse(cfg)
        spec = CALIBRATIONS[c["calib"]]
        sel = store.selection_path(a, b, lam=0.01, stride=spec.capture_stride, standardize=False,
                                   calib_key=spec.key(), method=c["method"])
        if not sel.exists():
            print(f"skip {cfg}: no selected mapper"); continue
        art = load_mapper_artifact(json.loads(sel.read_text())["selected_path"], device=args.device)
        num = {k: np.zeros(len(EDGES) - 1) for k in ("K", "V")}
        den = {k: np.zeros(len(EDGES) - 1) for k in ("K", "V")}
        off = 0
        for n in seqlens:  # map one doc at a time (positions restart at 0 per doc)
            src_layers = tuple((sk[l][:, :, off:off + n].to(args.device), sv[l][:, :, off:off + n].to(args.device))
                               for l in range(sk.shape[0]))
            mapped = map_source_cache_to_target_cache(src_layers, art, positions=torch.arange(n, device=args.device),
                                                      source_rope=None, target_rope=None)
            bkt = torch.as_tensor(bucket[off:off + n], device=args.device)
            for li, layer in enumerate(mapped):
                for kind, pred, true in (("K", layer.keys, tk[li][:, :, off:off + n]), ("V", layer.values, tv[li][:, :, off:off + n])):
                    true = true.to(args.device).float(); pred = pred.float()
                    err = (pred - true).pow(2).sum(dim=(0, 1, 3))    # per position
                    ref = true.pow(2).sum(dim=(0, 1, 3))
                    for bi in range(len(EDGES) - 1):
                        m = bkt == bi
                        if m.any():
                            num[kind][bi] += float(err[m].sum()); den[kind][bi] += float(ref[m].sum())
            del src_layers, mapped
            off += n
        results[cfg] = {k: (num[k] / np.maximum(den[k], 1e-12)).tolist() for k in ("K", "V")}
        del art; empty_cuda()

    labels = [f"{EDGES[i]//1024 if EDGES[i] >= 1024 else EDGES[i]}{'k' if EDGES[i] >= 1024 else ''}-{EDGES[i+1]//1024}k"
              for i in range(len(EDGES) - 1)]
    for kind in ("K", "V"):
        print(f"\n### relative squared reconstruction error of {kind} by absolute position ({a}→{b}, {len(seqlens)} docs × 32k)\n")
        print("| map | " + " | ".join(labels) + " |"); print("|" + "---|" * (len(labels) + 1))
        for cfg, r in results.items():
            print(f"| {cfg} | " + " | ".join(f"{x:.3f}" for x in r[kind]) + " |")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    mids = [max(EDGES[i], 256) * 1.4 for i in range(len(EDGES) - 1)]
    for ax, kind in zip(axes, ("K", "V")):
        for cfg, r in results.items():
            ax.plot(mids, r[kind], "-o", label=cfg, ms=4)
        ax.set_xscale("log", base=2); ax.set_xticks(mids); ax.set_xticklabels(labels, rotation=30, fontsize=7)
        ax.set_title(f"{kind}: rel. sq. error vs absolute position ({a}→{b})"); ax.grid(True, alpha=0.25); ax.legend(fontsize=8)
    axes[0].set_ylabel("||pred-true||² / ||true||²")
    out = Path("/lambda/nfs/OT/kvt/plots") / f"posdrift_{a}-{b}.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); print(f"\nwrote {out}")
    (Path("/lambda/nfs/OT/kvt/q1006") / f"posdrift_{a}-{b}.json").write_text(json.dumps({"edges": EDGES, "results": results}))


if __name__ == "__main__":
    main()
