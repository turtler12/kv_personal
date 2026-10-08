#!/usr/bin/env python3
"""Learned-stage n_docs sweep plots for one or more transfer pairs (default 1.7B->4B).

n_docs = documents in each method's LEARNED stage, all FineWeb at 1024-token context:
  HeteroFold-1k: attention-calibration docs (--attn-cal-train N) on the fineweb-1k Recolor base
  KVLingo-1k:    self-distillation docs (--distill-docs N) on the fineweb-1k relative-depth ridge base
The closed-form base is always fit on the standard fineweb-1k 50 docs; a non-default n lives under
its own store-key preset fineweb-1k-docs<N> (same base docs). Ridge (closed-form only, 50 docs) and
HeteroFold-4k (50 docs at 4k context) are single reference points.

QA benchmarks -> <bench>_<A>-<B>_ntrain_sweep.png: A->B accuracy vs n_docs, with the native S->S /
G->G accuracies as horizontal lines. Needle -> needle_<A>-<B>_ntrain_sweep.png, two panels: accuracy
vs context length (one line per method x n_docs) and pooled needle accuracy vs n_docs.
Reads whatever caches exist; missing points are skipped.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_plot import ci, native_vals, transfer_vals  # noqa: E402

# label, method, {n_docs: calibration preset}, colour, marker
SERIES = [
    ("Ridge", "ridge", {50: "fineweb-1k"}, "#eb6834", "s"),
    ("HeteroFold-1k", "heterofold",
     {50: "fineweb-1k", 200: "fineweb-1k-docs200", 500: "fineweb-1k-docs500"}, "#b5179e", "o"),
    ("HeteroFold-4k", "heterofold", {50: "fineweb-4k"}, "#118ab2", "X"),
    ("KVLingo-1k", "ridge_distill",
     {200: "fineweb-1k", 500: "fineweb-1k-docs500", 1000: "fineweb-1k-docs1000"}, "#1b9e77", "D"),
]
NS = [50, 200, 500, 1000]
NEEDLE = [("needle_1k", 1), ("needle_2k", 2), ("needle_4k", 4), ("needle_8k", 8),
          ("needle_16k", 16), ("needle_32k", 32)]
LINESTYLES = [":", "--", "-"]


def qa_plot(name: str, split: bool, a: str, b: str, out_dir: Path) -> None:
    bench_key = f"{name}_abcd" if split else name
    base_arm = "A->B(ctx)" if split else "A->B"
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    for model, shade, tag in ((a, "0.55", "S→S"), (b, "0.15", "G→G")):
        v = native_vals(model, bench_key, split)
        if len(v):
            ax.axhline(v.mean(), ls="--", color=shade, lw=1.3)
            ax.text(NS[-1] * 1.08, v.mean(), f"{tag} ({model}) {v.mean():.3f}", va="center",
                    fontsize=8, color=shade)
    drew = False
    for label, method, pts, color, marker in SERIES:
        xs, ys, lo, hi = [], [], [], []
        for n, calib in sorted(pts.items()):
            v = transfer_vals(a, b, method, calib, bench_key, base_arm, split)
            if not len(v):
                continue
            m = float(v.mean()); l, h = ci(v)
            xs.append(n); ys.append(m); lo.append(m - l); hi.append(h - m)
        if not xs:
            continue
        drew = True
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=("-" if len(xs) > 1 else "") + marker, ms=7,
                    color=color, ecolor=color, capsize=3, label=label, alpha=0.95)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7,
                        color=color)
    ax.set_xscale("log")
    ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.set_xlim(40, NS[-1] * 1.9)
    ax.set_xlabel("n_docs in the learned stage (FineWeb, 1024-tok context)")
    ax.set_ylabel(f"A→B accuracy ({'ctx' if split else 'full'})")
    ax.set_title(f"{name}: {a}→{b} transfer vs n_docs")
    ax.grid(True, alpha=0.25)
    if drew:
        ax.legend(loc="best", fontsize=8)
    out = out_dir / f"{name}_{a}-{b}_ntrain_sweep.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


def needle_plot(a: str, b: str, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    lens = [l for _, l in NEEDLE]
    for model, shade, tag in ((a, "0.55", "S→S"), (b, "0.15", "G→G")):
        per = [native_vals(model, k, True) for k, _ in NEEDLE]
        ys = [float(v.mean()) if len(v) else np.nan for v in per]
        ax1.plot(lens, ys, "-", color=shade, lw=2, label=f"{tag} ({model})")
        pooled = np.concatenate([v for v in per if len(v)]) if any(len(v) for v in per) else np.array([])
        if len(pooled):
            ax2.axhline(pooled.mean(), ls="--", color=shade, lw=1.3)
            ax2.text(NS[-1] * 1.08, pooled.mean(), f"{tag} {pooled.mean():.2f}", va="center",
                     fontsize=8, color=shade)
    for label, method, pts, color, marker in SERIES:
        xs, ys, lo, hi = [], [], [], []
        items = sorted(pts.items())
        for rank, (n, calib) in enumerate(items):
            per = [transfer_vals(a, b, method, calib, k, "A->B(ctx)", True) for k, _ in NEEDLE]
            if not any(len(v) for v in per):
                continue
            curve = [float(v.mean()) if len(v) else np.nan for v in per]
            ls = LINESTYLES[min(rank + (3 - len(items)), 2)] if len(items) > 1 else "-"
            ax1.plot(lens, curve, ls, marker=marker, ms=5, color=color, lw=1.8,
                     label=f"{label} n={n}")
            pooled = np.concatenate([v for v in per if len(v)])
            m = float(pooled.mean()); l, h = ci(pooled)
            xs.append(n); ys.append(m); lo.append(m - l); hi.append(h - m)
        if xs:
            ax2.errorbar(xs, ys, yerr=[lo, hi], fmt=("-" if len(xs) > 1 else "") + marker, ms=7,
                         color=color, ecolor=color, capsize=3, label=label)
            for x, y in zip(xs, ys):
                ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(6, 4),
                             fontsize=7, color=color)
    ax1.axhline(0.1, ls=":", color="0.6", lw=1)
    ax1.set_xscale("log", base=2); ax1.set_xticks(lens); ax1.set_xticklabels([f"{l}k" for l in lens])
    ax1.set_xlabel("context length (tokens)"); ax1.set_ylabel("needle retrieval accuracy (ctx arm)")
    ax1.set_title(f"needle {a}→{b}: accuracy vs context length"); ax1.set_ylim(-0.03, 1.05)
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower left", fontsize=7, ncol=2)
    ax2.set_xscale("log"); ax2.set_xticks(NS); ax2.set_xticklabels([str(n) for n in NS])
    ax2.set_xlim(40, NS[-1] * 1.9); ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("n_docs in the learned stage (FineWeb, 1k ctx)")
    ax2.set_ylabel("pooled needle accuracy (all lengths)")
    ax2.set_title("pooled over 1k–32k"); ax2.grid(True, alpha=0.25); ax2.legend(loc="best", fontsize=8)
    out = out_dir / f"needle_{a}-{b}_ntrain_sweep.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.environ.get("KVT_PLOT_ROOT", "/lambda/nfs/OT/kvt/plots"))
    ap.add_argument("--pairs", nargs="*", default=["1.7B-4B"])
    ap.add_argument("--short", nargs="*", default=["hellaswag", "piqa", "arc_challenge"])
    ap.add_argument("--long", nargs="*", default=["quality", "contractnli", "bamboo_paperqa_16k"])
    ap.add_argument("--no-needle", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for pair in args.pairs:
        a, b = pair.split("-")
        if not args.no_needle:
            needle_plot(a, b, out_dir)
        for name in args.short:
            qa_plot(name, False, a, b, out_dir)
        for name in args.long:
            qa_plot(name, True, a, b, out_dir)


if __name__ == "__main__":
    main()
