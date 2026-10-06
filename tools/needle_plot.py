"""Needle retrieval accuracy vs context length for S->S, S->G(ctx), G->G (reads kvt caches only).

    python tools/needle_plot.py --prefill 1.7B --decode 4B --out reports/figures/needle_1.7B-to-4B.png

Accuracy per length with a 95% bootstrap CI over the needle variations, plus paired differences
(S->G - S->S, S->G - G->G) resampling variations; prints a markdown table, writes the PNG.
Transfer rows are filtered to the pair's canonically selected mapper digest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvt import cache as C  # noqa: E402
from kvt import store  # noqa: E402
from kvt.benchmarks import get_specs, load_benchmark_rows  # noqa: E402
from kvt.benchmarks.needle import LENGTHS  # noqa: E402
from kvt.calibration import CALIBRATIONS  # noqa: E402
from kvt.registry import resolve  # noqa: E402

B, RNG = 5000, np.random.default_rng(0)
ARMS = (("S→S", "#2a78d6", "o"), ("S→G (ctx)", "#eb6834", "s"), ("G→G", "#1baf7a", "^"))


def correct(path: Path, want: dict) -> dict[str, float]:
    rows = json.loads(path.read_text()).values() if path.exists() else []
    return {r["components"]["exact_id"]: float(r["value"]["correct"]) for r in rows
            if all(r["components"].get(k) == v for k, v in want.items())}


def ci(x: np.ndarray) -> tuple[float, float]:
    boots = x[RNG.integers(0, len(x), (B, len(x)))].mean(1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="4B")
    ap.add_argument("--out", default="needle.png")
    args = ap.parse_args()
    calib = CALIBRATIONS["fineweb-1k"]
    sel = json.loads(store.selection_path(args.prefill, args.decode, lam=0.01, stride=calib.capture_stride,
                                          standardize=False, calib_key=calib.key()).read_text())
    pa, pb = resolve(args.prefill), resolve(args.decode)
    series = {name: [] for name, _, _ in ARMS}
    print("| context | n | S→S | S→G (ctx) | G→G | S→G − S→S | S→G − G→G |\n|---|---|---|---|---|---|---|")
    for length in LENGTHS:
        spec = get_specs([f"needle_{length // 1024}k"])[0]
        ids = [r.exact_id for r in load_benchmark_rows(spec)]
        base = {"benchmark": spec.name, "dtype": "bfloat16", "prefill": "amortized-ctx-v1"}
        ss = correct(C.native_cache(args.prefill, spec.name).path, {**base, "arm": "native", "model_id": pa.model_id})
        gg = correct(C.native_cache(args.decode, spec.name).path, {**base, "arm": "native", "model_id": pb.model_id})
        sg = correct(C.transfer_cache(args.prefill, args.decode, spec.name).path,
                     {**base, "arm": "A->B(ctx)", "mapper_digest": sel["selected_digest"]})
        ids = [i for i in ids if i in ss and i in gg and i in sg]
        S, T, G = (np.array([d[i] for i in ids]) for d in (ss, sg, gg))
        cells = []
        for name, x in zip(series, (S, T, G)):
            lo, hi = ci(x)
            series[name].append((length, x.mean(), lo, hi))
            cells.append(f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]")
        diffs = []
        for d in (T - S, T - G):
            lo, hi = ci(d)
            diffs.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" ✗" if hi < 0 else " ✓" if lo > 0 else ""))
        print(f"| {length // 1024}k | {len(ids)} | " + " | ".join(cells + diffs) + " |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#1f1f1e", "#6b6a64", "#e4e3dd", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200, facecolor=surface)
    ax.set_facecolor(surface)
    offsets = {"S→S": -0.06, "S→G (ctx)": 0.0, "G→G": 0.06}  # dodge in log2-x so CI bars don't overlap
    # end labels: spread apart where lines end at (nearly) the same accuracy
    ends = sorted(((series[n][-1][1], n) for n, _, _ in ARMS), reverse=True)
    label_y, prev = {}, None
    for y, n in ends:
        y = y if prev is None else min(y, prev - 0.07)
        label_y[n], prev = y, y
    for name, color, marker in ARMS:
        pts = series[name]
        xs = [np.log2(p[0]) + offsets[name] for p in pts]
        ys = [p[1] for p in pts]
        err = [[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]
        ax.errorbar(xs, ys, yerr=err, color=color, marker=marker, markersize=7, linewidth=2,
                    elinewidth=1.2, capsize=3, markeredgecolor=surface, markeredgewidth=1.5, label=name, zorder=3)
        ax.annotate(name, (xs[-1] + 0.15, label_y[name]), va="center", fontsize=9, color=ink,
                    annotation_clip=False)
    ax.axhline(0.1, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("chance (0.1)", (np.log2(32768) + 0.15, 0.1), va="bottom", fontsize=8, color=muted)
    ax.set_xticks([np.log2(x) for x in LENGTHS], [f"{x // 1024}k" for x in LENGTHS])
    ax.set_xlim(np.log2(1024) - 0.4, np.log2(32768) + 1.3)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Context length (tokens)", color=ink)
    ax.set_ylabel("Needle retrieval accuracy", color=ink)
    ax.set_title(f"Needle retrieval vs context length — Qwen3 {args.prefill} (S) → {args.decode} (G)\n"
                 f"10 needles per length · 95% bootstrap CI · S→G: {args.prefill} prefills the document, "
                 f"{args.decode} answers", fontsize=9.5, color=ink, loc="left")
    ax.grid(axis="y", color=grid, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), frameon=False, fontsize=9)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=surface)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
