"""Needle retrieval accuracy vs context length for S->S, S->G(ctx/full/direct), G->G (reads kvt caches only).

    python tools/needle_plot.py --prefill 1.7B --decode 4B --out reports/figures/needle_1.7B-to-4B.png

Accuracy per length with a 95% bootstrap CI over the needle variations, plus paired differences
(each S->G arm - S->S and - G->G) resampling variations; prints a markdown table, writes the PNG.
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
# fixed entity colors (categorical slots 1-4); S->G full = slot 4 so earlier series keep their hue.
# S->G (direct) = the no-ridge control: A's KV cache copied straight into B (nearest-depth layer
# map, no learned ridge) — bridge="direct"/--include-direct, arm label "A->B(direct)" (full split).
# HeteroFold calibration-length sweep: one ctx line per FineWeb calibration preset. Run
# `kvt learn --map-method heterofold --calibration fineweb-<N>k ...` and this plot auto-adds the
# line (series with no fitted+selected mapper are dropped). All FineWeb -- never a narrow domain.
HETERO_CALIBS = (("h1k", "fineweb-1k", "#b5179e", "P"), ("h2k", "fineweb-2k", "#7209b7", "*"),
                 ("h4k", "fineweb-4k", "#118ab2", "X"), ("h8k", "fineweb-8k", "#06d6a0", "d"))

# name -> (cache arm label, mapper method, calibration preset). The arm label encodes the A->B
# hand-off (ctx/full/direct) AND, for a non-default calibration, an "@preset" suffix; method + preset
# pick the canonical selection digest the rows are filtered to, so same-arm series (e.g. several ctx
# lines) are told apart by digest.
ARMS = [("S→S", "#2a78d6", "o"), ("S→G (ctx)", "#eb6834", "s")]
TRANSFER = {"S→G (ctx)": ("A->B(ctx)", "ridge", "fineweb-1k")}
for _tag, _preset, _color, _marker in HETERO_CALIBS:
    _name = f"S→G (ctx, {_tag})"
    _arm = "A->B(ctx)" if _preset == "fineweb-1k" else f"A->B(ctx)@{_preset}"
    ARMS.append((_name, _color, _marker))
    TRANSFER[_name] = (_arm, "heterofold", _preset)
# KV-Lingo ("kvlingo", --map-method ridge_distill): ridge init + logit-KL self-distillation, ctx
# arm, FineWeb-1k calibration (ridge_distill only ever calibrates on FineWeb generic text). Auto-
# added once `kvt learn --map-method ridge_distill --calibration fineweb-1k` + its ctx eval are run.
ARMS.append(("S→G (ctx, kvlingo-1k)", "#d11149", ">"))
TRANSFER["S→G (ctx, kvlingo-1k)"] = ("A->B(ctx)", "ridge_distill", "fineweb-1k")
ARMS += [("S→G (full)", "#eda100", "D"), ("S→G (direct)", "#8e63c9", "v"), ("G→G", "#1baf7a", "^")]
ARMS = tuple(ARMS)
TRANSFER["S→G (full)"] = ("A->B", "ridge", "fineweb-1k")
TRANSFER["S→G (direct)"] = ("A->B(direct)", "ridge", "fineweb-1k")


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
    def sel_digest(method: str, calib_name: str) -> str | None:
        """Canonical selected mapper digest for this (method, calibration), or None if not selected."""
        spec = CALIBRATIONS[calib_name]
        path = store.selection_path(args.prefill, args.decode, lam=0.01, stride=spec.capture_stride,
                                    standardize=False, calib_key=spec.key(), method=method)
        return json.loads(path.read_text())["selected_digest"] if path.exists() else None

    digest = {name: sel_digest(method, calib) for name, (_arm, method, calib) in TRANSFER.items()}
    # Drop transfer series whose mapper has not been selected yet (e.g. heterofold not run), so a
    # missing method never empties the shared document intersection below.
    transfer = {name: v for name, v in TRANSFER.items() if digest[name] is not None}
    dropped = [name for name in TRANSFER if name not in transfer]
    if dropped:
        print(f"<!-- skipping (no selected mapper): {', '.join(dropped)} -->")
    arms = tuple(a for a in ARMS if a[0] not in TRANSFER or a[0] in transfer)
    pa, pb = resolve(args.prefill), resolve(args.decode)
    series = {name: [] for name, _, _ in arms}
    diff_names = [f"{t} − {ref}" for t in transfer for ref in ("S→S", "G→G")]
    cols = ["context", "n", *(name for name, _, _ in arms), *diff_names]
    print("| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|")
    for length in LENGTHS:
        spec = get_specs([f"needle_{length // 1024}k"])[0]
        ids = [r.exact_id for r in load_benchmark_rows(spec)]
        base = {"benchmark": spec.name, "dtype": "bfloat16", "prefill": "amortized-ctx-v1"}
        ss = correct(C.native_cache(args.prefill, spec.name).path, {**base, "arm": "native", "model_id": pa.model_id})
        gg = correct(C.native_cache(args.decode, spec.name).path, {**base, "arm": "native", "model_id": pb.model_id})
        sg = {name: correct(C.transfer_cache(args.prefill, args.decode, spec.name).path,
                            {**base, "arm": arm, "mapper_digest": digest[name]})
              for name, (arm, _method, _calib) in transfer.items()}
        ids = [i for i in ids if i in ss and i in gg and all(i in d for d in sg.values())]
        arm_data = {"S→S": ss, **sg, "G→G": gg}
        X = {name: np.array([arm_data[name][i] for i in ids]) for name, _, _ in arms}
        cells = []
        for name, _, _ in arms:
            lo, hi = ci(X[name])
            series[name].append((length, X[name].mean(), lo, hi))
            cells.append(f"{X[name].mean():.2f} [{lo:.2f}, {hi:.2f}]")
        diffs = []
        for d in (X[t] - X[ref] for t in transfer for ref in ("S→S", "G→G")):
            lo, hi = ci(d)
            diffs.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" ✗" if hi < 0 else " ✓" if lo > 0 else ""))
        print(f"| {length // 1024}k | {len(ids)} | " + " | ".join(cells + diffs) + " |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#1f1f1e", "#6b6a64", "#e4e3dd", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200, facecolor=surface)
    ax.set_facecolor(surface)
    # dodge in log2-x so CI bars don't overlap; spread evenly across however many arms there are
    offsets = {name: (i - (len(arms) - 1) / 2) * 0.045 for i, (name, _, _) in enumerate(arms)}
    # end labels: spread apart where lines end at (nearly) the same accuracy
    ends = sorted(((series[n][-1][1], n) for n, _, _ in arms), reverse=True)
    label_y, prev = {}, None
    for y, n in ends:
        y = y if prev is None else min(y, prev - 0.07)
        label_y[n], prev = y, y
    for name, color, marker in arms:
        pts = series[name]
        xs = [np.log2(p[0]) + offsets[name] for p in pts]
        ys = [p[1] for p in pts]
        err = [[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]
        ax.errorbar(xs, ys, yerr=err, color=color, marker=marker, markersize=7, linewidth=2,
                    elinewidth=1.2, capsize=3, markeredgecolor=surface, markeredgewidth=1.5, label=name, zorder=3)
        ax.annotate(name, (np.log2(LENGTHS[-1]) + 0.25, label_y[name]), va="center", fontsize=9, color=ink,
                    annotation_clip=False)  # one shared x, clear of the dodged markers
    ax.axhline(0.1, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("chance (0.1)", (np.log2(32768) + 0.25, 0.1), va="bottom", fontsize=8, color=muted)
    ax.set_xticks([np.log2(x) for x in LENGTHS], [f"{x // 1024}k" for x in LENGTHS])
    ax.set_xlim(np.log2(1024) - 0.4, np.log2(32768) + 1.3)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Context length (tokens)", color=ink)
    ax.set_ylabel("Needle retrieval accuracy", color=ink)
    ax.set_title(f"Needle retrieval vs context length — Qwen3 {args.prefill} (S) → {args.decode} (G)\n"
                 f"10 needles per length · 95% bootstrap CI\n"
                 f"S→G ctx: {args.prefill} prefills the document · S→G full: {args.prefill} prefills document + question", fontsize=9.5, color=ink, loc="left")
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
