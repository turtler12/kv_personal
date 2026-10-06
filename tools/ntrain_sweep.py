#!/usr/bin/env python3
"""n_train doc-count sweep plot: for each (benchmark, transfer pair), plot A->B accuracy vs the
number of FineWeb training documents (all at 1024 context), one line per method (ridge, heterofold,
ridge_distill), with the native small->small (A->A) and big->big (B->B) accuracies as horizontal
reference lines.

Each n is a distinct FineWeb calibration preset: n=50 -> fineweb-1k, else fineweb-n<N>. A non-default
calibration tags the transfer arm with "@<calib>" (evaluate_benchmark), so the arm filter is built
per n. Writes <out-dir>/<benchmark>_<A>-<B>_ntrain_sweep.png.

Run on the node (reads KVT caches), then rsync back. Usage:
  python tools/ntrain_sweep.py --out-dir /lambda/nfs/OT/kvt/plots \
    --short hellaswag piqa arc_challenge --ns 50 100 200 400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvt import cache as C  # noqa: E402
from kvt import store  # noqa: E402
from kvt.calibration import CALIBRATIONS  # noqa: E402
from kvt.registry import resolve  # noqa: E402

DTYPE = "bfloat16"
PAIRS = [("1.7B", "4B"), ("4B", "8B")]
METHODS = {"ridge": ("Ridge", "#eb6834"), "heterofold": ("HeteroFold", "#b5179e"),
           "ridge_distill": ("KVLingo", "#1b9e77")}


def calib_for_n(n: int) -> str:
    return "fineweb-1k" if n == 50 else f"fineweb-n{n}"


def correct(path: Path, want: dict) -> dict:
    rows = json.loads(path.read_text()).values() if path.exists() else []
    out = {}
    for r in rows:
        if all(r["components"].get(k) == v for k, v in want.items()):
            v = r["value"].get("correct")
            if v is not None:
                out[r["components"]["exact_id"]] = float(v)
    return out


def mean_or_none(path: Path, want: dict):
    vals = list(correct(path, want).values())
    return float(np.mean(vals)) if vals else None


def sel_digest(prefill: str, decode: str, method: str, calib_name: str):
    spec = CALIBRATIONS[calib_name]
    p = store.selection_path(prefill, decode, lam=0.01, stride=spec.capture_stride,
                             standardize=False, calib_key=spec.key(), method=method)
    return json.loads(p.read_text()).get("selected_digest") if p.exists() else None


def native(model: str, bench_key: str, split: bool):
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": "native", "model_id": resolve(model).model_id}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    return mean_or_none(C.native_cache(model, bench_key).path, want)


def transfer(prefill, decode, method, n, bench_key, split):
    calib = calib_for_n(n)
    digest = sel_digest(prefill, decode, method, calib)
    if digest is None:
        return None
    base_arm = "A->B(ctx)" if split else "A->B"
    arm = base_arm if calib == "fineweb-1k" else f"{base_arm}@{calib}"
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": arm, "mapper_digest": digest}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    return mean_or_none(C.transfer_cache(prefill, decode, bench_key).path, want)


def plot(name: str, split: bool, ns, out_dir: Path):
    bench_key = f"{name}_abcd" if split else name
    for prefill, decode in PAIRS:
        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        ss = native(prefill, bench_key, split)
        gg = native(decode, bench_key, split)
        drew = False
        if ss is not None:
            ax.axhline(ss, ls="--", color="0.5", lw=1.3)
            ax.text(ns[-1], ss, f" S→S ({prefill}) {ss:.3f}", va="center", fontsize=8, color="0.4")
        if gg is not None:
            ax.axhline(gg, ls="--", color="0.2", lw=1.3)
            ax.text(ns[-1], gg, f" G→G ({decode}) {gg:.3f}", va="center", fontsize=8, color="0.2")
        for method, (label, color) in METHODS.items():
            xs, ys = [], []
            for n in ns:
                acc = transfer(prefill, decode, method, n, bench_key, split)
                if acc is not None:
                    xs.append(n); ys.append(acc)
            if xs:
                drew = True
                ax.plot(xs, ys, "-o", color=color, label=label, ms=6)
        ax.set_xscale("log")
        ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("n_train (FineWeb docs, 1024-tok context)")
        ax.set_ylabel(f"A→B accuracy ({'ctx' if split else 'full'})")
        ax.set_title(f"{name}: {prefill}→{decode} transfer vs n_train")
        ax.grid(True, alpha=0.25)
        if drew:
            ax.legend(loc="best", fontsize=9)
        out = out_dir / f"{name}_{prefill}-{decode}_ntrain_sweep.png"
        fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
        print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/lambda/nfs/OT/kvt/plots")
    ap.add_argument("--short", nargs="*", default=["hellaswag", "piqa", "arc_challenge"])
    ap.add_argument("--long", nargs="*", default=[])
    ap.add_argument("--ns", nargs="*", type=int, default=[50, 100, 200, 400])
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.short:
        plot(name, False, args.ns, out_dir)
    for name in args.long:
        plot(name, True, args.ns, out_dir)


if __name__ == "__main__":
    main()
