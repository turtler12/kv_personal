#!/usr/bin/env python3
"""One accuracy plot per benchmark: grey native points for 1.7B/4B/8B, plus each transfer
method (ridge, heterofold, ridge_distill) for 1.7B->4B and 4B->8B.

Layout: x-axis = the DECODE (answering) model size. Native 1.7B/4B/8B sit at x=1.7/4/8 in grey.
A transfer A->B is plotted at x = size(B) (so 1.7->4 sits next to native 4B, 4->8 next to native 8B),
coloured by method (same colour across both directions), with a small x-jitter per method. This
reads as "how close does transfer get to the decode model it targets".

Short-QA (hellaswag/piqa/arc_challenge): option-format text, full arm "A->B", cache key = name.
Long-context (quality/contractnli/bamboo_*): option-format letters, ctx arm "A->B(ctx)", cache key =
"<name>_abcd", and native/transfer rows carry prefill="amortized-ctx-v1".

Writes <out-dir>/<benchmark>_1.7B-4B-8B.png (one per benchmark). Run on the node (reads KVT caches),
then rsync the PNGs back. Usage:
  python tools/bench_plot.py --out-dir /lambda/nfs/OT/kvt/plots \
    --short hellaswag piqa arc_challenge --long quality contractnli bamboo_paperqa_16k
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
CALIB = "fineweb-1k"
SIZES = {"1.7B": 1.7, "4B": 4.0, "8B": 8.0}
PAIRS = [("1.7B", "4B"), ("4B", "8B")]
# method -> (label, colour, x-jitter)
METHODS = {
    "ridge":         ("Ridge",         "#eb6834", -0.28),
    "heterofold":    ("HeteroFold-1k", "#b5179e",  0.00),
    "ridge_distill": ("KVLingo-1k",    "#1b9e77",  0.28),
}
B = 4000
RNG = np.random.default_rng(0)


def correct(path: Path, want: dict) -> dict:
    """exact_id -> 0/1 for rows whose components match every key in `want` (needle_plot pattern)."""
    rows = json.loads(path.read_text()).values() if path.exists() else []
    out = {}
    for r in rows:
        if all(r["components"].get(k) == v for k, v in want.items()):
            v = r["value"].get("correct")
            if v is not None:
                out[r["components"]["exact_id"]] = float(v)
    return out


def ci(vals: np.ndarray) -> tuple[float, float]:
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    boots = vals[RNG.integers(0, len(vals), (B, len(vals)))].mean(1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def sel_digest(prefill: str, decode: str, method: str) -> str | None:
    spec = CALIBRATIONS[CALIB]
    path = store.selection_path(prefill, decode, lam=0.01, stride=spec.capture_stride,
                                standardize=False, calib_key=spec.key(), method=method)
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("selected_digest")


def native_acc(model: str, bench_key: str, split: bool):
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": "native",
            "model_id": resolve(model).model_id}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    vals = np.array(list(correct(C.native_cache(model, bench_key).path, want).values()))
    return (float(vals.mean()), ci(vals), len(vals)) if len(vals) else (None, (float("nan"),) * 2, 0)


def transfer_acc(prefill: str, decode: str, method: str, bench_key: str, arm: str, split: bool):
    digest = sel_digest(prefill, decode, method)
    if digest is None:
        return None, (float("nan"),) * 2, 0, None
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": arm, "mapper_digest": digest}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    vals = np.array(list(correct(C.transfer_cache(prefill, decode, bench_key).path, want).values()))
    acc = float(vals.mean()) if len(vals) else None
    return acc, ci(vals), len(vals), digest


def plot_benchmark(name: str, *, split: bool, out_dir: Path) -> None:
    bench_key = f"{name}_abcd" if split else name
    arm = "A->B(ctx)" if split else "A->B"
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    missing = []

    # grey native points (labelled with size)
    for model, x in SIZES.items():
        acc, (lo, hi), n = native_acc(model, bench_key, split)
        if acc is None:
            missing.append(f"native {model}")
            continue
        ax.errorbar(x, acc, yerr=[[acc - lo], [hi - acc]], fmt="o", ms=9, color="0.45",
                    ecolor="0.7", capsize=3, zorder=3)
        ax.annotate(f"{model}\n{acc:.3f}", (x, acc), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color="0.3")

    # transfer points at x = size(decode), coloured per method
    seen_labels = set()
    for prefill, decode in PAIRS:
        for method, (label, color, jit) in METHODS.items():
            acc, (lo, hi), n, digest = transfer_acc(prefill, decode, method, bench_key, arm, split)
            if acc is None:
                missing.append(f"{method} {prefill}->{decode}")
                continue
            x = SIZES[decode] + jit
            lab = label if label not in seen_labels else None
            seen_labels.add(label)
            ax.errorbar(x, acc, yerr=[[acc - lo], [hi - acc]], fmt="D", ms=8, color=color,
                        ecolor=color, capsize=3, label=lab, zorder=4, alpha=0.95)
            ax.annotate(f"{prefill}→{decode}", (x, acc), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=6.5, color=color)

    ax.set_xticks(list(SIZES.values()))
    ax.set_xticklabels([f"{m}" for m in SIZES])
    ax.set_xlabel("decode (answering) model — native in grey; transfers sit at their target size")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{name}  (transfer A→B vs native; calibration {CALIB})")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best", fontsize=9, title="transfer method")
    note = "" if not missing else "  [missing: " + ", ".join(missing) + "]"
    if missing:
        ax.text(0.5, -0.14, note, transform=ax.transAxes, ha="center", fontsize=6, color="crimson")
    out = out_dir / f"{name}_1.7B-4B-8B.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}{note}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/lambda/nfs/OT/kvt/plots")
    ap.add_argument("--short", nargs="*", default=["hellaswag", "piqa", "arc_challenge"])
    ap.add_argument("--long", nargs="*", default=["quality", "contractnli", "bamboo_paperqa_16k"])
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.short:
        plot_benchmark(name, split=False, out_dir=out_dir)
    for name in args.long:
        plot_benchmark(name, split=True, out_dir=out_dir)


if __name__ == "__main__":
    main()
