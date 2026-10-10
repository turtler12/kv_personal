#!/usr/bin/env python3
"""One accuracy plot per benchmark: grey native points for 1.7B/4B/8B, plus each transfer series
(1k-base originals and dense-16k-base variants of Ridge / HeteroFold / KVLingo) for 1.7B->4B and 4B->8B.

x-axis = the DECODE (answering) model size. Natives sit at x=1.7/4/8 in grey; a transfer A->B is
plotted at x = size(B), coloured per series (same colour in both directions) with a small x-jitter.
Reads whatever caches exist: a series with no selected mapper or no cached rows is simply omitted.

Short-QA (hellaswag/piqa/arc_challenge): option-format text, full arm "A->B", cache key = name.
Long-context (quality/contractnli/bamboo_*): letters, ctx arm "A->B(ctx)", key "<name>_abcd", rows
carry prefill="amortized-ctx-v1". A non-default calibration preset tags the arm "@<preset>".
Writes <out-dir>/<benchmark>_1.7B-4B-8B.png.
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kvt import cache as C  # noqa: E402
from kvt import store  # noqa: E402
from kvt.calibration import CALIBRATIONS  # noqa: E402
from kvt.registry import resolve  # noqa: E402
from kvt.analysis import B, DTYPE, RNG, arm_label, ci, correct, native_vals, sel_digest, transfer_vals  # noqa: E402,F401

SIZES = {"1.7B": 1.7, "4B": 4.0, "8B": 8.0}
# (prefill, decode, extra x-shift, filled marker): 1.7B->8B sits right of the 4B->8B group, hollow markers
PAIRS = [("1.7B", "4B", 0.0, True), ("4B", "8B", 0.0, True), ("1.7B", "8B", 1.25, False)]
# label, method, calibration preset, colour, x-jitter
SERIES = [
    ("ridge-50x1k", "ridge", "fineweb-1k", "#eb6834", -0.42),
    ("heterofold-recolor-50x1k-calib-50x1k", "heterofold", "fineweb-1k", "#b5179e", -0.28),
    ("kvlingo-ridge-50x1k-distill-200x1k", "ridge_distill", "fineweb-1k", "#1b9e77", -0.14),
    ("ridge-50x16k", "ridge", "fineweb-16k-s16", "#f4a261", 0.0),
    ("heterofold-recolor-50x16k", "heterofold", "fineweb-16k-s16-hf-d50-nocal", "#7209b7", 0.14),
    ("heterofold-recolor-50x16k-calib-50x4k", "heterofold", "fineweb-16k-s16-hf-d50-cs4k", "#118ab2", 0.28),
    ("kvlingo-ridge-50x16k-distill-500x1k", "ridge_distill", "fineweb-16k-s16-kv-r16-d500", "#06d6a0", 0.42),
]
# EVAL-MATCHED fits (opt-in experiment, kvt/evalmatched.py): ONE mapper PER BENCHMARK, fit only on that
# benchmark's own non-eval documents (all HF splits minus the evaluated documents); same test rows. Long-context
# benchmarks only, plotted as crosses next to the matching FineWeb series (same colour). label, method,
# {benchmark: calibration preset}, colour, x-jitter.
EVALMATCHED = [
    ("ridge-matched-50x2k", "ridge",
     {"quality": "evalmatched-quality", "contractnli": "evalmatched-contractnli",
      "bamboo_paperqa_16k": "evalmatched-bamboo"}, "#f4a261", 0.07),
    # BAMBOO only: 24 usable papers all go to the base fit, none left for a calibration stage.
    ("heterofold-recolor-matched-20x2k (bamboo: no docs left for calib)", "heterofold",
     {"bamboo_paperqa_16k": "evalmatched-bamboo-hf-d50-nocal"}, "#7209b7", 0.21),
    ("heterofold-recolor-matched-50x2k-calib-50x2k", "heterofold",
     {"quality": "evalmatched-quality-hf-d50-cs2k", "contractnli": "evalmatched-contractnli-hf-d50-cs2k"},
     "#118ab2", 0.35),
    # LongHealth: 2-fold patient split (43+6 windows x 2k per fold), each fold's mapper scored only on the
    # other fold's patients; "FOLDS:<tag suffix>" = union of both folds.
    ("ridge-matched-43x2k (longhealth: 2-fold patient split)", "ridge",
     {"longhealth": "FOLDS:"}, "#f4a261", 0.07),
    ("heterofold-recolor-matched-43x2k (longhealth: 2-fold patient split)", "heterofold",
     {"longhealth": "FOLDS:-hf-d50-nocal"}, "#7209b7", 0.21),
    ("kvlingo-ridge-matched-50x2k-distill-rest", "ridge_distill",
     {"quality": "evalmatched-quality-kv-r16-d156-s125", "contractnli": "evalmatched-contractnli-kv-r16-d404-s323"},
     "#06d6a0", 0.49),
]














# ON-POLICY distillation (kvt/qa_onpolicy.py, 2026-10-10): every map CONTINUES training the same canonical KVLingo map
# (200×16k base + FineWeb distill 500×1k) with the same rank / steps / lr; only the training docs differ. 1.7B->8B
# only, drawn in the hollow (1.7B->8B) column. label, {bench: mapper} ("*" = all benchmarks; "campaign:<method>:<preset>"
# = a campaign-store mapper, "file:<name>" = a reasoning-store mapper), colour, x-jitter, marker.
ONPOLICY = [
    ("kvlingo-200x16k-distill-500x1k (canonical start)", {"*": "campaign:ridge_distill:fineweb-16k-s16-n200-kv-r16-d500-v2"},
     "#2d6a4f", -0.30, "s"),
    ("  + more FineWeb distill, REAL continuation (control)", {"*": "file:qa_Qoff_kv_fwreal"}, "#74c69d", -0.10, "s"),
    ("  + FineWeb prefixes, 8B ON-POLICY continuation", {"*": "file:qa_Qon_kv_fwpolicy"}, "#e76f51", 0.10, "*"),
    ("  + own-docs QA, 8B ON-POLICY responses (per benchmark)",
     {"quality": "file:qa_Qeval_kv_quality", "contractnli": "file:qa_Qeval_kv_contractnli",
      "longhealth": "folds:qa_Qeval_kv_longhealth"}, "#9d0208", 0.30, "P"),
]


def file_mapper_rows(prefill: str, decode: str, name: str, bench_key: str) -> dict:
    """exact_id -> correct for a reasoning-store mapper evaluated with `evaluate-benchmark --mapper-file <name>`."""
    from kvt.reason import reason_mapper_path

    rec = reason_mapper_path(name).with_suffix(".json")
    if not rec.exists():
        return {}
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": f"A->B(ctx)@file:{name}",
            "mapper_digest": json.loads(rec.read_text())["digest"], "prefill": "amortized-ctx-v1"}
    return correct(C.transfer_cache(prefill, decode, bench_key).path, want)


def file_mapper_vals(prefill: str, decode: str, name: str, bench_key: str) -> np.ndarray:
    return np.array(list(file_mapper_rows(prefill, decode, name, bench_key).values()))


def fold_union_vals(prefill: str, decode: str, method: str, suffix: str, bench_key: str) -> np.ndarray:
    """LongHealth 2-fold patient split: f1 mapper on f1's held-out patients + f2 mapper on f2's (all 400 rows)."""
    import re

    from kvt.evalmatched import longhealth_test_patients

    out = []
    for fold in ("longhealth_f1", "longhealth_f2"):
        calib = f"evalmatched-{fold}{suffix}"
        digest = sel_digest(prefill, decode, method, calib)
        if digest is None:
            return np.array([])
        want = {"benchmark": bench_key, "dtype": DTYPE, "arm": arm_label("A->B(ctx)", calib),
                "mapper_digest": digest, "prefill": "amortized-ctx-v1"}
        rows = correct(C.transfer_cache(prefill, decode, bench_key).path, want)
        test = longhealth_test_patients(fold)
        out += [v for k, v in rows.items() if re.search(r"(patient_\d+)-q", k)[1] in test]
    return np.array(out)


def plot_benchmark(name: str, *, split: bool, out_dir: Path) -> None:
    bench_key = f"{name}_abcd" if split else name
    base_arm = "A->B(ctx)" if split else "A->B"
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    missing = []
    for model, x in SIZES.items():
        v = native_vals(model, bench_key, split)
        if not len(v):
            missing.append(f"native {model}")
            continue
        acc, (lo, hi) = float(v.mean()), ci(v)
        ax.errorbar(x, acc, yerr=[[acc - lo], [hi - acc]], fmt="o", ms=9, color="0.45",
                    ecolor="0.7", capsize=3, zorder=3)
        ax.annotate(f"{model}\n{acc:.3f}", (x, acc), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color="0.3")
    for prefill, decode, shift, filled in PAIRS:  # small-native reference inside each off-axis group
        if shift:
            v = native_vals(prefill, bench_key, split)
            if len(v):
                x0 = SIZES[decode] + shift
                ax.hlines(v.mean(), x0 - 0.5, x0 + 0.6, colors="0.55", linestyles="--", lw=1.2, zorder=2)
                ax.annotate(f"{prefill} native", (x0 + 0.6, v.mean()), textcoords="offset points",
                            xytext=(2, -3), fontsize=7, color="0.45")
    seen = set()
    for prefill, decode, shift, filled in PAIRS:
        for label, method, calib, color, jit in SERIES:
            v = transfer_vals(prefill, decode, method, calib, bench_key, base_arm, split)
            if not len(v):
                missing.append(f"{label} {prefill}->{decode}")
                continue
            acc, (lo, hi) = float(v.mean()), ci(v)
            x = SIZES[decode] + jit + shift
            ax.errorbar(x, acc, yerr=[[acc - lo], [hi - acc]], fmt="D", ms=8, color=color, ecolor=color,
                        mfc=color if filled else "white", mew=1.8,
                        capsize=3, label=None if label in seen else label, zorder=4, alpha=0.95)
            seen.add(label)
            ax.annotate(f"{prefill}→{decode}", (x, acc), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=6.5, color=color)
    if split:
        for prefill, decode, shift, filled in PAIRS:
            for label, method, calibs, color, jit in EVALMATCHED:
                calib = calibs.get(name)
                if calib is None:
                    continue
                try:
                    v = (fold_union_vals(prefill, decode, method, calib[6:], bench_key) if calib.startswith("FOLDS:")
                         else transfer_vals(prefill, decode, method, calib, bench_key, base_arm, split))
                except (FileNotFoundError, KeyError):
                    v = np.array([])
                if not len(v):
                    continue
                acc, (lo, hi) = float(v.mean()), ci(v)
                x = SIZES[decode] + jit + shift
                ax.errorbar(x, acc, yerr=[[acc - lo], [hi - acc]], fmt="x", ms=10, mew=2.4, color=color,
                            ecolor=color, capsize=3, elinewidth=1, label=None if label in seen else label,
                            zorder=5)
                seen.add(label)
    if split:
        for label, mappers, color, jit, marker in ONPOLICY:
            m = mappers.get(name, mappers.get("*"))
            if m is None:
                continue
            if m.startswith("folds:"):  # LongHealth 2-fold patient split: each fold map on the OTHER fold's patients
                import re

                from kvt.evalmatched import longhealth_test_patients

                vals = []
                for fold in ("longhealth_f1", "longhealth_f2"):
                    rows = file_mapper_rows("1.7B", "8B", f"{m[6:]}_{fold[-2:]}", bench_key)
                    test = longhealth_test_patients(fold)
                    vals += [x for k, x in rows.items() if re.search(r"(patient_\d+)-q", k)[1] in test]
                v = np.array(vals) if len(vals) == 400 else np.array([])
            elif m.startswith("file:"):
                v = file_mapper_vals("1.7B", "8B", m[5:], bench_key)
            else:
                _, method, calib = m.split(":", 2)
                try:
                    v = transfer_vals("1.7B", "8B", method, calib, bench_key, base_arm, split)
                except (FileNotFoundError, KeyError):
                    v = np.array([])
            if not len(v):
                continue
            acc, (lo, hi) = float(v.mean()), ci(v)
            x = SIZES["8B"] + 3.2 + 1.6 * jit
            ax.errorbar(x, acc, yerr=[[acc - lo], [hi - acc]], fmt=marker, ms=11, color=color, ecolor=color,
                        capsize=3, label=None if label in seen else label, zorder=6)
            ax.annotate(f"{acc:.3f}", (x, hi), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7,
                        color=color)
            seen.add(label)
    onp = SIZES["8B"] + 3.2
    if split:
        ax.axvspan(onp - 0.75, onp + 0.75, color="#fff3e0", zorder=0)
        v = native_vals("1.7B", bench_key, split)
        if len(v):
            ax.hlines(v.mean(), onp - 0.75, onp + 0.75, colors="0.55", linestyles="--", lw=1.2, zorder=2)
    ax.set_xticks(list(SIZES.values()) + [SIZES["8B"] + 1.25] + ([onp] if split else []))
    ax.set_xticklabels(list(SIZES) + ["8B\n(from 1.7B,\nhollow)"] + (["ON-POLICY\n(1.7B→8B)"] if split else []))
    ax.set_xlabel("decode (answering) model — native in grey; transfers sit at their target size")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{name}  (transfer A→B vs native; 1.7B→8B hollow)")
    ax.grid(True, axis="y", alpha=0.25)
    if seen:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, title_fontsize=8,
                  title="transfer method: stage-<docs>x<tokens per doc>\n"
                        "FineWeb text unless 'matched' (this benchmark's own non-eval docs;\n"
                        "  bamboo: 20x2k; kvlingo distill-rest = 156 (quality) / 404 (contractnli) docs, 6.4 passes/doc)\n"
                        "16k base fits use every 16th token; 1k every 4th; 2k every 2nd\n"
                        "diamond = FineWeb fit, x = matched fit, hollow = 1.7B->8B\n"
                        "shaded column = ON-POLICY test (1.7B->8B): same canonical KVLingo start, same extra steps")
    out = out_dir / f"{name}_1.7B-4B-8B.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    note = "" if not missing else "  [omitted (no cache): " + ", ".join(missing) + "]"
    print(f"wrote {out}{note}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.environ.get("KVT_PLOT_ROOT", "plots"))
    ap.add_argument("--short", nargs="*", default=["hellaswag", "piqa", "arc_challenge"])
    ap.add_argument("--long", nargs="*", default=["quality", "contractnli", "bamboo_paperqa_16k", "longhealth"])
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.short:
        plot_benchmark(name, split=False, out_dir=out_dir)
    for name in args.long:
        plot_benchmark(name, split=True, out_dir=out_dir)
    try:  # plots/doc.md: what each plotted method was trained on (regenerated with every plot refresh)
        from plot_doc import write

        print(f"wrote {write(out_dir, SERIES, EVALMATCHED)}")
    except Exception as e:  # never block plotting on the doc
        print(f"[doc.md not written: {type(e).__name__}: {e}]")


if __name__ == "__main__":
    main()
