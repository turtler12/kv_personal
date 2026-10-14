#!/usr/bin/env python3
"""reasoning_<bench>_<A>-to-<B>[_<tag>].png from kvt/reason.py results ($KVT_ROOT/reason/<bench>/<A>-to-<B>/*.jsonl).

MATCHED by construction: every bar is scored on the SAME items -- the first ``--examples`` items in the benchmark's
fixed (hashed) order; an arm that lacks any of them is dropped from the figure and named in the footnote. Answers are
re-extracted from the stored text with the current extractor.

One horizontal bar per arm, grouped (colour = group): accuracy with 95% bootstrap CI over items, the PAIRED
difference vs the small model alone (bootstrap CI; green / red = significant), finish rate and loop rate.

    python tools/reason_plot.py zebralogic --examples 64  --tag dev64
    python tools/reason_plot.py zebralogic --examples 200 --tag final200
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KV = "kv_r16_d500_v2@fineweb-16k-s16-n200"
HF = "hf_d200_cs1k_v2@fineweb-16k-s16-n200"
RG = "ridge@fineweb-16k-s16-n200"
T = "A->B@"
# (group title, colour, [(arm, label)])
GROUPS = [
    ("No transfer (natives)", "#6c757d", [
        ("B", "8B alone (full prompt)"),
        ("A", "1.7B alone (full prompt) -- TARGET"),
        ("Bq", "8B, question only (no context)")]),
    ("Maps trained on FineWeb (before)", "#d62828", [
        (T + RG, "ridge 200×16k"),
        (T + HF, "HeteroFold Recolor+calib 200×16k"),
        (T + KV, "KVLingo 200×16k (FineWeb distill)")]),
    ("KVLingo: what it is trained on (same base/rank/steps)", "#7209b7", [
        (T + "file:it6_G0_kvfw_generic_r16", "+ 8B traces on GENERIC reasoning (HotpotQA+GSM8K)"),
        (T + "file:it5_C0_kvfw_copyonly_r16", "+ copy/restatement only (no traces)"),
        (T + "file:it2_R0_kvfw_traces_r16", "+ 8B reasoning traces (ZebraLogic-train)"),
        (T + "file:it3_R1_kvfw_traces_copy_b4_r16", "+ 8B reasoning traces + copy (R1)")]),
    ("Same fix (8B traces) on other bases", "#0077b6", [
        (T + "file:it2_K1_ridgekn_traces_r16", "ridge + key-norm + traces (K1)"),
        (T + "file:it7_H0_hf_traces_kl_r16", "HeteroFold + traces, logit KL (H0)"),
        (T + "file:it7_H1_hf_traces_attnout_r16", "HeteroFold + traces, attention-output loss (H1)")]),
    ("How much training data (R1 recipe, 4.2 passes/item)", "#bc6c25", [
        (T + "file:it14_R1_n115", "115 training puzzles"),
        (T + "file:it14_R1_n230", "230 training puzzles"),
        (T + "file:it3_R1_kvfw_traces_copy_b4_r16", "460 training puzzles (= R1)"),
        (T + "file:it12_R1_allq_s836", "460 puzzles × ALL their questions")]),
    ("Ablations", "#2a9d8f", [
        (T + RG + "+kn", "ridge + key-norm, no distillation"),
        (T + "file:it11_R1b_kvfw_traces_copy_b4_r16_s480", "R1 at 2× steps"),
        (T + "file:it8a_ridgekn_traces_r16_s480", "K1 at 2× steps"),
        (T + "file:it9_P1_ridgekn_native_student_r16_s480", "K1 recipe + on-policy student traces"),
        (T + "file:it8b_ridgekn_traces_r64_s480", "K1 at rank 64 (unscaled, under-optimised)"),
        (T + "file:it13_R1_r64_a16", "R1 at rank 64 (alpha 16)"),
        (T + "file:it10_KR_ridgekn_traces_copy_b4_r16", "ridge+key-norm + traces + copy"),
        (T + "file:it11_KRb_ridgekn_traces_copy_b4_r16_s480", "  ... at 2× steps"),
        (T + "file:it6_G1_ridgekn_generic_r16", "ridge+key-norm + GENERIC traces")]),
    ("CONTROL: 1.7B tuned on same traces, ALONE", "#f77f00", [
        ("A@lora:sft_A_r3", "1.7B + LoRA rank 3 (3.3M params ≈ the map adapter)"),
        ("A@lora:sft_A_r32", "1.7B + LoRA rank 32 (35M params)")]),
]


def load(bench: str, pair: str) -> tuple[dict[str, dict[str, dict]], list[str]]:
    """(arm -> {item id: row}, benchmark item order); key-renorm arms are suffixed '+kn'."""
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    b = R.REASON_BENCHES[bench]
    items = b.load()
    by_id = {it.id: it for it in items}
    root = Path(os.environ.get("KVT_REASON_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason"))
    out: dict[str, dict[str, dict]] = {}
    a_model, b_model = pair.split("-", 1)
    files = sorted((root / bench / pair.replace("-", "-to-", 1)).glob("*.jsonl"))
    # native arms are keyed by model since 2026-10-14 (kvt.reason.native_results_path): A/Aq from A's dir, B/Bq from B's
    files += sorted((root / bench / "native" / a_model).glob("*.jsonl")) + sorted((root / bench / "native" / b_model).glob("*.jsonl"))
    for f in files:
        settings = json.loads(f.read_text().split("\n", 1)[0])["settings"]
        if "native" in settings:
            letter = "B" if settings["model"] == b_model else "A"
            arm = letter + ("q" if settings["native"] == "qonly" else "")
        else:
            arm = settings["arm"]
        if settings.get("key_renorm") and not arm.startswith("A->B@file:"):
            arm += "+kn"
        rows = R.read_results(f, b, by_id)
        if len(rows) > len(out.get(arm, {})):  # several settings of one arm: keep the largest run
            out[arm] = rows
    return out, [it.id for it in items]


def boot(v: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--pair", required=True, help="A-B, e.g. 1.7B-8B or 8B-32B")
    ap.add_argument("--examples", type=int, required=True, help="score the first N items (same for every arm)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    res, order = load(a.bench, a.pair)
    ids = order[:a.examples]
    A, B = a.pair.split("-")
    rows, dropped = [], []
    for title, col, arms in GROUPS:
        keep = []
        for arm, lab in arms:
            if arm not in res:
                continue
            missing = [k for k in ids if k not in res[arm]]
            if missing:
                dropped.append(f"{lab} ({len(res[arm])} items)")
                continue
            keep.append((arm, lab))
        if keep:
            rows.append((title, col, keep))
    if not any(r for r in rows) or "A" not in res or any(k not in res["A"] for k in ids):
        raise SystemExit(f"need the A arm on the first {a.examples} items; have {[(k, len(v)) for k, v in res.items()]}")
    base = np.array([res["A"][k]["correct"] for k in ids], float)
    n_bars = sum(len(k) for _, _, k in rows)
    fig, ax = plt.subplots(figsize=(15, 0.42 * n_bars + 0.6 * len(rows) + 2.2))
    y, yt, yl = 0.0, [], []
    for title, col, keep in rows:
        ax.text(-0.01, y - 0.35, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                fontweight="bold", color=col)
        y -= 0.7
        for arm, lab in keep:
            v = np.array([res[arm][k]["correct"] for k in ids], float)
            fin = np.mean([res[arm][k]["finished"] for k in ids])
            loop = np.mean([bool(res[arm][k].get("looped")) for k in ids])
            lo, hi = boot(v)
            ax.barh(y, v.mean(), xerr=[[v.mean() - lo], [hi - v.mean()]], color=col, alpha=0.85, capsize=3,
                    edgecolor="0.25", height=0.75)
            txt = f"{v.mean():.3f}"
            if arm != "A":
                d = v - base
                dlo, dhi = boot(d)
                txt += f"   Δ vs {A} {d.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
                c = "darkgreen" if dlo > 0 else ("darkred" if dhi < 0 else "black")
            else:
                c = "black"
            txt += f"   finished {fin:.2f}" + (f"   loops {loop:.2f}" if loop > 0 else "")
            ax.text(1.01, y, txt, va="center", fontsize=8, color=c, transform=ax.get_yaxis_transform())
            yt.append(y)
            yl.append(lab)
            y -= 1
        y -= 0.3
    ax.axvline(base.mean(), color="0.4", ls="--", lw=1)
    ax.text(base.mean(), 0.6, f" {A} alone {base.mean():.3f}", fontsize=8, color="0.3", va="bottom")
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.3, 1.2)
    ax.set_xlabel(f"accuracy on the SAME {len(ids)} items (95% bootstrap CI over items)")
    ax.grid(True, axis="x", alpha=0.25)
    ctx = np.mean([res["B"][k]["context_tokens"] for k in ids]) if "B" in res and all(k in res["B"] for k in ids) else 0
    foot = ("Dropped (not run on all these items): " + "; ".join(dropped)) if dropped else "All listed arms run on every item."
    fig.suptitle(f"{a.bench}: reasoning WITH KV-cache transfer {A}→{B}. {A} prefills ONLY the context (~{ctx:.0f} tokens); "
                 f"{B} reads the question, thinks (Qwen3 thinking mode) and answers -- every token generated by {B}.\n"
                 f"Sampled t=0.6 / top-p 0.95 / top-k 20, 8192-token thinking budget; loops (a block repeated ≥3×) are "
                 f"stopped and scored wrong. Δ = paired difference vs {A} alone on the same items.",
                 fontsize=10, x=0.5)
    import textwrap

    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(foot, 230)), fontsize=7.5, color="0.35", va="bottom")
    fig.subplots_adjust(left=0.38, right=0.68, top=1 - 1.1 / fig.get_figheight(), bottom=1.0 / fig.get_figheight())
    plots = Path(os.environ.get("KVT_PLOT_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "plots"))
    plots.mkdir(parents=True, exist_ok=True)
    out = plots / f"reasoning_{a.bench}_{A}-to-{B}{'_' + a.tag if a.tag else ''}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out} ({n_bars} arms, {len(ids)} items; dropped {len(dropped)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
