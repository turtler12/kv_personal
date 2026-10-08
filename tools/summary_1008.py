#!/usr/bin/env python3
"""Three summary figures for the 10-08 runs (1.7B->8B), written to $KVT_PLOT_ROOT:

  matched_data_1.7B-8B.png       context length vs more data: closed-form base maps at EQUAL samples
  domain_matched_1.7B-8B.png     domain-matched corpora vs FineWeb (same shapes), bars + paired deltas
  long_context_ceiling_1.7B-8B.png  training/distillation/calibration context length vs needle + QA

    python tools/summary_1008.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_plot import ci  # noqa: E402
from sweep1006 import PLOTS, _pool, doc_clusters, paired_delta, qa_rows, rows_native, rows_transfer  # noqa: E402

A, B = "1.7B", "8B"
LENS = [1, 4, 8, 16, 32]
QA = [("longhealth", True, "LongHealth"), ("contractnli", True, "ContractNLI"), ("hellaswag", False, "HellaSwag")]


def needle(cfg: str, benches: list[str]) -> tuple[dict, list[dict]]:
    per = [rows_transfer(cfg, A, B, x) for x in benches]
    return (_pool(per) if all(per) else {}), per


def acc_ci(rows: dict) -> tuple[float, float, float]:
    v = np.array([r[0] for r in rows.values()], float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    lo, hi = ci(v)
    return float(v.mean()), lo, hi


def errplot(ax, xs, stats, **kw):
    xs, stats = zip(*[(x, s) for x, s in zip(xs, stats) if s and s[0] == s[0]]) if any(
        s and s[0] == s[0] for s in stats) else ([], [])
    if not xs:
        return
    m = [s[0] for s in stats]
    ax.errorbar(xs, m, yerr=[[a - s[1] for a, s in zip(m, stats)], [s[2] - a for a, s in zip(m, stats)]],
                capsize=2, ms=5, lw=1.8, **kw)


def logx(ax, lens=LENS, label="tokens per training doc"):
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens)
    ax.set_xticklabels([f"{x}k" for x in lens])
    ax.set_xlabel(label)
    ax.grid(True, alpha=0.25)


def natives(ax, bench: str, split: bool):
    for who, col, lab in (("A", "0.55", f"{A} alone"), ("B", "0.15", f"{B} alone")):
        m, _, _ = acc_ci(qa_rows(who, A, B, bench, split))
        if m == m:
            ax.axhline(m, ls="--", color=col, lw=1.2, label=lab)


# ---------------------------------------------------------------- 1. matched data
MATCHED = {  # samples -> {tokens/doc (k): preset}; stride 16, 6 selection docs
    51.2: {32: "fineweb-32k-s16-n25-x", 16: "fineweb-16k-s16", 8: "fineweb-8k-s16-n100", 4: "fineweb-4k-n200",
           1: "fineweb-1k-s16-n800-sel6"},
    102.4: {32: "fineweb-32k-s16-x", 16: "fineweb-16k-s16-n100", 8: "fineweb-8k-s16-n200", 4: "fineweb-4k-n400",
            1: "fineweb-1k-s16-n1600-sel6"},
    204.8: {32: "fineweb-32k-s16-n100-x", 16: "fineweb-16k-s16-n200", 4: "fineweb-4k-n800", 1: "fineweb-1k-s16-n3200-sel6"},
}
N3 = ["needle2c_1k", "needle2c_8k", "needle2c_32k"]
BUDGET_COL = {51.2: "#4361ee", 102.4: "#f72585", 204.8: "#2a9d8f"}


def fig_matched() -> None:
    import matplotlib.pyplot as plt

    methods = [("Recolor (HeteroFold base)", "hf_d50_nocal@"), ("ridge", "ridge@")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for r, (mname, pre) in enumerate(methods):
        a32, alp, alh = axes[r]
        for samples, grid in MATCHED.items():
            xs, s32, slp, slh = [], [], [], []
            for L in LENS:
                if L not in grid:
                    continue
                cfg = pre + grid[L]
                if pre == "ridge@" and grid[L] == "fineweb-16k-s16":
                    cfg = "ridge16k_s16"
                pooled, per = needle(cfg, N3)
                xs.append(L)
                s32.append(acc_ci(per[2]) if per[2] else None)
                lp = np.array([v[1] for v in pooled.values()], float) if pooled else np.array([])
                slp.append((lp.mean(), *ci(lp)) if len(lp) else None)
                slh.append(acc_ci(qa_rows(cfg, A, B, "longhealth", True)) if pre.startswith("hf") else None)
            kw = dict(color=BUDGET_COL[samples], marker="o", label=f"{samples:g}k samples (docs × tokens ÷ 16)")
            errplot(a32, xs, s32, **kw)
            errplot(alp, xs, slp, **kw)
            errplot(alh, xs, slh, **kw)
        a32.set_title(f"{mname}: needle accuracy at 32k")
        a32.set_ylim(0, 1.05)
        alp.set_title(f"{mname}: needle log p(correct), pooled 1k/8k/32k")
        alh.set_title(f"{mname}: LongHealth accuracy" if pre.startswith("hf") else "ridge: QA not run on the matched grid")
        if pre.startswith("hf"):
            natives(alh, "longhealth", True)
        for ax in (a32, alp, alh):
            logx(ax)
        a32.legend(fontsize=8, loc="lower left")
        alh.legend(fontsize=8, loc="lower left") if pre.startswith("hf") else alh.set_yticks([])
    fig.suptitle(f"Context length or more data? Closed-form base maps {A}→{B} at EQUAL total samples (same line = same "
                 "samples; only docs × tokens/doc changes; stride 16, 6 selection docs).\nRidge gains from long docs at "
                 "equal samples; Recolor does not (short docs are as good or better, esp. LongHealth).", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = PLOTS / f"matched_data_{A}-{B}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- 2. domain matched
DOMAIN = [  # (benchmark, label, domain pool)
    ("quality", "QuALITY  ←  Gutenberg fiction (18k books)", "domain-gutenberg-fiction-16k-s16-n200"),
    ("contractnli", "ContractNLI  ←  EDGAR contracts (113k)", "domain-atticus-contracts-16k-s16-n200"),
]


def fig_domain() -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(21, 7))
    for ax, (bench, title, pool) in zip(axes, DOMAIN):
        clusters = doc_clusters([bench])
        own = "evalmatched-quality" if bench == "quality" else "evalmatched-contractnli"
        # (label, cfg, colour); None = gap between the two shape groups
        bars = [("1.7B\nalone", "A", "0.6"),
                ("Recolor\nFineWeb", "hf_d50_nocal@fineweb-16k-s16-n200", "#7209b7"),
                ("Recolor\ndomain", f"hf_d50_nocal@{pool}", "#c77dff"),
                ("+calib\nFineWeb", "hf_d200_cs1k_v2@fineweb-16k-s16-n200", "#118ab2"),
                ("+calib\ndomain", f"hf_d200_cs1k_v2@{pool}", "#8ecae6"),
                None,
                ("ridge\nFineWeb 2k", "ridge@fineweb-2k-s2-sel6", "#f4a261"),
                ("ridge\nOWN docs", f"ridge@{own}", "#ffd6a5"),
                ("Recolor+calib\nFineWeb 2k", "hf_d50_cs2k@fineweb-2k-s2-sel6", "#118ab2"),
                ("Recolor+calib\nOWN docs", f"hf_d50_cs2k@{own}", "#8ecae6"),
                None,
                ("8B\nalone", "B", "0.2")]
        xs, rows = {}, {}
        x = 0.0
        for b in bars:
            if b is None:
                x += 0.6
                continue
            lab, who, col = b
            r = qa_rows(who, A, B, bench, True)
            if not r:
                print(f"[skip] {bench} {who}: no rows")
                x += 1
                continue
            rows[lab], xs[lab] = r, x
            m, lo, hi = acc_ci(r)
            ax.bar(x, m, color=col, yerr=[[m - lo], [hi - m]], capsize=3)
            ax.text(x, hi + 0.01, f"{m:.3f}", ha="center", fontsize=8)
            x += 1
        for fw, dom in (("Recolor\nFineWeb", "Recolor\ndomain"), ("+calib\nFineWeb", "+calib\ndomain"),
                        ("ridge\nFineWeb 2k", "ridge\nOWN docs"), ("Recolor+calib\nFineWeb 2k", "Recolor+calib\nOWN docs")):
            if fw in rows and dom in rows:
                d, lo, hi, n = paired_delta(rows[dom], rows[fw], 0, cluster_of=clusters)
                ax.annotate(f"{'own' if 'OWN' in dom else 'domain'} − FW\n{d:+.3f}\n[{lo:+.3f}, {hi:+.3f}]",
                            ((xs[fw] + xs[dom]) / 2, 0.04), ha="center", fontsize=8,
                            color="darkred" if hi < 0 else ("darkgreen" if lo > 0 else "black"),
                            bbox=dict(fc="white", ec="0.7"))
        ax.set_xticks(list(xs.values()))
        ax.set_xticklabels(list(xs), fontsize=8)
        ax.set_ylabel("accuracy (500 questions; 95% CI)")
        ax.set_title(f"{title}\nleft group: 200 docs × 16k (stride 16) + calib 200×1k  |  right group: benchmark's OWN "
                     f"non-eval docs, 50 docs × 2k (stride 2) + calib 50×2k", fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"Training-text distribution, {A}→{B}: domain-matched corpora and the benchmark's OWN documents vs FineWeb, "
                 "each compared with a FineWeb run of the IDENTICAL shape (only the corpus differs).\n"
                 "Left group: external domain pools, decontaminated (198 / 215 near-copies removed). Right group: the "
                 "benchmark's own documents minus every evaluated document. They are too short for the 16k shape "
                 "(ContractNLI: median 1.9k tokens, 0 docs ≥16k), so the comparison uses 2k docs at stride 2 "
                 "(same 1,024 samples per doc).\nΔ = paired, document-clustered bootstrap (green = significant gain, "
                 "red = significant loss).", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = PLOTS / f"domain_matched_{A}-{B}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- 3. long-context ceilings
CEIL = [  # (label, colour, style, {context k: cfg})
    ("KVLingo: distillation context (50-doc 16k base)", "#e63946", "-o",
     {1: "kv_r16_d500_v2@fineweb-16k-s16", 4: "kv_r16_d500_L4k_D4k_v2@fineweb-16k-s16",
      8: "kv_r16_d500_L8k_D8k_v2@fineweb-16k-s16", 16: "kv_r16_d500_L16k_D16k_v2@fineweb-16k-s16-x",
      32: "kv_r16_d500_L32k_D32k_v2@fineweb-32k-s16-x"}),
    ("   its 1k-context refs (same doc pool)", "#e63946", ":x",
     {4: "kv_r16_d500_D4k_v2@fineweb-16k-s16", 8: "kv_r16_d500_D8k_v2@fineweb-16k-s16",
      16: "kv_r16_d500_D16k_v2@fineweb-16k-s16-x", 32: "kv_r16_d500_D32k_v2@fineweb-32k-s16-x"}),
    ("KVLingo: distillation context (200-doc base)", "#ff9f1c", "-s",
     {1: "kv_r16_d500_v2@fineweb-16k-s16-n200", 4: "kv_r16_d500_L4k_D4k_v2@fineweb-16k-s16-n200",
      8: "kv_r16_d500_L8k_D8k_v2@fineweb-16k-s16-n200", 16: "kv_r16_d500_L16k_D16k_v2@fineweb-16k-s16-n200-x"}),
    ("HeteroFold: Recolor 50 × Lk, no calib", "#7209b7", "-o",
     {16: "hf_d50_nocal@fineweb-16k-s16", 32: "hf_d50_nocal@fineweb-32k-s16-x"}),
    ("HeteroFold: Recolor 50 × Lk + calib 50 × Lk", "#118ab2", "-D",
     {16: "hf_d50_cs16k@fineweb-16k-s16", 32: "hf_d50_cs32k@fineweb-32k-s16-x"}),
]
REFS = [("best HeteroFold (Recolor 200×16k + calib 200×1k)", "hf_d200_cs1k_v2@fineweb-16k-s16-n200", "#06d6a0")]


def fig_ceiling() -> None:
    import matplotlib.pyplot as plt

    n2 = ["needle2s_1k", "needle2s_8k", "needle2s_16k", "needle2s_32k"]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8))
    a32 = axes[0]
    for lab, col, sty, pts in CEIL:
        xs = sorted(pts)
        a32_stats, qa_stats = [], {b: [] for b, *_ in QA}
        for L in xs:
            _, per = needle(pts[L], n2)
            a32_stats.append(acc_ci(per[3]) if per[3] else None)
            for b, split, _ in QA:
                qa_stats[b].append(acc_ci(qa_rows(pts[L], A, B, b, split)))
        kw = dict(color=col, fmt=sty, label=lab)
        errplot(a32, xs, a32_stats, **kw)
        for ax, (b, _, _) in zip(axes[1:], QA):
            errplot(ax, xs, qa_stats[b], **kw)
    for lab, cfg, col in REFS:
        for ax, (b, split, _) in zip(axes[1:], QA):
            m, _, _ = acc_ci(qa_rows(cfg, A, B, b, split))
            if m == m:
                ax.axhline(m, color=col, lw=1.5, ls="-.", label=lab)
    a32.set_title("needle accuracy at 32k (screen set, 40 / length)")
    a32.set_ylim(0, 1.05)
    for ax, (b, split, name) in zip(axes[1:], QA):
        natives(ax, b, split)
        ax.set_title(f"{name} accuracy")
    for ax in axes:
        logx(ax, label="context length used in training (KVLingo: distillation; HeteroFold: base doc + calibration)")
        ax.xaxis.label.set_size(8)
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[1].legend(fontsize=7.5, loc="lower left")
    fig.suptitle(f"Long-context ceilings, {A}→{B}: does training at long context help? KVLingo red line = distillation context "
                 "with its 1k-context reference on the SAME doc pool (dotted); orange = same on the 200-doc base.\n"
                 "HeteroFold: Recolor base at 16k/32k ± attention calibration at the same context. Dashed grey = natives.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = PLOTS / f"long_context_ceiling_{A}-{B}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    PLOTS.mkdir(parents=True, exist_ok=True)
    for f in (fig_matched, fig_domain, fig_ceiling):
        try:
            f()
        except Exception as e:  # one broken figure must not block the others
            import traceback

            traceback.print_exc()
            print(f"[fail] {f.__name__}: {e!r}")
