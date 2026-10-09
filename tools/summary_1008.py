#!/usr/bin/env python3
"""Three summary figures for the 10-08 runs (1.7B->8B), written to $KVT_PLOT_ROOT:

  matched_data_1.7B-8B.png       context length vs more data: closed-form base maps at EQUAL samples
  domain_matched_1.7B-8B.png     FineWeb vs domain pool vs own docs per benchmark (same shapes), bars + paired deltas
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
SWEEPS = Path(__file__).resolve().parents[1] / "sweeps"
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
# KVLingo distillation at EQUAL distinct distillation tokens (docs x context), equal passes/doc, same 50 x 16k base
KV_MATCHED = {"2M": "kvlingo_distill_matched_2M.json", "1M": "kvlingo_distill_matched_1M.json"}
KV_COL = {"2M": "#f72585", "1M": "#4361ee"}
BUDGET_COL = {51.2: "#4361ee", 102.4: "#f72585", 204.8: "#2a9d8f"}


def fig_matched() -> None:
    import matplotlib.pyplot as plt

    methods = [("Recolor (HeteroFold base)", "hf_d50_nocal@"), ("ridge", "ridge@")]
    fig, axes = plt.subplots(3, 3, figsize=(17, 14))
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
    a32, alp, alh = axes[2]
    for budget, spec_file in KV_MATCHED.items():
        try:
            pts = sweep_names(spec_file)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] KVLingo {budget}: {e!r}")
            continue
        xs, s32, slp, slh = [], [], [], []
        for L, cfg in pts:
            pooled, per = needle(cfg, N3)
            xs.append(L // 1024)
            s32.append(acc_ci(per[2]) if per[2] else None)
            lp = np.array([v[1] for v in pooled.values()], float) if pooled else np.array([])
            slp.append((lp.mean(), *ci(lp)) if len(lp) else None)
            r = qa_rows(cfg, A, B, "longhealth", True)
            slh.append(acc_ci(r) if r else None)
        kw = dict(color=KV_COL[budget], marker="s", label=f"{budget} distillation tokens (docs × context)")
        errplot(a32, xs, s32, **kw)
        errplot(alp, xs, slp, **kw)
        errplot(alh, xs, slh, **kw)
    a32.set_title("KVLingo distillation: needle accuracy at 32k")
    a32.set_ylim(0, 1.05)
    alp.set_title("KVLingo distillation: needle log p(correct), pooled 1k/8k/32k")
    alh.set_title("KVLingo distillation: LongHealth accuracy")
    natives(alh, "longhealth", True)
    for ax in (a32, alp, alh):
        logx(ax, label="distillation context (k tokens per doc)")
    a32.legend(fontsize=8, loc="lower left")
    alh.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Context length or more data? {A}→{B} at EQUAL data (same line = same data; only docs × tokens/doc "
                 "changes).\nRows 1-2: closed-form base maps at equal samples (stride 16, 6 selection docs).\nRow 3: "
                 "KVLingo distillation stage at equal distinct tokens and equal passes/doc (6.4)\n(same 50×16k ridge "
                 "base; distillation docs drawn among docs reaching the context).", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = PLOTS / f"matched_data_{A}-{B}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- 2. domain matched
# One panel per benchmark. Bars per corpus: FineWeb (dark) / generic domain pool (mid) / the benchmark's OWN non-eval
# docs (light); each group holds ONE method at ONE shape, so neighbouring bars differ only in the corpus.
# Groups backed by a sweep spec (sweeps/*.json) take their bar configs from it (Sweep.jobs: the slot each value
# resolves to -- a reused legacy run or rc-<hash>), so the figure can never drift from what was run.
CORPUS_COLOURS = {"fineweb": "#7209b7", "domain": "#c77dff", "own": "#e0c3fc"}
# Ridge own-docs bars: the campaign's ridge@evalmatched-<b> (scan window 10000). The sweep's own point (window 20000)
# maps to the SAME store slot (ridge has no learned-stage tag) and selects byte-identical docs (both windows rank
# the whole corpus; verified 2026-10-09 via tokens_digest), so it is not refitted (StoreCollisionError otherwise).
OWN_RIDGE = {b: {"own": f"ridge@evalmatched-{b}"} for b in ("quality", "contractnli")}
DOMAIN = [  # (benchmark, title, [(group label, {corpus: cfg} or sweep spec file[, {corpus: cfg} overrides])])
    ("quality", "QuALITY  ←  Gutenberg fiction (18k books)", [
        ("Recolor 200×16k", {"fineweb": "hf_d50_nocal@fineweb-16k-s16-n200",
                             "domain": "hf_d50_nocal@domain-gutenberg-fiction-16k-s16-n200"}),
        ("+calib 200×1k", {"fineweb": "hf_d200_cs1k_v2@fineweb-16k-s16-n200",
                           "domain": "hf_d200_cs1k_v2@domain-gutenberg-fiction-16k-s16-n200"}),
        ("ridge 50×2k", "domain_vs_own_2k_ridge_fiction.json", OWN_RIDGE["quality"]),
        ("Recolor+calib 50×2k", "domain_vs_own_2k_recolor_calib_fiction.json")]),
    ("contractnli", "ContractNLI  ←  EDGAR contracts (113k)", [
        ("Recolor 200×16k", {"fineweb": "hf_d50_nocal@fineweb-16k-s16-n200",
                             "domain": "hf_d50_nocal@domain-atticus-contracts-16k-s16-n200"}),
        ("+calib 200×1k", {"fineweb": "hf_d200_cs1k_v2@fineweb-16k-s16-n200",
                           "domain": "hf_d200_cs1k_v2@domain-atticus-contracts-16k-s16-n200"}),
        ("ridge 50×2k", "domain_vs_own_2k_ridge_contracts.json", OWN_RIDGE["contractnli"]),
        ("Recolor+calib 50×2k", "domain_vs_own_2k_recolor_calib_contracts.json")]),
    ("marathon_wiki", "Marathon-Wiki  ←  English Wikipedia (2023-11 dump)", [
        ("Recolor 50×16k", "marathon_wiki_corpus_recolor_16k.json"),
        ("ridge 50×2k", "marathon_wiki_corpus_ridge_2k.json")]),
    ("findver", "FinDVer  ←  EDGAR 10-K filings (FY2019–2020)", [
        ("Recolor 200×16k", "findver_corpus_recolor_16k.json"),
        ("+calib 200×1k", "findver_corpus_recolor_calib_16k.json"),
        ("ridge 50×2k", "findver_corpus_ridge_2k.json"),
        ("Recolor+calib 50×2k", "findver_corpus_recolor_calib_2k.json")]),
]


def sweep_names(spec_file: str, pair: str = f"{A}-{B}") -> list[tuple]:
    """[(value, cfg name)] of a sweep spec, exactly as its queue jobs name them (reused legacy run or rc-<hash>)."""
    import json

    from kvt.sweeps import load_spec

    spec = json.loads((SWEEPS / spec_file).read_text())
    sw = load_spec(spec)
    fits = [j.split("\t")[0] for j in sw.jobs([pair], [], examples=spec["examples"], fit_device=spec["fit_device"])]
    return list(zip(sw.values, [f.split("__fit__")[0] for f in fits]))


def sweep_cfgs(spec_file: str, pair: str = f"{A}-{B}") -> dict[str, str]:
    """{fineweb|domain|own: cfg name} of a corpus sweep spec."""
    kind = lambda v: "fineweb" if v == "fineweb" else ("domain" if v.startswith("domain:") else "own")
    return {kind(v): n for v, n in sweep_names(spec_file, pair)}


def fig_domain() -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(DOMAIN), figsize=(9 * len(DOMAIN), 8))
    for ax, (bench, title, groups) in zip(axes, DOMAIN):
        clusters = doc_clusters([bench])
        xs, labels, x = [], [], 0.0
        for lab, who, col in [("1.7B\nalone", "A", "0.6"), ("8B\nalone", "B", "0.2")]:
            r = qa_rows(who, A, B, bench, True)
            if r:
                m, lo, hi = acc_ci(r)
                ax.bar(x, m, color=col, yerr=[[m - lo], [hi - m]], capsize=3)
                ax.text(x, hi + 0.01, f"{m:.3f}", ha="center", fontsize=8)
                xs.append(x), labels.append(lab)
            x += 1
        for glab, cfgs, *over in groups:
            x += 0.6
            try:
                cfgs = {**(sweep_cfgs(cfgs) if isinstance(cfgs, str) else cfgs), **(over[0] if over else {})}
            except Exception as e:  # noqa: BLE001  spec not runnable here (e.g. pool not built yet)
                print(f"[skip] {bench} {glab}: {e!r}")
                continue
            rows, gx = {}, {}
            for corpus in ("fineweb", "domain", "own"):
                if corpus not in cfgs:
                    continue
                r = qa_rows(cfgs[corpus], A, B, bench, True)
                if not r:
                    print(f"[skip] {bench} {glab} {corpus} {cfgs[corpus]}: no rows")
                    x += 1
                    continue
                m, lo, hi = acc_ci(r)
                ax.bar(x, m, color=CORPUS_COLOURS[corpus], yerr=[[m - lo], [hi - m]], capsize=3, edgecolor="0.3")
                ax.text(x, hi + 0.01, f"{m:.3f}", ha="center", fontsize=8)
                rows[corpus], gx[corpus] = r, x
                xs.append(x), labels.append({"fineweb": "FW", "domain": "domain", "own": "own"}[corpus])
                x += 1
            if gx:
                ax.text(sum(gx.values()) / len(gx), -0.09, glab, ha="center", va="top", fontsize=8,
                        transform=ax.get_xaxis_transform())
            for k, (c1, c0) in enumerate((("domain", "fineweb"), ("own", "fineweb"), ("own", "domain"))):
                if c1 in rows and c0 in rows:
                    d, lo, hi, n = paired_delta(rows[c1], rows[c0], 0, cluster_of=clusters)
                    ax.annotate(f"{c1}−{'FW' if c0 == 'fineweb' else c0}\n{d:+.3f}\n[{lo:+.3f},{hi:+.3f}]",
                                ((gx[c1] + gx[c0]) / 2, 0.03 + 0.13 * k), ha="center", fontsize=7,
                                color="darkred" if hi < 0 else ("darkgreen" if lo > 0 else "black"),
                                bbox=dict(fc="white", ec="0.7"))
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("accuracy (all scored questions; 95% CI)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"Training-text distribution, {A}→{B}: FineWeb (dark) vs a generic domain pool (mid) vs the benchmark's OWN "
                 "non-eval docs (light); within a group ONLY the corpus differs.\n"
                 "200×16k groups: stride 16 (+calib 200×1k). 50×2k groups: 50+6 docs × 2k, stride 2 (+calib 50×2k). "
                 "QuALITY / ContractNLI own docs are too short for 16k (ContractNLI median 1.9k tokens), so their own-docs "
                 "bars exist only at 2k; Marathon-Wiki (56 own articles >= 16k) and FinDVer (filings, median ~52k tokens) have both.\n"
                 "Domain pools decontaminated against the benchmark (13-gram rule). Δ = paired, document-clustered bootstrap "
                 "(green = significant gain, red = significant loss).", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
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
