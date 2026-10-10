#!/usr/bin/env python3
"""reasoning_<bench>_<A>-to-<B>.png from kvt/reason.py results ($KVT_ROOT/reason/<bench>/<A>-to-<B>/*.jsonl).

Left: accuracy per arm (95% bootstrap CI over items) with the paired transfer - A delta annotated. Right: thinking
tokens per arm (box) and the fraction of generations that finished within the budget.

    python tools/reason_plot.py <bench> [--pair 1.7B-8B]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ORDER = ["Aq", "A", "Bq", "B"]
COL = {"A": "0.6", "Aq": "0.8", "B": "0.2", "Bq": "0.45"}
LABEL = {"A": "1.7B alone", "Aq": "1.7B\nquestion only", "B": "8B alone", "Bq": "8B\nquestion only",
         "A@lora:sft_A_r3": "CONTROL: 1.7B +\nLoRA r3 (3.3M, matched)\non same traces",
         "A@lora:sft_A_r32": "CONTROL: 1.7B +\nLoRA r32 (35M)\non same traces"}
CFG_LABEL = {"kv_r16_d500_v2@fineweb-16k-s16-n200": "KVLingo\n(FineWeb distill)",
             "hf_d200_cs1k_v2@fineweb-16k-s16-n200": "Recolor+calib\n(FineWeb)",
             "ridge@fineweb-16k-s16-n200": "ridge\n(FineWeb)",
             "file:it5_C0_kvfw_copyonly_r16": "KVLingo +\ncopy only (C0)",
             "file:it6_G0_kvfw_generic_r16": "KVLingo +\ngeneric traces (G0)",
             "file:it2_R0_kvfw_traces_r16": "KVLingo +\nreasoning traces (R0)",
             "file:it2_K1_ridgekn_traces_r16": "ridge+keynorm +\nreasoning traces (K1)",
             "file:it3_R1_kvfw_traces_copy_b4_r16": "KVLingo + traces\n+ copy (R1)",
             "file:it7_H0_hf_traces_kl_r16": "Recolor+calib +\ntraces, KL (H0)",
             "file:it7_H1_hf_traces_attnout_r16": "Recolor+calib +\ntraces, attn-out (H1)"}


def load(bench: str, pair: str) -> dict[str, dict[str, dict]]:
    """arm -> {item id: row}, answers re-extracted from the stored text with the CURRENT extractor."""
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    b = R.REASON_BENCHES[bench]
    items = {it.id: it for it in b.load()}
    root = Path(os.environ.get("KVT_REASON_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason"))
    out: dict[str, dict[str, dict]] = {}
    for f in sorted((root / bench / pair.replace("-", "-to-", 1)).glob("*.jsonl")):
        lines = f.read_text().splitlines()
        arm = json.loads(lines[0])["settings"]["arm"]
        rows = R.read_results(f, b, items)
        if len(rows) > len(out.get(arm, {})):  # several settings of one arm: keep the largest run
            out[arm] = rows
    return out


def boot(v: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--pair", default="1.7B-8B")
    ap.add_argument("--arms", nargs="*", default=None, help="arms to show, in order (default: all)")
    ap.add_argument("--min-n", type=int, default=0, help="drop arms with fewer items than this")
    a = ap.parse_args()
    res = load(a.bench, a.pair)
    res = {k: v for k, v in res.items() if len(v) >= a.min_n}
    if a.arms:
        arms = [x for x in a.arms if x in res]
    else:
        arms = [x for x in ORDER if x in res] + sorted(x for x in res if x.startswith("A->B@"))
    ids = sorted(set.intersection(*(set(res[x]) for x in arms))) if arms else []
    if not ids:
        raise SystemExit(f"no common items for {a.bench} {a.pair}: {[(x, len(res[x])) for x in res]}")
    A, B = a.pair.split("-")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7 + 1.6 * len(arms), 6), gridspec_kw={"width_ratios": [3, 2]})
    acc = {}
    for i, arm in enumerate(arms):
        v = np.array([res[arm][k]["correct"] for k in ids], float)
        acc[arm] = v
        lo, hi = boot(v)
        cfg = arm.split("@", 1)[1] if "@" in arm else None
        ax.bar(i, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], capsize=3,
               color=COL.get(arm, "#7209b7"), edgecolor="0.3")
        ax.text(i, hi + 0.01, f"{v.mean():.3f}", ha="center", fontsize=8)
        if cfg and "A" in acc:
            d = v - acc["A"]
            dlo, dhi = boot(d)
            ax.annotate(f"−{A}: {d.mean():+.3f}\n[{dlo:+.3f},{dhi:+.3f}]", (i, 0.03), ha="center", fontsize=7,
                        color="darkred" if dhi < 0 else ("darkgreen" if dlo > 0 else "black"),
                        bbox=dict(fc="white", ec="0.7"))
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([LABEL.get(x) or (f"{A}→{B}\n" + CFG_LABEL.get(x.split('@', 1)[1], x.split('@', 1)[1]))
                        for x in arms], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"accuracy (n={len(ids)} items; 95% bootstrap CI)")
    ax.grid(True, axis="y", alpha=0.25)
    think = [[res[x][k]["think_tokens"] for k in ids] for x in arms]
    ax2.boxplot(think, showfliers=False)
    for i, x in enumerate(arms):
        fin = np.mean([res[x][k]["finished"] for k in ids])
        ax2.text(i + 1, ax2.get_ylim()[1] * 0.97 if i == 0 else ax2.get_ylim()[1] * 0.97, f"fin {fin:.2f}",
                 ha="center", fontsize=7, va="top")
    ax2.set_xticks(range(1, len(arms) + 1))
    ax2.set_xticklabels([x.replace("A->B@", "").split("@")[0][:14] for x in arms], fontsize=7, rotation=30)
    ax2.set_ylabel("thinking tokens per item (box: quartiles); fin = finished within budget")
    ax2.grid(True, axis="y", alpha=0.25)
    any_row = next(iter(res[arms[0]].values()))
    fig.suptitle(f"{a.bench}: reasoning WITH KV-cache transfer {A}→{B} (Qwen3 thinking mode on; {A} prefills the context, "
                 f"{B} reads the question, thinks and answers)\nsampled t=0.6 top-p 0.95 top-k 20; paired Δ vs {A} alone "
                 f"(bootstrap over items). Mean context {np.mean([res['B'][k]['context_tokens'] for k in ids]) if 'B' in res else 0:.0f} tokens.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    plots = Path(os.environ.get("KVT_PLOT_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "plots"))
    plots.mkdir(parents=True, exist_ok=True)
    out = plots / f"reasoning_{a.bench}_{A}-to-{B}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    del any_row
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
