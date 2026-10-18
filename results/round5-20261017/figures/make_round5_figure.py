#!/usr/bin/env python3
"""Round-5 results visual: (A) the inverted data-scaling curve, (B) per-line arm deltas,
(C) the dominance-claim evolution across rounds, (D) step-bound convergence evidence.
All numbers from ROUND5-{3B,7B,7B-LONG,14B}.md / ROUND4 reports (committed raws)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

fig = plt.figure(figsize=(16, 9.6), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

# ---------- (A) the scaling answer: Δ(4x data) vs mapper size ----------
ax = fig.add_subplot(gs[0, 0])
params = [336, 671, 1342]           # M params (nu8 mapper)
delta  = [+.017, -.005, -.187]
ci_lo  = [None, -.018, None]        # 7B has the tight CI; 3B/14B deltas from n300/n150 paired
ci_hi  = [None, +.008, None]
labels = ["3B\n(336M, r16)\n.0116 tok/param", "7B\n(671M, r16)\n.0058 tok/param", "14B\n(1.34B, r64)\n.0029 tok/param"]
colors = ["#1a9850", "#888888", "#d73027"]
ax.axhline(0, color="k", lw=1)
ax.bar(range(3), delta, color=colors, width=0.55)
ax.errorbar([1], [-.005], yerr=[[0.013], [0.013]], fmt="none", ecolor="k", capsize=6, lw=1.5)
for i, (d, l) in enumerate(zip(delta, labels)):
    ax.annotate(f"{d:+.3f}", (i, d + (.012 if d >= 0 else -.012)), ha="center",
                va="bottom" if d >= 0 else "top", fontweight="bold", fontsize=12)
    ax.annotate(l, (i, -.26), ha="center", va="top", fontsize=9.5)
ax.set_xticks([])
ax.set_ylim(-.30, .08)
ax.set_ylabel("Δ pooled accuracy (4× data − 1× data), paired")
ax.set_title("(A) Data scaling INVERTED: 4× self-study data by mapper size\n"
             "hypothesis predicted Δ grows to the right — it falls", fontweight="bold")
ax.annotate("confound-verified:\ndigests, gate, fold ✓", (2.28, -.187), xytext=(1.35, -.245),
            fontsize=8.5, color="#d73027", ha="left",
            arrowprops=dict(arrowstyle="->", color="#d73027", lw=1))
ax.grid(axis="y", alpha=0.25)

# ---------- (B) 7B line: the three one-knob closures ----------
ax = fig.add_subplot(gs[0, 1])
arms = ["volume 4×\n(XL corpus)", "ctx cap\n12k→24k", "length dist.\n(long corpus)"]
dmid = [-.005, 0.0, +.005]
dlo  = [-.018, 0.0, -.010]
dhi  = [+.008, 0.0, +.020]
qual = [-.007, 0.0, +.0167]
ax.axhline(0, color="k", lw=1)
x = np.arange(3)
ax.errorbar(x - 0.12, dmid, yerr=[np.array(dmid) - np.array(dlo), np.array(dhi) - np.array(dmid)],
            fmt="o", color="#4575b4", capsize=6, ms=9, lw=2, label="pooled Δ vs XL baseline (n=300)")
ax.scatter(x + 0.12, qual, marker="D", s=70, color="#e08214", label="QuALITY-only Δ", zorder=3)
ax.annotate("VACUOUS\n(proof: 0 new tokens;\nbit-identical mappers)", (1, 0), xytext=(0.75, .035),
            fontsize=8.5, color="#555", arrowprops=dict(arrowstyle="->", color="#555", lw=1))
ax.annotate("P(>)=.922\ntrend where predicted\n(QuALITY + LongHealth)", (2.12, .0167), xytext=(1.0, -.028),
            fontsize=8.5, color="#e08214", arrowprops=dict(arrowstyle="->", color="#e08214", lw=1))
ax.set_xticks(x); ax.set_xticklabels(arms, fontsize=10)
ax.set_ylim(-.045, .05)
ax.set_ylabel("Δ accuracy (arm − XL baseline)")
ax.set_title("(B) 7B line: three clean one-knob reads\n"
             "volume null · cap vacuous · length trend-positive-but-null", fontweight="bold")
ax.legend(loc="lower left", fontsize=9)
ax.grid(axis="y", alpha=0.25)

# ---------- (C) dominance evolution: 3B arm vs 7B native across rounds ----------
ax = fig.add_subplot(gs[1, 0])
rounds = ["R3\nnu4+anc128", "R4\nG2n8 m128+sink1", "R5\nG2n8-XL m128+sink1"]
dmid = [+.024, +.062, +.078]
dlo  = [-.007, +.027, +.042]
dhi  = [+.054, +.097, +.115]
ttft = [1377, 1401, 1402]
x = np.arange(3)
ax.axhline(0, color="k", lw=1)
bars = ax.bar(x, dmid, width=0.5, color=["#fdae61", "#66bd63", "#1a9850"])
ax.errorbar(x, dmid, yerr=[np.array(dmid) - np.array(dlo), np.array(dhi) - np.array(dmid)],
            fmt="none", ecolor="k", capsize=7, lw=1.5)
for i, (d, lo, t) in enumerate(zip(dmid, dlo, ttft)):
    ax.annotate(f"+{d:.3f}\nCI floor {lo:+.3f}", (i, d + .012), ha="center", fontsize=10, fontweight="bold")
    ax.annotate(f"{t} ms", (i, -.028), ha="center", fontsize=9, color="#333")
ax.axhspan(-.04, 0, color="#f4a582", alpha=0.15)
ax.text(2.35, -.02, "below 0 =\nno dominance", fontsize=8, color="#b2182b", va="center")
ax.set_xticks(x); ax.set_xticklabels(rounds, fontsize=10)
ax.set_ylim(-.04, .145)
ax.set_ylabel("pooled quality Δ vs 7B native (paired, n=300/500)")
ax.set_title("(C) The flagship claim grew stronger every round\n"
             "3B→72B transfer vs Qwen2.5-7B native (TTFT budget 1453 ms, always under)", fontweight="bold")
ax.grid(axis="y", alpha=0.25)

# ---------- (D) step-bound convergence ----------
ax = fig.add_subplot(gs[1, 1])
lines = ["3B", "7B", "14B r64"]
steps_1x = [170, 200, 120]   # round-4 early stops (3B r4 stop 170)
steps_4x = [250, 190, 120]
cap = 1280
x = np.arange(3)
w = 0.35
ax.bar(x - w/2, steps_1x, w, color="#92c5de", label="1× data (round 4)")
ax.bar(x + w/2, steps_4x, w, color="#2166ac", label="4× data (round 5)")
ax.axhline(cap, color="#b2182b", ls="--", lw=1.2)
ax.text(2.42, cap - 90, "step cap 1280", color="#b2182b", fontsize=9, ha="right", va="top")
for i in range(3):
    passes = steps_4x[i] * 8 / 5120
    ax.annotate(f"{passes:.2f} passes\nof 4× corpus", (i + w/2, steps_4x[i] + 30), ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(lines, fontsize=11)
ax.set_ylim(0, 1380)
ax.set_ylabel("early-stop step")
ax.set_title("(D) Why: convergence is STEP-bound, not data-bound\n"
             "every fit stops at 120–250 steps regardless of corpus size", fontweight="bold")
ax.legend(loc="upper left", fontsize=9)
ax.grid(axis="y", alpha=0.25)

fig.suptitle("Round 5 — Does mapper size demand more data? NO: scaling inverted, flagship claim strengthened (2026-10-18)",
             fontsize=14, fontweight="bold")
fig.savefig("round5-results.png", dpi=180)
print("wrote round5-results.png")
