"""Two scaling plots; keep measured speed separate from retrained quality."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BENCH = ROOT / "results/cache-alignment-optimization-20260928/compat-dense-benchmark-v1/mps-v1/raw-rows.jsonl"
QUALITY = ROOT / "results/cross-family-20260925/long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/mps-v2/evaluation/heldout-score.json"
LENGTHS = [90, 256, 512, 1024]
ARMS = {
    "original": "dense-construction-dense-gemm-sequential-cold",
    "optimized": "sparse-construction-dense-gemm-overlap-cold",
}
BLUE, ORANGE, INK, GRAY = "#2368A0", "#BB591D", "#202020", "#676767"
rows = [json.loads(line) for line in BENCH.read_text().splitlines()]
quality = json.loads(QUALITY.read_text())
data = {"timing": {}, "quality": {}, "sources": [], "bootstrap_seed": 20260930,
        "bootstrap_resamples": 20000,
        "timing_formula": "median over 16 cases of 100*(1-mapped_pipeline_ms/native_pipeline_ms); paired by case and implementation arm",
        "timing_scope": "Cold metadata; co-resident models; source prefill, tokenization/alignment, translation and target first-logit forward included; loading, warmups, serialization and later generation excluded",
        "limitations": ["Timing belongs to original v8 checkpoint, not later retrained step-256 checkpoint.",
                       "Quality sets differ between earlier and retrained checkpoints; no paired causal training comparison.",
                       "Each set reuses underlying documents across length variants.",
                       "Repeated-filler synthetic recall on local M2 Max, not realistic long-document language understanding.",
                       "Native-relative timing analysis is descriptive; original benchmark gate compared optimized transfer to original transfer.",
                       "Later evaluation contains instrumented raw timers but no comparable speed benchmark was established."]}

for path in (BENCH, QUALITY):
    data["sources"].append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


def wilson(k, n):
    z = NormalDist().inv_cdf(0.975)
    p, den = k / n, 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [100*max(0, center-half), 100*min(1, center+half)]


for label, arm in ARMS.items():
    data["timing"][label] = {}
    for length in LENGTHS:
        selected = [r for r in rows if r["bucket"] == length and r["case_id"].startswith("test-") and r["arm"] == arm]
        mapped = {r["case_id"]: r for r in selected if r["control"] == "mapped"}
        native = {r["case_id"]: r for r in selected if r["control"] == "native"}
        assert len(mapped) == len(native) == 16 and mapped.keys() == native.keys()
        pairs = [{"case_id": key, "mapped_ms": mapped[key]["pipeline_ms"], "native_ms": native[key]["pipeline_ms"]} for key in sorted(mapped)]
        savings = np.array([100*(1-p["mapped_ms"]/p["native_ms"]) for p in pairs])
        rng = np.random.default_rng(20260930)
        boot = np.median(savings[rng.integers(0, len(savings), size=(20000, len(savings)))], axis=1)
        data["timing"][label][length] = {"n": 16, "median_saved_pct": float(np.median(savings)),
            "bootstrap95_pct": np.quantile(boot, [.025, .975]).tolist(),
            "median_native_ms": float(np.median([p["native_ms"] for p in pairs])),
            "median_mapped_ms": float(np.median([p["mapped_ms"] for p in pairs])), "pairs": pairs}
        correct = sum(bool(r["correct_original"]) and bool(r["eos"]) for r in mapped.values())
        assert correct == (16 if length == 90 else 11)
        assert all(r["correct_original"] and r["eos"] for r in native.values())
        assert all(not r["target_prefix_forwarded"] for r in mapped.values())
        if label == "optimized":
            m = quality["metrics"][str(length)]["arms"]
            data["quality"][length] = {
                "earlier_correct": correct, "earlier_n": 16, "earlier_pct": 100*correct/16,
                "earlier_wilson95": wilson(correct, 16), "earlier_native_pct": 100,
                "retrained_correct": m["mapped"]["exact_eos"], "retrained_n": m["mapped"]["count"],
                "retrained_pct": 100*m["mapped"]["exact_eos"]/m["mapped"]["count"],
                "retrained_wilson95": wilson(m["mapped"]["exact_eos"], m["mapped"]["count"]),
                "retrained_native_pct": 100*m["native"]["exact_eos"]/m["native"]["count"],
            }

assert [data["quality"][x]["retrained_correct"] for x in LENGTHS] == [192, 184, 173, 178]
(OUT / "scaling-data.json").write_text(json.dumps(data, indent=2) + "\n")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11,
    "axes.edgecolor": "#444444", "axes.linewidth": .8, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK, "svg.fonttype": "none", "savefig.facecolor": "white"})


def frame(title, subtitle, ylabel):
    fig, ax = plt.subplots(figsize=(9.0, 6.5))
    fig.subplots_adjust(left=.105, right=.967, bottom=.28, top=.70)
    fig.suptitle(title, x=.105, y=.982, ha="left", fontsize=18, fontweight="semibold")
    fig.text(.105, .905, subtitle, fontsize=10.5, color=GRAY)
    ax.set_xscale("log", base=2)
    ax.set_xlim(65, 1420)
    ax.set_xticks(LENGTHS, ["90", "256", "512", "1,024"])
    ax.minorticks_off()
    ax.set_xlabel("Nominal Qwen prefix length (tokens; logarithmic spacing)", labelpad=10)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e4e4", lw=.65)
    ax.set_axisbelow(True)
    return fig, ax


def errorline(ax, values, bounds, color, marker, label, ls="-"):
    y = np.array(values)
    b = np.array(bounds)
    err = np.maximum(0, np.vstack([y-b[:, 0], b[:, 1]-y]))
    return ax.errorbar(LENGTHS, y, yerr=err, color=color, marker=marker, ms=5.5,
        lw=1.7, ls=ls, elinewidth=1, capsize=3.5, label=label, zorder=4)


q = [data["quality"][x] for x in LENGTHS]
fig, ax = frame("Quality vs context length", "TinyLlama-1.1B → Qwen3-4B  |  Eight facts + repeated filler", "Exact-answer accuracy (%)")
ax.set_ylim(0, 114)
ax.set_yticks([0, 25, 50, 75, 100])
ax.axhline(100, color=GRAY, lw=.7, ls=":", zorder=1)
native, = ax.plot(LENGTHS, [r["retrained_native_pct"] for r in q], color=INK, lw=1.1, ls="--",
    marker="s", mfc="white", ms=5, label="Native Qwen (retrained test set)", zorder=3)
early = errorline(ax, [r["earlier_pct"] for r in q], [r["earlier_wilson95"] for r in q], BLUE, "o", "Earlier timed checkpoint (n = 16 per length)")
new = errorline(ax, [r["retrained_pct"] for r in q], [r["retrained_wilson95"] for r in q], ORANGE, "^", "Retrained checkpoint (n = 192 per length; speed unbenchmarked)")
for x, r in zip(LENGTHS, q):
    if x != 90:
        ax.annotate(f"{r['retrained_pct']:.1f}%", (x, r["retrained_pct"]), xytext=(-8, -24),
                    textcoords="offset points", ha="right", fontsize=10, color=ORANGE)
        ax.annotate(f"{r['earlier_pct']:.1f}%", (x, r["earlier_pct"]), xytext=(10, -16),
                    textcoords="offset points", ha="left", fontsize=10, color=BLUE)
ax.annotate("Both 100%", (90, 100), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10)
fig.legend(handles=[early, new, native], loc="upper left", bbox_to_anchor=(.098, .870), frameon=False, fontsize=10,
           handlelength=2.6, labelspacing=.6)
quality_notes = [
    "Bars: pointwise 95% Wilson intervals. Different test sets; the training comparison is not paired.",
    "Native Qwen scored 100% in the earlier timed run (dotted line), and 99.0–100% on the retrained test set.",
    "Length variants repeat the same documents. Added length is filler, not additional facts.",
    "Source: compatibility benchmark + diversity held-out evaluation; September 28–29, 2026.",
]
for i, s in enumerate(quality_notes): fig.text(.105, .144-i*.027, s, fontsize=9, color=GRAY)
fig.savefig(OUT / "quality-vs-tokens.png", dpi=240)
fig.savefig(OUT / "quality-vs-tokens.svg")
plt.close(fig)

fig, ax = frame("Time saved vs native Qwen prefill", "End-to-end time to first token  |  Earlier v8 checkpoint only  |  Apple M2 Max", "Time saved vs native Qwen (%)")
ax.set_ylim(-27, 58)
ax.set_yticks([-20, 0, 20, 40])
ax.axhline(0, color=INK, lw=1.1)
handles = []
for name, color, marker, label, ls in [
    ("optimized", BLUE, "o", "Optimized transfer pipeline", "-"),
    ("original", GRAY, "D", "Original transfer pipeline (same benchmark)", "--"),
]:
    rr = [data["timing"][name][x] for x in LENGTHS]
    handles.append(errorline(ax, [r["median_saved_pct"] for r in rr], [r["bootstrap95_pct"] for r in rr], color, marker, label, ls))
    for x, r in zip(LENGTHS, rr):
        y = r["bootstrap95_pct"][1] + 3 if name == "optimized" else r["bootstrap95_pct"][0] - 4.5
        ax.text(x, y, f"{r['median_saved_pct']:+.1f}%", color=color, ha="center", fontsize=10)
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.098, .858), frameon=False, fontsize=10,
           handlelength=2.6, labelspacing=.6)
ax.text(.99, .98, "Positive = faster · Negative = slower", transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=GRAY)
time_notes = [
    "Savings = median of 16 paired per-case [100 × (1 − transfer time / native time)] values per length.",
    "Bars: 95% case-bootstrap intervals (20,000 resamples). Models resident; warmups excluded.",
    "Transfer includes source prefill + alignment + translation + Qwen's question/first-token computation.",
    "Both pipelines have the BLUE quality curve above; these timings do not belong to the retrained model.",
    "Source: September 28 compatibility benchmark; native-relative savings are descriptive measurements.",
]
for i, s in enumerate(time_notes): fig.text(.105, .156-i*.027, s, fontsize=9, color=GRAY)
fig.savefig(OUT / "time-saved-vs-tokens.png", dpi=240)
fig.savefig(OUT / "time-saved-vs-tokens.svg")
plt.close(fig)
print(json.dumps({"quality": str(OUT / "quality-vs-tokens.png"), "timing": str(OUT / "time-saved-vs-tokens.png"),
    "optimized_savings_pct": {x: data["timing"]["optimized"][x]["median_saved_pct"] for x in LENGTHS},
    "verified_case_pairs": 128}, indent=2))
