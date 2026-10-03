"""Measured stage breakdown; do not mix this run with optimized total timings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT / "results/cross-family-20260925/mps-length-sweep-v1/length-sweep-rows.jsonl"
LENGTHS = [90, 256, 512, 1024]
ROWS = [json.loads(line) for line in SOURCE.read_text().splitlines()]
COLORS = {
    "qwen_native": "#414A55",
    "tiny_prefill": "#2368A0",
    "translation": "#CF702A",
    "qwen_question": "#398978",
    "overhead": "#D1D4D8",
}
LABELS = {
    "qwen_native": "Qwen: full prefix + question",
    "tiny_prefill": "TinyLlama: prefix prefill",
    "translation": "Translation + target-cache construction",
    "qwen_question": "Qwen: question with translated cache",
    "overhead": "Token alignment + other overhead",
}
data = {
    "source": str(SOURCE.relative_to(ROOT)),
    "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "statistic": "Arithmetic mean of 16 cases per arm and length; components add to mean outer wall time.",
    "scope": "Earlier frozen v8 checkpoint, sequential dense alignment, local MPS, synchronized stages; time through first logits.",
    "limitations": [
        "These are not component timings for the later optimized 25.6% savings benchmark.",
        "These are not component timings for the retrained orange quality curve.",
        "Loading and generation after first logits are excluded; both models are resident.",
        "Same 16 underlying fact/question cases repeated at four lengths with neutral filler.",
        "Native Qwen timing fuses prefix and question; no isolated native prefix-only timer exists in this run.",
    ],
    "component_definitions": {
        "qwen_native": "native_full_first_forward_ms",
        "tiny_prefill": "source_prefill_ms",
        "translation": "mapping_target_cache_ms: learned mapper and target RoPE/cache construction",
        "qwen_question": "recipient_first_forward_ms: suffix-only first forward",
        "overhead": "tokenize_alignment_ms + inverse_rope_pool_ms + outer wall time minus all instrumented stages",
    },
    "buckets": {},
}

for length in LENGTHS:
    data["buckets"][length] = {}
    for arm in ("native", "mapped"):
        selected = [r for r in ROWS if r["bucket_target_tokens"] == length and r["arm"] == arm]
        assert len(selected) == 16
        assert all(r["pipeline_latency_comparable"] for r in selected)
        components = []
        for row in selected:
            stage = {k: (v or 0.0) for k, v in row["stage_ms"].items()}
            residual = row["pipeline_to_first_token_ms"] - sum(stage.values())
            assert residual >= 0
            values = {
                "qwen_native": stage["native_full_first_forward_ms"],
                "tiny_prefill": stage["source_prefill_ms"],
                "translation": stage["mapping_target_cache_ms"],
                "qwen_question": stage["recipient_first_forward_ms"],
                "overhead": stage["tokenize_alignment_ms"] + stage["inverse_rope_pool_ms"] + residual,
            }
            assert np.isclose(sum(values.values()), row["pipeline_to_first_token_ms"])
            components.append({"case_id": row["case_id"], "components_ms": values,
                               "total_ms": row["pipeline_to_first_token_ms"]})
        mean = {k: float(np.mean([r["components_ms"][k] for r in components])) for k in COLORS}
        total = float(np.mean([r["total_ms"] for r in components]))
        assert np.isclose(sum(mean.values()), total)
        data["buckets"][length][arm] = {"n": 16, "mean_components_ms": mean, "mean_total_ms": total,
                                       "cases": components}

(OUT / "timing-breakdown-data.json").write_text(json.dumps(data, indent=2) + "\n")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11,
                     "axes.edgecolor": "#555555", "axes.linewidth": .8,
                     "text.color": "#202020", "axes.labelcolor": "#202020", "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(10.4, 7.6))
fig.subplots_adjust(left=.10, right=.975, bottom=.245, top=.705)
fig.text(.10, .963, "Where the prefill time goes", fontsize=20, fontweight="semibold", va="top")
fig.text(.10, .906, "Earlier, unoptimized run · mean of 16 cases per length", fontsize=12, color="#626262")
legend_order = ["qwen_native", "tiny_prefill", "translation", "qwen_question", "overhead"]
fig.legend(handles=[Patch(facecolor=COLORS[k], label=LABELS[k]) for k in legend_order],
           loc="upper left", bbox_to_anchor=(.093, .879), ncol=2, frameon=False,
           fontsize=10, columnspacing=2, handlelength=1.4)

x = np.arange(4)
width = .30
for arm, offset, name in [("native", -.18, "Native"), ("mapped", .18, "Transfer")]:
    bottom = np.zeros(4)
    order = ["qwen_native", "tiny_prefill", "translation", "qwen_question", "overhead"]
    for key in order:
        heights = np.array([data["buckets"][length][arm]["mean_components_ms"][key] for length in LENGTHS])
        ax.bar(x + offset, heights, width, bottom=bottom, color=COLORS[key], linewidth=0, zorder=3)
        # Label every substantial component in the longest-context pair.
        if heights[-1] > 100:
            ax.text(x[-1]+offset, bottom[-1]+heights[-1]/2, f"{heights[-1]:,.0f}",
                    ha="center", va="center", fontsize=9.5,
                    color="#202020" if key == "overhead" else "white", fontweight="medium")
        bottom += heights
    for i, total in enumerate(bottom):
        ax.text(x[i]+offset, total+45, f"{total:,.0f}", ha="center", va="bottom", fontsize=10)
        ax.text(x[i]+offset, -.035, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color="#626262")

ax.set_xticks(x, [f"{n:,}" for n in LENGTHS])
ax.tick_params(axis="x", length=0, pad=32, labelsize=12)
ax.set_xlabel("Nominal Qwen prefix length (tokens)", labelpad=12)
ax.set_ylabel("Time through first logits (ms)")
ax.set_ylim(0, 2820)
ax.set_yticks(np.arange(0, 2501, 500), [f"{n:,}" for n in range(0, 2501, 500)])
ax.grid(axis="y", color="#E3E3E3", linewidth=.8, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.set_axisbelow(True)
fig.text(.10, .099, "Stage breakdown is unavailable for the optimized benchmark and the retrained orange curve.",
         fontsize=10, fontweight="medium")
fig.text(.10, .043, "Overhead includes tokenization, alignment, inverse RoPE, pooling and remaining wall time.\n"
         "Both models resident on local MPS; loading and later generation excluded. Means are additive; variability not shown.",
         fontsize=9, color="#626262", linespacing=1.5)
for suffix in ("png", "svg"):
    fig.savefig(OUT / f"timing-breakdown.{suffix}", dpi=240, facecolor="white")
plt.close(fig)
print(json.dumps({arm: {k: v for k, v in values.items() if k != "cases"}
                  for arm, values in data["buckets"][1024].items()}, indent=2))
print(OUT / "timing-breakdown.png")
