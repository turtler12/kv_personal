"""Scientific figures from accepted scalar metadata; never opens model tensors."""

from pathlib import Path
import hashlib
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
B = ROOT.parent
BLUE = "#2668A7"
ORANGE = "#D47B08"
GREEN = "#167D78"
RED = "#BC4141"
INK = "#172B3A"
GRAY = "#546574"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.titleweight": "bold",
        "savefig.facecolor": "white",
    }
)


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


length, lb = read(
    REPO / "results/cross-family-20260925/mps-length-sweep-v1/summary.json"
)
score, sb = read(
    REPO
    / "results/cache-alignment-optimization-20260928/compat-dense-benchmark-v1/mps-v1/score.json"
)
comparison, eb = read(
    B / "qwen-granite-direct-map-quality-v1/evaluation-v1/comparison-v1.json"
)
acceptance, ab = read(
    B
    / "qwen-granite-direct-map-quality-v1/evaluation-v1/evaluation-independent-acceptance-v1.json"
)
review, rb = read(
    REPO
    / "results/cache-alignment-optimization-20260928/compat-dense-benchmark-v1/independent-review-mps-v1.json"
)
status, status_binding = read(ROOT / "qualification-status-snapshot.json")
assert (
    status["qualified_paths"] == status["certified_routes"] == 0
    and status["required_routes"] == 48
)
assert (
    sb["sha256"] == review["outputs"]["score.json"] and not review["latency_certified"]
)
assert (
    lb["sha256"] == "9e153b27420b5a37412124f641b89c9a6bcb6b5763be9938edd2e02125a02a74"
)
assert (
    eb["sha256"] == "84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e"
)
assert (
    ab["sha256"] == "cf15aafed5e8600c45c33c490f2cfcbe51ab87517590956d9b16f19f763c83c4"
)
assert (
    rb["sha256"] == "f4a45b1ff1846fd37a2e378dad4997fbc0b6dfddff2c53e95ead2cf2e7ec9b03"
)
length_verification, lvb = read(
    REPO / "results/cross-family-20260925/length-sweep-v1/verification.json"
)
assert (
    length_verification["verification_passed"]
    and length_verification["recomputed_summary"] == length
)
assert (
    not length["quality_certified"]
    and not comparison["route_qualified"]
    and score["passed"]
)
tokens = ["90", "256", "512", "1024"]
actual = [91, 258, 514, 1026]
xx = np.arange(4)
rows = []
for token, t in zip(tokens, actual):
    bucket = length["buckets"][token]
    assert bucket["native"]["count"] == bucket["mapped"]["count"] == 16
    rows.append(
        {
            "requested_tokens": int(token),
            "actual_qwen_tokens": t,
            "native_correct": bucket["native"]["correct"],
            "mapped_correct": bucket["mapped"]["correct"],
            "n": 16,
            "native_ms": bucket["native"]["median_pipeline_to_first_token_ms"],
            "mapped_ms": bucket["mapped"]["median_pipeline_to_first_token_ms"],
        }
    )
opt = [
    {
        "tokens": int(t),
        "n": score["speed"][t]["count"],
        "paired_latency_ratio": score["speed"][t]["median_paired_ratio"],
        "latency_reduction_pct": 100 * (1 - score["speed"][t]["median_paired_ratio"]),
    }
    for t in tokens[1:]
]
quality = []
for bucket in ["approximately-256", "approximately-512"]:
    q = comparison["buckets"][bucket]
    a = q["candidates"]
    assert q["paired_kl_improvements"] == 0 and q["paired_cases"] == 32
    quality.append(
        {
            "bucket": bucket,
            "n": 32,
            "control_kl": a["pure_kl_control_endpoint_03456"]["mean_mapped_native_kl"],
            "direct_kl": a["direct_map_endpoint_03456"]["mean_mapped_native_kl"],
            "control_nll_delta": a["pure_kl_control_endpoint_03456"][
                "mean_mapped_nll_delta"
            ],
            "direct_nll_delta": a["direct_map_endpoint_03456"]["mean_mapped_nll_delta"],
            "direct_paired_wins": 0,
        }
    )
data = {
    "sources": {
        "qualification_status_snapshot": status_binding,
        "length": lb,
        "length_verification": lvb,
        "optimization_score": sb,
        "optimization_review": rb,
        "direct_map_comparison": eb,
        "direct_map_acceptance": ab,
    },
    "historical_tinyllama_qwen": rows,
    "optimization": opt,
    "qwen3_granite": quality,
    "qualified_routes": 0,
    "required_routes": 48,
    "caveats": [
        "Different cohorts and hardware are separate panels, not pooled.",
        "Pilot: frozen v8, 8 fixed facts, 16 repeated probes per length; exact color and EOS.",
        "MPS resident synchronized first-logit latency excludes loading, disk and network.",
        "Optimization ratios compare two implementations of mapped transfer, not native receiver.",
        "GH200 KL is divergence from native next-token distributions, not answer accuracy.",
        "Layer-map comparison changes routing and endpoint weights; not causal isolation.",
    ],
}
(ROOT / "results-data.json").write_text(
    json.dumps(data, indent=2, sort_keys=True) + "\n"
)
fig, axs = plt.subplots(2, 2, figsize=(14.6, 11))
fig.subplots_adjust(
    left=0.08, right=0.96, bottom=0.18, top=0.79, wspace=0.27, hspace=0.68
)
fig.text(
    0.055,
    0.955,
    "Cross-model KV cache transfer: measured results",
    fontsize=23,
    fontweight="bold",
)
fig.text(
    0.055,
    0.918,
    "A small-task demonstration works; longer-context quality and the full model system remain unresolved.",
    fontsize=12,
    color=GRAY,
)
fig.text(
    0.055,
    0.867,
    "0 / 48 required routes quality-qualified",
    fontsize=16,
    fontweight="bold",
    color=RED,
)
fig.text(
    0.96,
    0.871,
    "Verified results • 6 Oct 2026 UTC",
    ha="right",
    fontsize=10,
    color=GRAY,
)
a = axs[0, 0]
a.plot(
    xx,
    [100 * r["native_correct"] / 16 for r in rows],
    "-o",
    color=BLUE,
    lw=2.6,
    label="Native Qwen",
)
a.plot(
    xx,
    [100 * r["mapped_correct"] / 16 for r in rows],
    "-o",
    color=ORANGE,
    lw=2.6,
    label="Translated TinyLlama cache",
)
for x, r in zip(xx, rows):
    a.annotate(
        f"{r['mapped_correct']}/16",
        (x, 100 * r["mapped_correct"] / 16),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        color=ORANGE,
        fontweight="bold",
    )
a.set(
    xticks=xx,
    xticklabels=actual,
    ylim=(0, 111),
    yticks=[0, 25, 50, 75, 100],
    xlabel="Actual Qwen prefix tokens",
    ylabel="Exact answer + EOS (%)",
    title="A   Historical pilot: answer accuracy",
)
a.legend(loc="lower left", frameon=False, fontsize=10)
a.grid(axis="y", alpha=0.22)
a.text(
    0,
    -0.31,
    "Frozen translator; 8 facts + neutral filler.\n16 repeated probes per length; descriptive, small-task evidence.",
    transform=a.transAxes,
    fontsize=9.5,
    color=GRAY,
)
a = axs[0, 1]
a.plot(
    xx,
    [r["native_ms"] / 1000 for r in rows],
    "-o",
    color=BLUE,
    lw=2.6,
    label="Native Qwen",
)
a.plot(
    xx,
    [r["mapped_ms"] / 1000 for r in rows],
    "-o",
    color=ORANGE,
    lw=2.6,
    label="Translated TinyLlama cache",
)
a.set(
    xticks=xx,
    xticklabels=actual,
    ylim=(0, 2.9),
    xlabel="Actual Qwen prefix tokens",
    ylabel="Median first-logit pipeline (seconds)",
    title="B   Same pilot: latency on local MPS",
)
a.legend(loc="upper left", frameon=False, fontsize=10)
a.grid(axis="y", alpha=0.22)
for key, dy, c in [("native_ms", 13, BLUE), ("mapped_ms", -20, ORANGE)]:
    a.annotate(
        f"{rows[-1][key] / 1000:.2f} s",
        (3, rows[-1][key] / 1000),
        xytext=(-7, dy),
        textcoords="offset points",
        ha="right",
        color=c,
        fontweight="bold",
    )
a.text(
    0,
    -0.31,
    "Resident models; source prefill is included.\nModel loading, disk and network are excluded.",
    transform=a.transAxes,
    fontsize=9.5,
    color=GRAY,
)
a = axs[1, 0]
bars = a.bar(
    [0, 1, 2], [x["latency_reduction_pct"] for x in opt], color=GREEN, width=0.55
)
for bar, row in zip(bars, opt):
    a.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.7,
        f"{row['latency_reduction_pct']:.1f}%",
        ha="center",
        fontweight="bold",
        color=GREEN,
    )
a.set(
    xticks=[0, 1, 2],
    xticklabels=["256", "512", "1024"],
    ylim=(0, 27),
    xlabel="Requested prefix tokens",
    ylabel="Median paired latency reduction (%)",
    title="C   Fixed-range alignment benchmark on MPS",
)
a.grid(axis="y", alpha=0.22)
a.set_axisbelow(True)
a.text(
    0,
    -0.31,
    "Mapped: sparse-overlap-cold vs dense-sequential-cold.\n8,192 identical logit comparisons; timing not latency-certified.",
    transform=a.transAxes,
    fontsize=9.5,
    color=GRAY,
)
a = axs[1, 1]
x = np.arange(2)
w = 0.34
for offset, key, color, label in [
    (-w / 2, "control_kl", BLUE, "Control layer map"),
    (w / 2, "direct_kl", ORANGE, "Selected layer map"),
]:
    bars = a.bar(
        x + offset, [q[key] for q in quality], width=w, color=color, label=label
    )
    for bar, q in zip(bars, quality):
        a.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.14,
            f"{q[key]:.3f}",
            ha="center",
            fontsize=10,
            color=color,
            fontweight="bold",
        )
a.axhline(0.02, linestyle="--", color=RED, lw=1.2)
a.set(
    xticks=x,
    xticklabels=["~256", "~512"],
    ylim=(0, 7.9),
    xlabel="Prefix bucket",
    ylabel="Mean KL from native output (lower is better)",
    title="D   Recent Qwen3 → Granite on GH200",
)
a.legend(loc="upper left", frameon=False, fontsize=9.5)
a.grid(axis="y", alpha=0.22)
a.set_axisbelow(True)
a.text(
    0,
    -0.31,
    "32 paired cases/bucket; selected map lost all 64 comparisons.\nBoth exceed the 0.02 reference. KL is not answer accuracy.",
    transform=a.transAxes,
    fontsize=9.5,
    color=GRAY,
)
fig.text(
    0.055,
    0.035,
    "Read each panel within its own experiment. These results do not establish general-purpose, quality-preserving transfer.\nFull data, accepted source bindings, hardware and measurement definitions are saved in results-data.json.",
    fontsize=10,
    color=GRAY,
)
for ext in ["png", "pdf", "svg"]:
    fig.savefig(ROOT / ("results-overview." + ext), dpi=180)
plt.close(fig)
print(ROOT / "results-overview.png")
