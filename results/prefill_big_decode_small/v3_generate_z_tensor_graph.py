import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "v3_z_tensor_distances.json"
OUT = ROOT / "v3_z_tensor_distances.png"
SUMMARY = ROOT / "v3_z_tensor_distance_summary.json"
d = json.loads(DATA.read_text())
pairs = {
    "Aligned source → target": "nearest_depth_aligned_source_to_native_target",
    "Ridge mapped → target": "ridge_mapped_to_native_target",
    "Ridge + residual NN → target": "ridge_plus_residual_to_native_target",
    "Aligned source → ridge": "nearest_depth_aligned_source_to_ridge_mapped",
}
colors = ["#6b7280", "#f28e2b", "#af7aa1", "#4e79a7"]


def vals(pair, kind, metric):
    return np.array(
        [
            s["pairwise_distances"][pair]["aggregate"][kind][metric]
            for s in d["samples"]
        ],
        float,
    )


def layer_vals(pair, kind, metric):
    return np.array(
        [
            [
                r["aggregate"][kind][metric]
                for r in s["pairwise_distances"][pair]["per_target_layer"]
            ]
            for s in d["samples"]
        ],
        float,
    )


token_counts = [sample["tokens"] for sample in d["samples"]]
summary = {
    "schema_version": "qwen3-32b-to-8b-kv-distance-summary/v1",
    "samples": len(d["samples"]),
    "token_counts": token_counts,
    "total_tokens": sum(token_counts),
    "minimum_tokens": min(token_counts),
    "maximum_tokens": max(token_counts),
    "comparisons": {},
}
for label, pair in pairs.items():
    summary["comparisons"][label] = {}
    for kind in ("key", "value"):
        summary["comparisons"][label][kind] = {
            m: {
                "mean": float(vals(pair, kind, m).mean()),
                "sample_sd": float(vals(pair, kind, m).std(ddof=1)),
            }
            for m in ("nrmse", "cosine", "residual_target_norm", "r2")
        }
SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

fig, axs = plt.subplots(2, 2, figsize=(17, 11), constrained_layout=True)
x = np.arange(2)
width = 0.2
center_offset = (len(pairs) - 1) / 2
for i, (label, pair) in enumerate(pairs.items()):
    means = [vals(pair, k, "nrmse").mean() for k in ("key", "value")]
    sds = [vals(pair, k, "nrmse").std(ddof=1) for k in ("key", "value")]
    bars = axs[0, 0].bar(
        x + (i - center_offset) * width,
        means,
        width,
        yerr=sds,
        label=label,
        color=colors[i],
        capsize=4,
    )
    for b, v in zip(bars, means):
        axs[0, 0].text(
            b.get_x() + b.get_width() / 2,
            v + 0.035,
            f"{v:.2f}",
            ha="center",
            fontsize=10,
        )
axs[0, 0].set_xticks(x, ["Keys", "Values"])
axs[0, 0].set_ylabel("NRMSE, lower is better")
axs[0, 0].set_title("Overall tensor error")
axs[0, 0].grid(axis="y", alpha=0.25)
for i, (label, pair) in enumerate(pairs.items()):
    means = [vals(pair, k, "cosine").mean() for k in ("key", "value")]
    sds = [vals(pair, k, "cosine").std(ddof=1) for k in ("key", "value")]
    bars = axs[0, 1].bar(
        x + (i - center_offset) * width,
        means,
        width,
        yerr=sds,
        label=label,
        color=colors[i],
        capsize=4,
    )
    for b, v in zip(bars, means):
        axs[0, 1].text(
            b.get_x() + b.get_width() / 2,
            v + 0.025,
            f"{v:.2f}",
            ha="center",
            fontsize=10,
        )
axs[0, 1].set_xticks(x, ["Keys", "Values"])
axs[0, 1].set_ylabel("Cosine similarity, higher is better")
axs[0, 1].set_ylim(-0.1, 1.08)
axs[0, 1].set_title("Overall tensor direction similarity")
axs[0, 1].grid(axis="y", alpha=0.25)
for ax, kind, title in [
    (axs[1, 0], "key", "Key error by target layer"),
    (axs[1, 1], "value", "Value error by target layer"),
]:
    for i, (label, pair) in enumerate(list(pairs.items())[:3]):
        a = layer_vals(pair, kind, "nrmse")
        mean = a.mean(0)
        sd = a.std(0, ddof=1)
        layers = np.arange(len(mean))
        ax.plot(layers, mean, label=label, color=colors[i], lw=2)
        ax.fill_between(layers, mean - sd, mean + sd, color=colors[i], alpha=0.15)
    ax.set_xlabel("8B target layer")
    ax.set_ylabel("NRMSE, lower is better")
    ax.set_title(title)
    ax.grid(alpha=0.25)
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=12
)
fig.suptitle(
    "Qwen3-32B → Qwen3-8B KV tensor distances\n"
    "8 untouched FineWeb-Edu prefixes, 136–1,024 tokens; mean ± sample SD",
    fontsize=18,
)
fig.savefig(OUT, dpi=180, bbox_inches="tight")
print(OUT)
