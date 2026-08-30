from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "three-way-benchmark"
CAMPAIGN = json.loads((ROOT / "summary.json").read_text())
NATIVE_70B = json.loads((RAW / "native-70b.json").read_text())
NATIVE_8B = json.loads((RAW / "native-8b.json").read_text())
TRANSFER = json.loads((RAW / "transferred-70b-to-8b.json").read_text())

LABELS = ["Native 8B", "70B→8B KV", "Native 70B"]
COLORS = ["#64748b", "#22c55e", "#38bdf8"]
HELDOUT = CAMPAIGN["untouched_heldout"]


def bar(filename: str, title: str, values: list[float], displays: list[str], ylabel: str) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.2), dpi=160)
    figure.patch.set_facecolor("#101722")
    axis.set_facecolor("#101722")
    bars = axis.bar(LABELS, values, color=COLORS, width=0.62)
    maximum = max(values) * 1.2 if max(values) else 1
    axis.set_ylim(0, maximum)
    axis.set_title(title, color="#f7fafc", fontsize=17, fontweight="bold", pad=18)
    axis.set_ylabel(ylabel, color="#9fb0c4", fontsize=11)
    axis.tick_params(axis="x", colors="#cbd5e1", labelsize=10)
    axis.tick_params(axis="y", colors="#8091a7", labelsize=9)
    axis.grid(axis="y", color="#243244", linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#64748b")
    for item, text in zip(bars, displays, strict=True):
        axis.text(
            item.get_x() + item.get_width() / 2,
            item.get_height() + maximum * 0.025,
            text,
            ha="center",
            va="bottom",
            color="#f7fafc",
            fontsize=12,
            fontweight="bold",
        )
    figure.tight_layout(pad=2)
    figure.savefig(ROOT / filename, format="png", facecolor=figure.get_facecolor())
    plt.close(figure)


accuracy = [
    float(HELDOUT["native_accuracy"]),
    float(HELDOUT["transfer_accuracy"]),
    float(HELDOUT["source_70b_accuracy"]),
]
correct = [
    int(HELDOUT["native_correct"]),
    int(HELDOUT["transfer_correct"]),
    int(HELDOUT["source_70b_correct"]),
]
count = int(HELDOUT["count"])
ttft = [
    float(NATIVE_8B["median_ttft_seconds"]),
    float(TRANSFER["median_end_to_end_ttft_seconds"]),
    float(NATIVE_70B["median_ttft_seconds"]),
]
tps = [
    float(NATIVE_8B["median_decode_tps"]),
    float(TRANSFER["median_decode_tps"]),
    float(NATIVE_70B["median_decode_tps"]),
]
total = [
    float(NATIVE_8B["median_fixed_length_total_seconds"]),
    float(TRANSFER["median_end_to_end_fixed_length_total_seconds"]),
    float(NATIVE_70B["median_fixed_length_total_seconds"]),
]

bar(
    "three_way_accuracy.png",
    "Untouched heldout audio accuracy (n=71)",
    [value * 100 for value in accuracy],
    [f"{value * 100:.1f}%\n({hits}/{count})" for value, hits in zip(accuracy, correct, strict=True)],
    "Accuracy (%)",
)
bar(
    "three_way_ttft.png",
    "Warm-model audio-to-first-token latency",
    [value * 1000 for value in ttft],
    [f"{value * 1000:.1f} ms" for value in ttft],
    "TTFT (milliseconds, lower is better)",
)
bar(
    "three_way_tps.png",
    "Decode-only throughput on 2× H100 host",
    tps,
    [f"{value:.2f}" for value in tps],
    "Generated tokens / second (higher is better)",
)
bar(
    "three_way_total_128_tokens.png",
    "Warm-model time for audio plus 128 generated tokens",
    total,
    [f"{value:.3f} s" for value in total],
    "Total seconds (lower is better)",
)

summary = {
    "protocol": {
        "quality": "VoiceBench OpenBookQA untouched heldout indices 384-454",
        "timing_sample_index": 386,
        "warmups": 1,
        "repeats": 5,
        "forced_output_tokens": 128,
        "model_loading_excluded": True,
        "transfer_transport": TRANSFER["transport"],
        "transfer_source_timing": "sum of source-stage component medians from the serialized public workflow",
    },
    "arms": {
        "native_8b": {
            "correct": correct[0],
            "count": count,
            "accuracy": accuracy[0],
            "median_ttft_seconds": ttft[0],
            "median_decode_tps": tps[0],
            "median_audio_plus_128_tokens_seconds": total[0],
        },
        "transferred_70b_to_8b": {
            "correct": correct[1],
            "count": count,
            "accuracy": accuracy[1],
            "median_ttft_seconds": ttft[1],
            "median_decode_tps": tps[1],
            "median_audio_plus_128_tokens_seconds": total[1],
        },
        "native_70b": {
            "correct": correct[2],
            "count": count,
            "accuracy": accuracy[2],
            "median_ttft_seconds": ttft[2],
            "median_decode_tps": tps[2],
            "median_audio_plus_128_tokens_seconds": total[2],
        },
    },
    "comparisons": {
        "transfer_accuracy_gain_over_8b_points": (accuracy[1] - accuracy[0]) * 100,
        "transfer_accuracy_gap_to_70b_points": (accuracy[2] - accuracy[1]) * 100,
        "transfer_tps_retained_vs_8b": tps[1] / tps[0],
        "transfer_ttft_vs_8b": ttft[1] / ttft[0],
        "transfer_ttft_vs_70b": ttft[1] / ttft[2],
        "transfer_128_token_time_vs_8b": total[1] / total[0],
        "transfer_128_token_speedup_vs_70b": total[2] / total[1],
    },
}
(ROOT / "three_way_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
