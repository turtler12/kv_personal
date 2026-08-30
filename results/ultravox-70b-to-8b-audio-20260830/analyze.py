from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
VALIDATION = RAW / "ridge-arms/normalized-k2-ridge-10-train0-319-eval320-383.json"
HELDOUT = RAW / "ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.json"


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = probability * (len(ordered) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_quality(rows: list[dict[str, object]]) -> dict[str, object]:
    transfer = [int(bool(row["correct"])) for row in rows]
    native = [int(bool(row["native_8b_correct"])) for row in rows]
    gains = sum(a == 1 and b == 0 for a, b in zip(transfer, native, strict=True))
    losses = sum(a == 0 and b == 1 for a, b in zip(transfer, native, strict=True))
    discordant = gains + losses
    exact_p = (
        sum(math.comb(discordant, k) for k in range(gains, discordant + 1))
        / (2**discordant)
        if discordant
        else 1.0
    )
    rng = random.Random(20260830)
    differences = []
    for _ in range(50_000):
        sampled = [rng.randrange(len(rows)) for _ in rows]
        differences.append(
            sum(transfer[i] - native[i] for i in sampled) / len(sampled)
        )
    return {
        "count": len(rows),
        "transfer_correct": sum(transfer),
        "transfer_accuracy": statistics.mean(transfer),
        "native_correct": sum(native),
        "native_accuracy": statistics.mean(native),
        "absolute_gain": statistics.mean(transfer) - statistics.mean(native),
        "transfer_only_correct": gains,
        "native_only_correct": losses,
        "one_sided_exact_mcnemar_p": exact_p,
        "paired_bootstrap_absolute_gain_95ci": [
            percentile(differences, 0.025),
            percentile(differences, 0.975),
        ],
        "bootstrap_draws": len(differences),
        "bootstrap_seed": 20260830,
    }


def svg_bar(path: Path, title: str, labels: list[str], values: list[float], suffix: str) -> None:
    colors = ["#8a94a6", "#1f77b4", "#2ca02c"]
    width, height = 800, 500
    plot_top, plot_bottom = 80, 410
    bar_width = 150
    gap = 70
    start = (width - (len(values) * bar_width + (len(values) - 1) * gap)) / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="400" y="38" text-anchor="middle" font-family="sans-serif" font-size="24" font-weight="bold">{title}</text>',
        f'<line x1="70" y1="{plot_bottom}" x2="760" y2="{plot_bottom}" stroke="#333"/>',
    ]
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        x = start + index * (bar_width + gap)
        bar_height = value * (plot_bottom - plot_top)
        y = plot_bottom - bar_height
        parts += [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width}" height="{bar_height:.1f}" rx="4" fill="{colors[index]}"/>',
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 12:.1f}" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">{value * 100:.1f}{suffix}</text>',
            f'<text x="{x + bar_width / 2:.1f}" y="445" text-anchor="middle" font-family="sans-serif" font-size="17">{label}</text>',
        ]
    parts.append("</svg>\n")
    path.write_text("\n".join(parts))


source = json.loads((RAW / "source-70b-openbookqa-dev.json").read_text())
target = json.loads((RAW / "target-8b-cache-capture.json").read_text())
validation = json.loads(VALIDATION.read_text())
heldout = json.loads(HELDOUT.read_text())
tps = json.loads((RAW / "selected-mapper-decode-tps.json").read_text())
public_acceptance = json.loads(
    (RAW / "public-acceptance/acceptance.json").read_text()
)
ttft = json.loads((RAW / "end-to-end-ttft/end-to-end-ttft.json").read_text())
heldout_indices = set(range(384, 455))
source_heldout = [row for row in source["results"] if row["index"] in heldout_indices]
if len(source_heldout) != 71 or target["count"] != 455:
    raise AssertionError("unexpected campaign split")

quality = paired_quality(heldout["results"])
quality["source_70b_correct"] = sum(row["correct"] for row in source_heldout)
quality["source_70b_accuracy"] = quality["source_70b_correct"] / len(source_heldout)
validation_stats = paired_quality(validation["results"])

native_tps = tps["native_8b_tps"]
transfer_tps = tps["transferred_70b_to_8b_tps"]
ratios = [a / b for a, b in zip(transfer_tps, native_tps, strict=True)]
rng = random.Random(20260830)
ratio_bootstrap = []
for _ in range(50_000):
    indices = [rng.randrange(len(ratios)) for _ in ratios]
    ratio_bootstrap.append(statistics.median(ratios[i] for i in indices))
throughput = {
    "native_8b_median_tps": statistics.median(native_tps),
    "transferred_median_tps": statistics.median(transfer_tps),
    "median_ratio_from_arm_medians": tps["transferred_over_native_ratio"],
    "paired_median_tps_ratio": statistics.median(ratios),
    "paired_bootstrap_ratio_95ci": [
        percentile(ratio_bootstrap, 0.025),
        percentile(ratio_bootstrap, 0.975),
    ],
    "mapping_seconds_excluded_from_tps": tps["mapping_seconds"],
    "trials": len(ratios),
    "forced_tokens_per_trial": tps["forced_new_tokens"],
}
summary = {
    "campaign": "ultravox-v05-70b-to-8b-audio-20260830",
    "status": "quality_and_decode_acceptance_met_end_to_end_latency_not_met",
    "selected_mapper": {
        "architecture": "normalized-depth two-source-layer per target layer ridge map",
        "ridge_lambda": 10,
        "training_samples": 320,
        "mapper_digest": heldout["mapper_digest"],
        "mapper_sha256": tps["mapper_sha256"],
    },
    "selection_validation": validation_stats,
    "untouched_heldout": quality,
    "decode_throughput": throughput,
    "end_to_end_ttft": ttft,
    "public_interface_acceptance": public_acceptance,
    "acceptance": {
        "quality_better_than_native_8b": quality["absolute_gain"] > 0,
        "quality_one_sided_p_below_0_05": quality["one_sided_exact_mcnemar_p"] < 0.05,
        "at_least_95_percent_native_decode_tps": tps["transferred_over_native_ratio"] >= 0.95,
        "real_audio_serialized_cache_public_workflow": (
            public_acceptance["status"] == "passed"
            and all(public_acceptance["acceptance"].values())
        ),
        "transferred_end_to_end_faster_than_native_8b": ttft["acceptance"][
            "transferred_end_to_end_faster_than_native_8b"
        ],
    },
}
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
svg_bar(
    ROOT / "heldout_quality.svg",
    "Untouched VoiceBench OpenBookQA audio quality (n=71)",
    ["Native 8B", "70B→8B KV", "Native 70B"],
    [quality["native_accuracy"], quality["transfer_accuracy"], quality["source_70b_accuracy"]],
    "%",
)
svg_bar(
    ROOT / "decode_throughput.svg",
    "8B decoder throughput relative to native (12 × 128 tokens)",
    ["Native 8B", "70B→8B KV"],
    [1.0, tps["transferred_over_native_ratio"]],
    "%",
)

source_by_index = {row["index"]: row for row in source_heldout}
discordant_rows = [
    row
    for row in heldout["results"]
    if bool(row["correct"]) != bool(row["native_8b_correct"])
]
comparison = [
    "# Untouched heldout paired outputs",
    "",
    "These are all 15 examples where transferred 70B-to-8B KV and native 8B "
    "differed in correctness. The selected mapper fixed 12 native errors and "
    "regressed 3 native successes.",
    "",
    "| Index | Outcome | Reference | Native 8B | Transferred KV | Native 70B |",
    "|---:|---|:---:|:---:|:---:|:---:|",
]
target_by_index = {row["index"]: row for row in target["results"]}
comparison.extend(
    [
    f"| {int(row['index'])} | {'gain' if row['correct'] else 'regression'} | "
    f"{row['reference']} | `{target_by_index[int(row['index'])]['output']}` | "
    f"`{row['output']}` | `{source_by_index[int(row['index'])]['output']}` |"
    for row in discordant_rows
    ]
)
comparison.extend(
    [
        "",
        "The full 71-example transferred output and token lists are in "
        "`raw/ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.json`. "
        "Native 8B and native 70B outputs are in their corresponding raw capture files.",
        "",
    ]
)
(ROOT / "paired_outputs.md").write_text("\n".join(comparison))
print(json.dumps(summary, indent=2, sort_keys=True))
