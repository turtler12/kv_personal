from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SUMMARY = json.loads((ROOT / "summary.json").read_text())
HELDOUT = SUMMARY["untouched_heldout"]
TPS = SUMMARY["decode_throughput"]
TTFT = SUMMARY["end_to_end_ttft"]

LAMBDA_PRICE_URL = "https://lambda.ai/service/gpu-cloud"
LAMBDA_1X_H100_SXM_USD_PER_HOUR = 4.29
LAMBDA_2X_H100_SXM_USD_PER_GPU_HOUR = 4.19


def png_bar(
    filename: str,
    title: str,
    labels: list[str],
    values: list[float],
    *,
    display: list[str],
    colors: list[str],
    y_label: str,
) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.2), dpi=160)
    figure.patch.set_facecolor("#101722")
    axis.set_facecolor("#101722")
    bars = axis.bar(labels, values, color=colors, width=0.62)
    maximum = max(values) * 1.18 if max(values) else 1
    axis.set_ylim(0, maximum)
    axis.set_title(title, color="#f7fafc", fontsize=17, fontweight="bold", pad=18)
    axis.set_ylabel(y_label, color="#9fb0c4", fontsize=11)
    axis.tick_params(axis="x", colors="#cbd5e1", labelsize=10)
    axis.tick_params(axis="y", colors="#8091a7", labelsize=9)
    axis.grid(axis="y", color="#243244", linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#64748b")
    for bar, text in zip(bars, display, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + maximum * 0.025,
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


native_accuracy = float(HELDOUT["native_accuracy"]) * 100
transfer_accuracy = float(HELDOUT["transfer_accuracy"]) * 100
source_accuracy = float(HELDOUT["source_70b_accuracy"]) * 100
png_bar(
    "quality_comparison.png",
    "Untouched heldout audio quality (n=71)",
    ["Native 8B", "70B→8B KV", "Native 70B"],
    [native_accuracy, transfer_accuracy, source_accuracy],
    display=[f"{native_accuracy:.1f}%", f"{transfer_accuracy:.1f}%", f"{source_accuracy:.1f}%"],
    colors=["#64748b", "#22c55e", "#38bdf8"],
    y_label="Accuracy (%)",
)

both_correct = int(HELDOUT["native_correct"]) - int(HELDOUT["native_only_correct"])
transfer_only = int(HELDOUT["transfer_only_correct"])
native_only = int(HELDOUT["native_only_correct"])
both_wrong = int(HELDOUT["count"]) - both_correct - transfer_only - native_only
png_bar(
    "paired_output_outcomes.png",
    "Paired heldout output outcomes",
    ["Both correct", "Transfer only", "Native only", "Both wrong"],
    [both_correct, transfer_only, native_only, both_wrong],
    display=[str(both_correct), str(transfer_only), str(native_only), str(both_wrong)],
    colors=["#38bdf8", "#22c55e", "#f97316", "#64748b"],
    y_label="Examples",
)

native_tps = float(TPS["native_8b_median_tps"])
transfer_tps = float(TPS["transferred_median_tps"])
png_bar(
    "latency_tps.png",
    "8B decode throughput on H100",
    ["Native 8B", "70B→8B KV"],
    [native_tps, transfer_tps],
    display=[f"{native_tps:.2f}", f"{transfer_tps:.2f}"],
    colors=["#38bdf8", "#22c55e"],
    y_label="Generated tokens / second",
)

native_ttft_ms = float(TTFT["native_8b_median_ttft_seconds"]) * 1000
transfer_ttft_ms = float(TTFT["transferred_optimistic_median_sum_ttft_seconds"]) * 1000
png_bar(
    "latency_ttft.png",
    "Warm-model audio-to-first-token latency",
    ["Native 8B", "70B→8B KV"],
    [native_ttft_ms, transfer_ttft_ms],
    display=[f"{native_ttft_ms:.1f} ms", f"{transfer_ttft_ms:.1f} ms"],
    colors=["#38bdf8", "#ef4444"],
    y_label="TTFT (milliseconds, lower is better)",
)

components = TTFT["transferred_component_median_seconds"]
component_labels = [
    "70B prefill",
    "Canonicalize",
    "Serialize",
    "Verify/load",
    "Map",
    "8B token decode",
]
component_keys = [
    "source_audio_prefill",
    "source_cache_canonicalization",
    "serialization",
    "receiver_verify_and_load",
    "mapping",
    "transferred_first_token",
]
component_ms = [float(components[key]) * 1000 for key in component_keys]
png_bar(
    "ttft_components.png",
    "Transferred TTFT component breakdown",
    component_labels,
    component_ms,
    display=[f"{value:.1f}" for value in component_ms],
    colors=["#38bdf8", "#60a5fa", "#a78bfa", "#c084fc", "#f59e0b", "#22c55e"],
    y_label="Milliseconds",
)

source_seconds = sum(float(components[key]) for key in component_keys[:3])
target_seconds = sum(float(components[key]) for key in component_keys[3:])
native_cost_per_request = native_ttft_ms / 1000 * LAMBDA_1X_H100_SXM_USD_PER_HOUR / 3600
transfer_cost_per_request = (
    source_seconds * (2 * LAMBDA_2X_H100_SXM_USD_PER_GPU_HOUR) / 3600
    + target_seconds * LAMBDA_1X_H100_SXM_USD_PER_HOUR / 3600
)
native_cost_per_million_requests = native_cost_per_request * 1_000_000
transfer_cost_per_million_requests = transfer_cost_per_request * 1_000_000
native_decode_cost_per_million_tokens = (
    1_000_000 / native_tps / 3600 * LAMBDA_1X_H100_SXM_USD_PER_HOUR
)
transfer_decode_cost_per_million_tokens = (
    1_000_000 / transfer_tps / 3600 * LAMBDA_1X_H100_SXM_USD_PER_HOUR
)
png_bar(
    "cost_per_million_requests.png",
    "Estimated warm-pipeline compute cost",
    ["Native 8B", "70B→8B KV"],
    [native_cost_per_million_requests, transfer_cost_per_million_requests],
    display=[f"${native_cost_per_million_requests:.0f}", f"${transfer_cost_per_million_requests:.0f}"],
    colors=["#38bdf8", "#ef4444"],
    y_label="USD per 1M requests",
)
png_bar(
    "cost_per_million_decode_tokens.png",
    "Estimated 8B decode compute cost",
    ["Native cache", "Transferred cache"],
    [native_decode_cost_per_million_tokens, transfer_decode_cost_per_million_tokens],
    display=[f"${native_decode_cost_per_million_tokens:.2f}", f"${transfer_decode_cost_per_million_tokens:.2f}"],
    colors=["#38bdf8", "#22c55e"],
    y_label="USD per 1M generated tokens",
)

cost = {
    "pricing_source": LAMBDA_PRICE_URL,
    "pricing_observed_date": "2026-08-30",
    "assumptions": {
        "one_h100_sxm_usd_per_hour": LAMBDA_1X_H100_SXM_USD_PER_HOUR,
        "two_h100_sxm_usd_per_gpu_hour": LAMBDA_2X_H100_SXM_USD_PER_GPU_HOUR,
        "native_uses": "one 1x H100 SXM instance for measured native TTFT",
        "transfer_uses": "one 2x H100 SXM instance for source components and one 1x H100 SXM instance for target components",
        "excluded": "model loading, network transport, idle capacity, storage, taxes, and output decoding beyond first token",
    },
    "estimated_usd_per_million_warm_requests": {
        "native_8b": native_cost_per_million_requests,
        "transferred_70b_to_8b": transfer_cost_per_million_requests,
        "ratio": transfer_cost_per_million_requests / native_cost_per_million_requests,
    },
    "estimated_usd_per_million_decode_tokens": {
        "native_8b": native_decode_cost_per_million_tokens,
        "transferred_70b_to_8b": transfer_decode_cost_per_million_tokens,
    },
}
(ROOT / "cost_estimate.json").write_text(json.dumps(cost, indent=2, sort_keys=True) + "\n")

cards = [
    ("Quality gain", f"+{transfer_accuracy - native_accuracy:.1f} pts", "good"),
    ("Decode TPS retained", f"{transfer_tps / native_tps * 100:.2f}%", "good"),
    ("TTFT ratio", f"{transfer_ttft_ms / native_ttft_ms:.2f}× slower", "bad"),
    ("Cost ratio", f"{transfer_cost_per_million_requests / native_cost_per_million_requests:.2f}×", "bad"),
]
card_html = "".join(
    f'<div class="card"><span>{html.escape(label)}</span><strong class="{css}">{html.escape(value)}</strong></div>'
    for label, value, css in cards
)
charts = [
    ("Three-way accuracy", "three_way_accuracy.png"),
    ("Three-way time to first token", "three_way_ttft.png"),
    ("Three-way decode throughput", "three_way_tps.png"),
    ("Three-way 128-token request time", "three_way_total_128_tokens.png"),
    ("Quality", "quality_comparison.png"),
    ("Paired outputs", "paired_output_outcomes.png"),
    ("Decode throughput", "latency_tps.png"),
    ("Time to first token", "latency_ttft.png"),
    ("TTFT components", "ttft_components.png"),
    ("Warm request cost", "cost_per_million_requests.png"),
    ("Decode-token cost", "cost_per_million_decode_tokens.png"),
]
chart_html = "".join(
    f'<section><h2>{html.escape(title)}</h2><img src="{html.escape(path)}" alt="{html.escape(title)}"></section>'
    for title, path in charts
)
(ROOT / "dashboard.html").write_text(
    f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ultravox 70B→8B KV-transfer dashboard</title>
<style>
:root{{--bg:#08111d;--panel:#101722;--text:#f7fafc;--muted:#9fb0c4;--good:#22c55e;--bad:#ef4444}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font-family:Inter,system-ui,sans-serif}}
main{{max-width:1220px;margin:auto;padding:38px 28px 70px}} h1{{font-size:36px;margin:0 0 8px}} .sub{{color:var(--muted);margin:0 0 28px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:28px}} .card{{background:var(--panel);border:1px solid #243244;border-radius:14px;padding:18px}}
.card span{{display:block;color:var(--muted);font-size:14px;margin-bottom:9px}} .card strong{{font-size:25px}} .good{{color:var(--good)}} .bad{{color:var(--bad)}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}} section{{background:var(--panel);border:1px solid #243244;border-radius:18px;padding:14px}}
section h2{{font-size:17px;margin:4px 8px 10px;color:#dbeafe}} img{{display:block;width:100%;height:auto;border-radius:12px}}
.note{{margin-top:24px;background:#151e2b;border-left:4px solid #f59e0b;padding:18px 20px;border-radius:8px;color:#cbd5e1;line-height:1.55}}
code{{color:#93c5fd}} a{{color:#38bdf8}} @media(max-width:850px){{.cards,.grid{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Ultravox 70B→8B KV-transfer</h1>
<p class="sub">VoiceBench OpenBookQA audio, untouched heldout n=71, H100 measurements</p>
<div class="cards">{card_html}</div><div class="grid">{chart_html}</div>
<div class="note"><strong>Interpretation:</strong> Transfer improves heldout accuracy from {native_accuracy:.1f}% to {transfer_accuracy:.1f}% and preserves 8B decode throughput. It does not lower end-to-end TTFT in the measured serialized pipeline. Cost is an estimate based on Lambda's listed H100 SXM prices of $4.19/GPU-hour for a 2× instance and $4.29/hour for a 1× instance, observed 2026-08-30. It excludes network time, model loading, idle capacity, storage, taxes, and decoding after the first token. <a href="{LAMBDA_PRICE_URL}">Pricing source</a>.</div>
</main></body></html>\n"""
)
print(json.dumps({"dashboard": str(ROOT / "dashboard.html"), "cost": cost}, indent=2))
