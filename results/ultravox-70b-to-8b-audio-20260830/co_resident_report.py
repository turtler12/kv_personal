from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "co-resident-nf4"
H100_USD_HOUR = 4.19


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def bar_chart(filename: str, title: str, ylabel: str, labels: list[str], values: list[float], fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#60a5fa", "#22c55e", "#f59e0b", "#a78bfa"][: len(values)]
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.set_title(title, weight="bold", pad=16)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value, fmt.format(value), ha="center", va="bottom", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / filename, dpi=180)
    plt.close(fig)


def main() -> None:
    plt.style.use("dark_background")
    baseline = load(ROOT / "three_way_summary.json")["arms"]
    latency = load(RAW / "latency-sample-386.json")
    quality = load(RAW / "final-quality-384-454.json")
    optimized = {
        "accuracy": quality["summary"]["accuracy"],
        "correct": quality["summary"]["correct"],
        "count": quality["summary"]["total"],
        "median_ttft_seconds": latency["summary"]["median_ttft_ms"] / 1000,
        "median_decode_tps": latency["summary"]["median_decode_tokens_per_second"],
        "median_audio_plus_128_tokens_seconds": latency["summary"]["median_total_ms"] / 1000,
    }
    old = baseline["transferred_70b_to_8b"]
    native8 = baseline["native_8b"]
    native70 = baseline["native_70b"]
    arms = {
        "native_8b": native8,
        "serialized_transfer": old,
        "co_resident_nf4_transfer": optimized,
        "native_70b": native70,
    }
    labels = ["Native 8B", "Old transfer", "NF4-aware transfer", "Native 70B"]
    order = [native8, old, optimized, native70]
    gpu_counts = [1, 3, 2, 2]
    request_cost = [
        H100_USD_HOUR * gpu * arm["median_audio_plus_128_tokens_seconds"] / 3600 * 1_000_000
        for gpu, arm in zip(gpu_counts, order, strict=True)
    ]
    token_cost = [
        H100_USD_HOUR * gpu / 3600 / arm["median_decode_tps"] * 1_000_000
        for gpu, arm in zip(gpu_counts, order, strict=True)
    ]
    phases = latency["trials"][0]["phases_ms"]
    phase_medians = {
        name: sorted(trial["phases_ms"][name] for trial in latency["trials"])[len(latency["trials"]) // 2]
        for name in phases
    }
    summary = {
        "protocol": {
            "quality": "untouched VoiceBench OpenBookQA indices 384-454",
            "timing_sample": 386,
            "warmups": 1,
            "measured_repetitions": 5,
            "forced_decode_tokens": 128,
            "model_loading_excluded": True,
            "hardware": "2 x NVIDIA H100 80GB",
            "source": "Ultravox 70B bitsandbytes NF4, quantization-aware mapper",
            "target": "frozen Ultravox 8B BF16",
        },
        "arms": arms,
        "optimized_phase_medians_ms": phase_medians,
        "comparisons": {
            "ttft_reduction_vs_serialized_transfer": 1 - optimized["median_ttft_seconds"] / old["median_ttft_seconds"],
            "total_speedup_vs_native_70b": native70["median_audio_plus_128_tokens_seconds"] / optimized["median_audio_plus_128_tokens_seconds"],
            "decode_tps_speedup_vs_native_70b": optimized["median_decode_tps"] / native70["median_decode_tps"],
            "accuracy_retained_vs_native_70b": optimized["accuracy"] / native70["accuracy"],
            "accuracy_gain_over_native_8b_points": 100 * (optimized["accuracy"] - native8["accuracy"]),
            "decode_tps_retained_vs_native_8b": optimized["median_decode_tps"] / native8["median_decode_tps"],
            "total_time_vs_native_8b": optimized["median_audio_plus_128_tokens_seconds"] / native8["median_audio_plus_128_tokens_seconds"],
        },
        "cost_assumptions": {
            "h100_usd_per_hour": H100_USD_HOUR,
            "gpu_counts": dict(zip(labels, gpu_counts, strict=True)),
            "scope": "busy-time estimate; excludes load time, idle capacity, storage, and network",
        },
        "estimated_usd_per_million_128_token_requests": dict(zip(labels, request_cost, strict=True)),
        "estimated_usd_per_million_decode_tokens": dict(zip(labels, token_cost, strict=True)),
    }
    (ROOT / "co_resident_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    bar_chart("co_resident_quality.png", "Untouched held-out audio quality", "Accuracy (%)", labels, [100 * x["accuracy"] for x in order], "{:.1f}%")
    bar_chart("co_resident_ttft.png", "Audio-to-first-token latency", "TTFT (ms, lower is better)", labels, [1000 * x["median_ttft_seconds"] for x in order], "{:.1f}")
    bar_chart("co_resident_tps.png", "Decode throughput", "Tokens / second (higher is better)", labels, [x["median_decode_tps"] for x in order], "{:.1f}")
    bar_chart("co_resident_total_latency.png", "Audio + 128-token response latency", "Seconds (lower is better)", labels, [x["median_audio_plus_128_tokens_seconds"] for x in order], "{:.2f}")
    bar_chart("co_resident_cost.png", "Estimated cost per million 128-token requests", "USD (busy-time estimate)", labels, request_cost, "${:,.0f}")
    phase_labels = [
        "Audio processor",
        "Host→GPU",
        "70B NF4 prefill",
        "Selected KV P2P",
        "Packed mapping",
        "Cache build",
        "First 8B token",
    ]
    phase_keys = [
        "audio_processor",
        "source_host_to_device",
        "source_audio_prefix_prefill",
        "selected_cache_transfer",
        "packed_centered_mapping",
        "target_cache_materialization",
        "target_boundary_decode",
    ]
    bar_chart("co_resident_ttft_components.png", "Optimized transfer TTFT components", "Milliseconds", phase_labels, [phase_medians[k] for k in phase_keys], "{:.1f}")


if __name__ == "__main__":
    main()
