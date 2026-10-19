#!/usr/bin/env python3
"""Summarize and plot a cross-provider streaming benchmark campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROVIDER_ORDER = ("kvt", "openai", "anthropic", "deepseek")
PROFILE_ORDER = ("fixed_decode", "long_fixed_decode")
PROFILE_LABELS = {"fixed_decode": "short context", "long_fixed_decode": "long context"}
COLORS = {"kvt": "#0072B2", "openai": "#009E73", "anthropic": "#D55E00", "deepseek": "#CC79A7"}


def _metric(payload: dict[str, Any], name: str, percentile: str = "p50") -> float | None:
    block = payload["summaries"].get(name)
    return None if block is None else float(block[percentile])


def _rows(root: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for provider in PROVIDER_ORDER:
        provider_meta = metadata["providers"][provider]
        for profile in PROFILE_ORDER:
            path = root / "raw" / provider / f"{profile}.json"
            payload = json.loads(path.read_text())
            rows.append(
                {
                    "provider_key": provider,
                    "provider": provider_meta["display_name"],
                    "model": provider_meta["model"],
                    "profile": profile,
                    "context": "short" if profile == "fixed_decode" else "long",
                    "requests": payload["request_count"],
                    "successes": payload["success_count"],
                    "errors": payload["error_count"],
                    "valid_outputs": payload["valid_output_count"],
                    "prompt_tokens_p50": _metric(payload, "prompt_tokens"),
                    "completion_tokens_p50": _metric(payload, "completion_tokens"),
                    "ttft_ms_p50": _metric(payload, "ttft_ms"),
                    "ttft_ms_p95": _metric(payload, "ttft_ms", "p95"),
                    "effective_tps_p50": _metric(payload, "effective_output_tokens_per_second"),
                    "effective_tps_p95": _metric(payload, "effective_output_tokens_per_second", "p95"),
                    "streaming_decode_tps_p50": _metric(payload, "decode_tokens_per_second_after_first"),
                    "streaming_decode_tps_p95": _metric(
                        payload, "decode_tokens_per_second_after_first", "p95"
                    ),
                }
            )
    return rows


def _draw(root: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    x = np.arange(len(PROFILE_ORDER))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(PROVIDER_ORDER))
    metrics = (
        ("ttft_ms_p50", "TTFT p50", "milliseconds"),
        ("effective_tps_p50", "Effective output throughput", "provider tokens / wall second"),
        ("streaming_decode_tps_p50", "Streaming decode throughput", "provider tokens / second after first output"),
    )
    by_key = {(row["provider_key"], row["profile"]): row for row in rows}
    for ax, (metric, title, ylabel) in zip(axes, metrics):
        for provider, offset in zip(PROVIDER_ORDER, offsets):
            provider_rows = [by_key[(provider, profile)] for profile in PROFILE_ORDER]
            values = [row[metric] if row[metric] is not None else 0.0 for row in provider_rows]
            bars = ax.bar(x + offset, values, width, label=provider_rows[0]["provider"], color=COLORS[provider])
            for bar, row, value in zip(bars, provider_rows, values):
                label = "n/a" if row[metric] is None else f"{value:.0f}"
                ax.annotate(
                    f"{label}\n{row['valid_outputs']}/{row['requests']}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([PROFILE_LABELS[profile] for profile in PROFILE_ORDER])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Provider TTFT and throughput from one client, reasoning off, cache-busted", fontsize=15)
    fig.text(
        0.5,
        0.015,
        "Numbers above bars are p50 and valid outputs / measured requests. Effective TPS includes TTFT; "
        "streaming TPS uses each provider's tokenizer and event timing.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(root / "provider-comparison.png", dpi=170)


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _write_readme(root: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    lines = [
        "# Cross-provider TTFT and TPS benchmark",
        "",
        f"**Run date:** {metadata['date']}  ",
        "**Client boundary:** direct HTTPS to providers; SSH tunnel to the RunPod H200 KVT service  ",
        "**Workload:** reasoning off, concurrency 1, cache-busted prefix, 160-token output cap",
        "",
        "![Provider comparison](provider-comparison.png)",
        "",
        "## Results",
        "",
        "| provider | model | context | valid / requests | prompt tokens p50 | TTFT p50 | TTFT p95 | effective TPS p50 | streaming decode TPS p50 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['provider']} | `{row['model']}` | {row['context']} | "
            f"{row['valid_outputs']} / {row['requests']} | {_fmt(row['prompt_tokens_p50'], 0)} | "
            f"{_fmt(row['ttft_ms_p50'])} ms | {_fmt(row['ttft_ms_p95'])} ms | "
            f"{_fmt(row['effective_tps_p50'])} | {_fmt(row['streaming_decode_tps_p50'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- **TTFT is user-observed from this client.** KVT includes the SSH tunnel and WAN path to RunPod. The earlier on-host KVT campaign measured roughly 44 ms short and 295 ms at 13k context, so the tunnel/network boundary dominates this comparison.",
            "- **Effective TPS is the most conservative cross-provider throughput number.** It is provider-reported completion tokens divided by total wall time, so it includes TTFT.",
            "- **Streaming decode TPS excludes time before the first streamed output.** It is useful within a provider, but tokenizers and SSE chunking differ across providers.",
            "- Anthropic Haiku rejected one of three long prompts as a suspected jailbreak. That row remains in the raw file and is excluded from latency summaries, leaving two valid long samples.",
            "",
            "## Benchmark contract",
            "",
            "- Short profile: a small prompt requesting repeated `latency` output.",
            "- Long profile: the same decode workload after a repeated context, producing about 13.4k tokens for KVT/OpenAI/DeepSeek and 13.38k for Anthropic Haiku 4.5.",
            "- A unique nonce is inserted at the start of each measured user message to prevent prefix-cache reuse.",
            "- One warmup is excluded. Short has five measured requests. Long has three measured requests.",
            "- Output validity requires at least 64 provider-reported completion tokens and only the requested repeated word, allowing a truncated final word at the token cap.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python tools/benchmark_provider_streaming.py \\",
            "  --provider openai --endpoint https://api.openai.com/v1/chat/completions \\",
            "  --model gpt-4.1-nano --api-key-env OPENAI_API_KEY --require-api-key \\",
            "  --profile fixed_decode --repetitions 5 --warmup 1 --output-cap 160 \\",
            "  --output results.json",
            "```",
            "",
            "Regenerate this report with:",
            "",
            "```bash",
            "python tools/summarize_provider_benchmark.py results/provider-ttft-tps-20261019",
            "```",
            "",
            "## Limitations",
            "",
            "1. These are different models and different tokenizers, not a same-model provider comparison.",
            "2. Sample sizes are small: five short and three long requests per provider, with two valid Anthropic long requests.",
            "3. KVT uses an SSH tunnel while public providers use direct HTTPS and globally distributed front doors.",
            "4. No concurrency or sustained load test was run. Results are serial request latency only.",
            "5. Cache busting avoids repeated-prefix acceleration but does not control undocumented provider scheduling or batching.",
            "",
            "Raw rows are under `raw/`; exact campaign settings and model IDs are in `metadata.json`.",
            "",
        ]
    )
    (root / "README.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    root = args.result_dir.resolve()
    metadata = json.loads((root / "metadata.json").read_text())
    rows = _rows(root, metadata)
    (root / "summary.json").write_text(json.dumps({"schema_version": 1, "rows": rows}, indent=2) + "\n")
    _draw(root, rows)
    _write_readme(root, rows, metadata)
    print(root / "summary.json")
    print(root / "provider-comparison.png")
    print(root / "README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
