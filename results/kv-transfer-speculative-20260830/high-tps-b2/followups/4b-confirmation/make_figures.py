#!/usr/bin/env python3
"""Generate three deterministic paper-style SVGs for the 4B confirmation."""
from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
ARMS = [
    "native_draft_greedy",
    "mapped_cache_approximate_speculative",
    "native_target_greedy",
]
COLORS = {
    "native_draft_greedy": "#4477AA",
    "mapped_cache_approximate_speculative": "#EE7733",
    "native_target_greedy": "#333333",
}


def start(title: str, ylabel: str) -> list[str]:
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">',
        '<rect width="900" height="520" fill="white"/>',
        f"<title>{html.escape(title)}</title>",
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111}.title{font-size:20px;font-weight:600}.axis{font-size:14px}.label{font-size:15px}.value{font-size:14px;font-weight:600}.grid{stroke:#d8d8d8;stroke-width:1}.base{stroke:#222;stroke-width:1.5}.line{fill:none;stroke-width:2}</style>",
        f'<text x="450" y="31" text-anchor="middle" class="title">{html.escape(title)}</text>',
        f'<text x="19" y="260" text-anchor="middle" class="axis" transform="rotate(-90 19 260)">{html.escape(ylabel)}</text>',
    ]


def grid(svg: list[str], maximum: float, decimals: int = 1) -> tuple[int, int, int, int]:
    left, right, top, bottom = 95, 855, 65, 440
    for index in range(6):
        value = maximum * index / 5
        y = bottom - (bottom - top) * index / 5
        svg.extend(
            [
                f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>',
                f'<text x="85" y="{y + 5:.1f}" text-anchor="end" class="axis">{value:.{decimals}f}</text>',
            ]
        )
    svg.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="base"/>')
    return left, right, top, bottom


def throughput(summary: dict, path: Path) -> None:
    title = "End-to-end throughput on eight long prompts"
    svg = start(title, "Effective tokens per second")
    arms = summary["arms"]
    values = [arms[arm]["effective_tps"]["median"] for arm in ARMS]
    left, right, top, bottom = grid(svg, 60.0, 0)
    width = 145
    gap = (right - left - width * len(ARMS)) / (len(ARMS) + 1)
    for index, (arm, value) in enumerate(zip(ARMS, values)):
        x = left + gap * (index + 1) + width * index
        y = bottom - (bottom - top) * value / 60.0
        label = arms[arm]["display_name"]
        svg.extend(
            [
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{width}" height="{bottom-y:.1f}" fill="{COLORS[arm]}"/>',
                f'<text x="{x + width / 2:.1f}" y="{y - 9:.1f}" text-anchor="middle" class="value">{value:.1f}</text>',
                f'<text x="{x + width / 2:.1f}" y="468" text-anchor="middle" class="label">{html.escape(label)}</text>',
            ]
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def paired_latency(summary: dict, path: Path) -> None:
    title = "Mapped latency ratio by prompt"
    svg = start(title, "Reference latency / mapped latency")
    left, right, top, bottom = grid(svg, 2.0, 1)
    y_one = bottom - (bottom - top) / 2.0
    svg.append(f'<line x1="{left}" y1="{y_one:.1f}" x2="{right}" y2="{y_one:.1f}" stroke="#111" stroke-dasharray="6 5"/>')
    four = summary["comparisons"]["mapped_vs_native_4b"]["paired_prompt_median_total_latency_ratio"]["per_prompt"]
    target = summary["comparisons"]["mapped_vs_native_32b"]["paired_prompt_median_total_latency_ratio"]["per_prompt"]
    for index in range(8):
        x = 130 + index * 90
        for value, color, offset in ((four[index], COLORS["native_draft_greedy"], -8), (target[index], COLORS["native_target_greedy"], 8)):
            y = bottom - (bottom - top) * value / 2.0
            svg.append(f'<circle cx="{x + offset}" cy="{y:.1f}" r="6" fill="{color}"/>')
        svg.append(f'<text x="{x}" y="466" text-anchor="middle" class="axis">P{index + 1}</text>')
    svg.extend(
        [
            f'<circle cx="285" cy="495" r="6" fill="{COLORS["native_draft_greedy"]}"/><text x="298" y="500" class="axis">vs native 4B</text>',
            f'<circle cx="490" cy="495" r="6" fill="{COLORS["native_target_greedy"]}"/><text x="503" y="500" class="axis">vs native 32B</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(svg) + "\n")


def task_accuracy(summary: dict, path: Path) -> None:
    title = "Frozen multiple-choice task accuracy"
    svg = start(title, "Accuracy (%)")
    left, right, top, bottom = grid(svg, 100.0, 0)
    quality = summary["task_quality"]["arms"]
    quality_arms = ["native_8b", "mapped_32b_fp8", "native_32b_fp8"]
    color_arms = dict(zip(quality_arms, ARMS))
    width = 145
    gap = (right - left - width * len(quality_arms)) / (len(quality_arms) + 1)
    for index, arm in enumerate(quality_arms):
        value = 100 * quality[arm]["accuracy"]
        x = left + gap * (index + 1) + width * index
        y = bottom - (bottom - top) * value / 100.0
        color = COLORS[color_arms[arm]]
        svg.extend(
            [
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{width}" height="{bottom-y:.1f}" fill="{color}"/>',
                f'<text x="{x + width / 2:.1f}" y="{y - 9:.1f}" text-anchor="middle" class="value">{value:.1f}</text>',
                f'<text x="{x + width / 2:.1f}" y="468" text-anchor="middle" class="label">{html.escape(quality[arm]["display_name"])}</text>',
            ]
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def main() -> None:
    summary = json.loads((HERE / "summary-v2.json").read_text())
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("figure*.svg"):
        old.unlink()
    throughput(summary, OUT / "figure1_throughput.svg")
    paired_latency(summary, OUT / "figure2_paired_latency.svg")
    task_accuracy(summary, OUT / "figure3_task_accuracy.svg")
    print("wrote exactly three SVG figures")


if __name__ == "__main__":
    main()
