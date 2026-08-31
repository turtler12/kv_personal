#!/usr/bin/env python3
"""Generate one compact, paper-style overview of the principal B2 results."""

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "final-report" / "summary.json"
OUTPUT = HERE / "all-results-overview.svg"
COLORS = {"source": "#356a9a", "mapped": "#d8792d", "target": "#333333"}


def esc(value):
    return html.escape(str(value))


def main():
    data = json.loads(SUMMARY.read_text())
    curve = data["task_quality"]["selection_curve"]
    strict = data["task_quality"]["strict_final"]
    arms = data["long_context"]["arms"]
    arm_specs = [
        ("native_draft_greedy", "Native 4B", COLORS["source"]),
        ("mapped_cache_approximate_speculative", "Mapped", COLORS["mapped"]),
        ("native_target_greedy", "Native 32B", COLORS["target"]),
    ]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="520" viewBox="0 0 1200 520">',
        '<rect width="1200" height="520" fill="#fff"/>',
        "<title>B2 KV-transfer results overview</title>",
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#171717}.title{font-size:22px;font-weight:600}.sub{font-size:12px;fill:#555}.panel{font-size:15px;font-weight:600}.tick{font-size:11px}.label{font-size:12px}.grid{stroke:#ddd}.axis{stroke:#222;stroke-width:1.2}</style>",
        '<text x="600" y="28" text-anchor="middle" class="title">B2 KV-transfer results overview</text>',
        '<text x="600" y="48" text-anchor="middle" class="sub">Quality uses multiple-choice cases; latency and throughput use separate disjoint ~8K-token prompts</text>',
    ]

    # Panel A: repair-width task screen plus strict final point.
    x0, x1, top, bottom = 70, 410, 95, 420
    ymin, ymax = 0.55, 0.80
    svg.append(
        '<text x="240" y="76" text-anchor="middle" class="panel">A. Task accuracy and repair width</text>'
    )
    for i in range(6):
        value = ymin + (ymax - ymin) * i / 5
        y = bottom - (bottom - top) * i / 5
        svg.extend(
            [
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" class="grid"/>',
                f'<text x="62" y="{y + 4:.1f}" text-anchor="end" class="tick">{value:.2f}</text>',
            ]
        )
    widths = [point["repair_tokens"] for point in curve]
    xmin, xmax = min(widths), max(widths)

    def xmap(value):
        return x0 + (x1 - x0) * (value - xmin) / (xmax - xmin)

    def ymap(value):
        return bottom - (bottom - top) * (value - ymin) / (ymax - ymin)

    series = [
        ("native_source_accuracy", COLORS["source"]),
        ("mapped_accuracy", COLORS["mapped"]),
        ("native_target_accuracy", COLORS["target"]),
    ]
    for key, color in series:
        points = [(xmap(row["repair_tokens"]), ymap(row[key])) for row in curve]
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            + '"/>'
        )
        for x, y in points:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
    strict_keys = [
        ("native_8b", COLORS["source"]),
        ("mapped_32b_fp8", COLORS["mapped"]),
        ("native_32b_fp8", COLORS["target"]),
    ]
    for key, color in strict_keys:
        x, y, d = xmap(32), ymap(strict["overall"][key]["accuracy"]), 6
        svg.append(
            f'<path d="M {x:.1f} {y - d:.1f} L {x + d:.1f} {y:.1f} L {x:.1f} {y + d:.1f} L {x - d:.1f} {y:.1f} Z" fill="#fff" stroke="{color}" stroke-width="2"/>'
        )
    for width in widths:
        svg.append(
            f'<text x="{xmap(width):.1f}" y="441" text-anchor="middle" class="tick">{width}</text>'
        )
    svg.extend(
        [
            '<line x1="70" y1="420" x2="410" y2="420" class="axis"/>',
            '<text x="240" y="462" text-anchor="middle" class="label">Repaired suffix tokens</text>',
            '<text x="240" y="482" text-anchor="middle" class="sub">Lines: selection screen; open diamonds: independent strict result</text>',
        ]
    )

    def bar_panel(left, right, title, metric, suffix, ymax):
        center = (left + right) / 2
        svg.append(
            f'<text x="{center}" y="76" text-anchor="middle" class="panel">{esc(title)}</text>'
        )
        base, chart_top = 420, 95
        for i in range(5):
            value = ymax * i / 4
            y = base - (base - chart_top) * i / 4
            svg.extend(
                [
                    f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>',
                    f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{value:.0f}</text>',
                ]
            )
        width = 62
        gap = (right - left) / 3
        for i, (key, label, color) in enumerate(arm_specs):
            value = arms[key][metric]["median_of_prompt_medians"]
            x = left + gap * (i + 0.5)
            height = (base - chart_top) * value / ymax
            svg.extend(
                [
                    f'<rect x="{x - width / 2:.1f}" y="{base - height:.1f}" width="{width}" height="{height:.1f}" fill="{color}"/>',
                    f'<text x="{x:.1f}" y="{base - height - 8:.1f}" text-anchor="middle" class="label">{value:.1f}</text>',
                    f'<text x="{x:.1f}" y="441" text-anchor="middle" class="tick">{esc(label)}</text>',
                ]
            )
        svg.extend(
            [
                f'<line x1="{left}" y1="420" x2="{right}" y2="420" class="axis"/>',
                f'<text x="{center}" y="462" text-anchor="middle" class="label">{esc(suffix)}</text>',
            ]
        )

    bar_panel(
        475,
        800,
        "B. Time to first token",
        "ttft_ms",
        "Milliseconds; lower is better",
        1250,
    )
    bar_panel(
        865,
        1170,
        "C. Generation throughput",
        "effective_tps",
        "Tokens/s; higher is better",
        60,
    )

    svg.extend(
        [
            '<line x1="75" y1="500" x2="95" y2="500" stroke="#356a9a" stroke-width="3"/><text x="102" y="504" class="tick">Native 4B</text>',
            '<line x1="190" y1="500" x2="210" y2="500" stroke="#d8792d" stroke-width="3"/><text x="217" y="504" class="tick">Mapped 4B→32B</text>',
            '<line x1="335" y1="500" x2="355" y2="500" stroke="#333" stroke-width="3"/><text x="362" y="504" class="tick">Native 32B BF16</text>',
            "</svg>",
        ]
    )
    OUTPUT.write_text("\n".join(svg) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
