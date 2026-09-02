#!/usr/bin/env python3
"""Generate the long-context behavioral-fidelity figure from the audited B2 summary."""

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "final-report" / "summary.json"
OUTPUT = HERE / "quality-retention.svg"
BLUE, ORANGE, GRAY = "#356a9a", "#d8792d", "#333333"


def esc(value):
    return html.escape(str(value))


def xmap(value, low, high, left, right):
    return left + (right - left) * (value - low) / (high - low)


def main():
    data = json.loads(SUMMARY.read_text())
    long_arms = data["long_context"]["arms"]
    mapped = long_arms["mapped_cache_approximate_speculative"]

    nll_rows = [
        (
            "Native 32B BF16",
            long_arms["native_target_greedy"]["target_nll"]["mean_of_prompt_means"],
            GRAY,
        ),
        ("Mapped 4B→32B", mapped["target_nll"]["mean_of_prompt_means"], ORANGE),
        (
            "Native 4B",
            long_arms["native_draft_greedy"]["target_nll"]["mean_of_prompt_means"],
            BLUE,
        ),
    ]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="560" viewBox="0 0 1100 560">',
        '<rect width="1100" height="560" fill="#fff"/>',
        "<title>Long-context behavioral fidelity</title>",
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#171717}.title{font-size:23px;font-weight:600}.sub{font-size:13px;fill:#555}.label{font-size:15px}.value{font-size:15px;font-weight:600}.tick{font-size:12px;fill:#555}.axis{stroke:#222;stroke-width:1.2}.grid{stroke:#ddd;stroke-width:1}.note{font-size:12px;fill:#444}</style>",
        '<text x="550" y="36" text-anchor="middle" class="title">Long-context behavioral fidelity</text>',
        '<text x="550" y="60" text-anchor="middle" class="sub">Eight disjoint ~8K-token prompts; lower NLL is better</text>',
    ]

    left, right, low, high = 265, 985, 0.30, 0.65
    for i in range(8):
        tick = low + 0.05 * i
        x = xmap(tick, low, high, left, right)
        svg.extend(
            [
                f'<line x1="{x:.1f}" y1="100" x2="{x:.1f}" y2="428" class="grid"/>',
                f'<text x="{x:.1f}" y="452" text-anchor="middle" class="tick">{tick:.2f}</text>',
            ]
        )
    y_positions = [160, 265, 370]
    for (label, value, color), y in zip(nll_rows, y_positions):
        x = xmap(value, low, high, left, right)
        svg.extend(
            [
                f'<text x="248" y="{y + 5}" text-anchor="end" class="label">{esc(label)}</text>',
                f'<line x1="{left}" y1="{y}" x2="{x:.1f}" y2="{y}" stroke="{color}" stroke-width="4" opacity="0.55"/>',
                f'<circle cx="{x:.1f}" cy="{y}" r="9" fill="{color}"/>',
                f'<text x="{x + 16:.1f}" y="{y + 6}" class="value">{value:.3f}</text>',
            ]
        )
    svg.extend(
        [
            '<line x1="265" y1="428" x2="985" y2="428" class="axis"/>',
            '<text x="625" y="496" text-anchor="middle" class="label">Target negative log-likelihood (lower is better)</text>',
            '<text x="550" y="534" text-anchor="middle" class="note">Mapped 4B→32B sits between the native models: closer to native-32B behavior than native 4B on held-out ~8K-token continuations.</text>',
            "</svg>",
        ]
    )
    OUTPUT.write_text("\n".join(svg) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
