#!/usr/bin/env python3
"""Generate a paper-style quality-retention figure from the audited B2 summary."""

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
    quality = data["task_quality"]["strict_final"]["overall"]
    comparisons = data["task_quality"]["strict_comparisons"]
    long_arms = data["long_context"]["arms"]
    mapped = long_arms["mapped_cache_approximate_speculative"]

    task_rows = [
        ("Native 4B", quality["native_8b"]["accuracy"] * 100, BLUE),
        ("Mapped 4B→32B", quality["mapped_32b_fp8"]["accuracy"] * 100, ORANGE),
        ("Native 32B BF16", quality["native_32b_fp8"]["accuracy"] * 100, GRAY),
    ]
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
    retention = task_rows[1][1] / task_rows[2][1] * 100
    delta4 = comparisons["native_8b"]["mapped_minus_reference_percentage_points"]
    ci4 = comparisons["native_8b"]["case_bootstrap_ci_percentage_points"]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="600" viewBox="0 0 1100 600">',
        '<rect width="1100" height="600" fill="#fff"/>',
        "<title>Quality retention has two different answers</title>",
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#171717}.title{font-size:23px;font-weight:600}.sub{font-size:12px;fill:#555}.panel{font-size:16px;font-weight:600}.label{font-size:13px}.value{font-size:13px;font-weight:600}.tick{font-size:11px;fill:#555}.axis{stroke:#222;stroke-width:1.2}.grid{stroke:#ddd;stroke-width:1}.note{font-size:12px;fill:#444}</style>",
        '<text x="550" y="31" text-anchor="middle" class="title">Quality retention has two different answers</text>',
        '<text x="550" y="52" text-anchor="middle" class="sub">Task accuracy is retained; exact native-32B continuation behavior is not</text>',
        '<line x1="550" y1="78" x2="550" y2="520" stroke="#ddd"/>',
    ]

    # Panel A: accuracy dumbbell/lollipop.
    svg.extend(
        [
            '<text x="285" y="88" text-anchor="middle" class="panel">A. Multiple-choice task accuracy</text>',
            '<text x="285" y="108" text-anchor="middle" class="sub">128 strictly disjoint HellaSwag and PIQA cases</text>',
        ]
    )
    left, right, low, high = 165, 510, 60, 80
    for tick in range(60, 81, 5):
        x = xmap(tick, low, high, left, right)
        svg.extend(
            [
                f'<line x1="{x:.1f}" y1="135" x2="{x:.1f}" y2="372" class="grid"/>',
                f'<text x="{x:.1f}" y="391" text-anchor="middle" class="tick">{tick}%</text>',
            ]
        )
    y_positions = [180, 250, 320]
    for (label, value, color), y in zip(task_rows, y_positions):
        x = xmap(value, low, high, left, right)
        svg.extend(
            [
                f'<text x="150" y="{y + 4}" text-anchor="end" class="label">{esc(label)}</text>',
                f'<line x1="{left}" y1="{y}" x2="{x:.1f}" y2="{y}" stroke="{color}" stroke-width="3" opacity="0.55"/>',
                f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{color}"/>',
                f'<text x="{x + 12:.1f}" y="{y + 5}" class="value">{value:.1f}%</text>',
            ]
        )
    mapped_x = xmap(task_rows[1][1], low, high, left, right)
    target_x = xmap(task_rows[2][1], low, high, left, right)
    svg.extend(
        [
            f'<path d="M {target_x:.1f} 158 C {target_x:.1f} 130, {mapped_x:.1f} 130, {mapped_x:.1f} 158" fill="none" stroke="{ORANGE}" stroke-width="1.5"/>',
            f'<text x="{(mapped_x + target_x) / 2:.1f}" y="125" text-anchor="middle" class="value" fill="{ORANGE}">{retention:.1f}% of 32B task accuracy</text>',
            '<text x="337" y="414" text-anchor="middle" class="label">Task accuracy (%)</text>',
            '<rect x="112" y="432" width="400" height="72" rx="4" fill="#f7f7f7" stroke="#ddd"/>',
            f'<text x="312" y="458" text-anchor="middle" class="value">Mapped vs native 4B: {delta4:+.2f} percentage points</text>',
            f'<text x="312" y="480" text-anchor="middle" class="note">95% paired case-bootstrap CI [{ci4["low"]:+.2f}, {ci4["high"]:+.2f}]</text>',
            '<text x="312" y="498" text-anchor="middle" class="sub">Favorable point estimate; lower bound touches zero</text>',
        ]
    )

    # Panel B: continuation NLL and exactness.
    svg.extend(
        [
            '<text x="825" y="88" text-anchor="middle" class="panel">B. Long-context behavioral fidelity</text>',
            '<text x="825" y="108" text-anchor="middle" class="sub">Eight disjoint ~8K-token prompts; lower NLL is better</text>',
        ]
    )
    left2, right2, low2, high2 = 680, 1030, 0.30, 0.65
    for i in range(8):
        tick = low2 + 0.05 * i
        x = xmap(tick, low2, high2, left2, right2)
        svg.extend(
            [
                f'<line x1="{x:.1f}" y1="135" x2="{x:.1f}" y2="372" class="grid"/>',
                f'<text x="{x:.1f}" y="391" text-anchor="middle" class="tick">{tick:.2f}</text>',
            ]
        )
    for (label, value, color), y in zip(nll_rows, y_positions):
        x = xmap(value, low2, high2, left2, right2)
        svg.extend(
            [
                f'<text x="665" y="{y + 4}" text-anchor="end" class="label">{esc(label)}</text>',
                f'<line x1="{left2}" y1="{y}" x2="{x:.1f}" y2="{y}" stroke="{color}" stroke-width="3" opacity="0.55"/>',
                f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{color}"/>',
                f'<text x="{x + 12:.1f}" y="{y + 5}" class="value">{value:.3f}</text>',
            ]
        )
    exact = mapped["vs_native_target"]
    svg.extend(
        [
            '<text x="855" y="414" text-anchor="middle" class="label">Target negative log-likelihood (lower is better)</text>',
            '<text x="855" y="443" text-anchor="middle" class="label">Native-32B exact continuation match</text>',
            f'<text x="855" y="483" text-anchor="middle" style="font-family:Arial;font-size:38px;font-weight:600;fill:{ORANGE}">{exact["exact_prompts"]}/{exact["total_prompts"]}</text>',
            '<text x="855" y="508" text-anchor="middle" class="sub">Task-score retention does not imply native-state equivalence</text>',
            '<line x1="165" y1="372" x2="510" y2="372" class="axis"/>',
            '<line x1="680" y1="372" x2="1030" y2="372" class="axis"/>',
            '<text x="550" y="555" text-anchor="middle" class="note">Separate evaluations: accuracy and continuation metrics must not be pooled into one quality score.</text>',
            "</svg>",
        ]
    )
    OUTPUT.write_text("\n".join(svg) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
