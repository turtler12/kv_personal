#!/usr/bin/env python3
"""Write exactly three deterministic, dependency-free 900x520 SVGs."""

import html
import json
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
FIGURES = H / "figures"
W, HH = 900, 520
BLUE, ORANGE, GRAY = "#356a9a", "#d8792d", "#333333"


def esc(x):
    return html.escape(str(x))


def start(title, subtitle, ylabel):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HH}" viewBox="0 0 {W} {HH}">',
        '<rect width="900" height="520" fill="#fff"/>',
        f"<title>{esc(title)}</title>",
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#171717}.t{font-size:20px;font-weight:600}.s{font-size:12px;fill:#555}.a{font-size:12px}.l{font-size:14px}.g{stroke:#ddd;stroke-width:1}.x{stroke:#222;stroke-width:1.2}.ci{stroke-width:2}</style>",
        f'<text x="450" y="28" text-anchor="middle" class="t">{esc(title)}</text>',
        f'<text x="450" y="48" text-anchor="middle" class="s">{esc(subtitle)}</text>',
        f'<text x="18" y="270" text-anchor="middle" class="l" transform="rotate(-90 18 270)">{esc(ylabel)}</text>',
    ]


def axes(s, ymin, ymax, fmt="{:.2f}"):
    for i in range(6):
        v = ymin + (ymax - ymin) * i / 5
        y = 440 - 350 * i / 5
        s += [
            f'<line x1="85" y1="{y}" x2="865" y2="{y}" class="g"/>',
            f'<text x="76" y="{y + 4}" text-anchor="end" class="a">{fmt.format(v)}</text>',
        ]
    s.append('<line x1="85" y1="440" x2="865" y2="440" class="x"/>')


def ypx(v, lo, hi):
    return 440 - 350 * (v - lo) / (hi - lo)


def lineplot(summary, path):
    pts = summary["task_quality"]["selection_curve"]
    strict = summary["task_quality"]["strict_final"]
    q = strict["overall"]
    n = strict["case_count"]
    lo = (
        min(
            min(p[k] for p in pts)
            for k in (
                "mapped_accuracy",
                "native_source_accuracy",
                "native_target_accuracy",
            )
        )
        - 0.03
    )
    hi = (
        max(
            max(p[k] for p in pts)
            for k in (
                "mapped_accuracy",
                "native_source_accuracy",
                "native_target_accuracy",
            )
        )
        + 0.03
    )
    s = start(
        "Task accuracy vs repaired suffix width",
        f"Lines: 128-case selection screen; open diamonds: independent {n}-case result at width 32",
        "Accuracy",
    )
    axes(s, lo, hi)
    specs = [
        ("native_source_accuracy", "Native 4B", BLUE),
        ("mapped_accuracy", "Mapped", ORANGE),
        ("native_target_accuracy", "Native 32B", GRAY),
    ]
    xmin, xmax = (
        min(p["repair_tokens"] for p in pts),
        max(p["repair_tokens"] for p in pts),
    )

    def xpx(v):
        return 130 + 690 * (v - xmin) / (xmax - xmin)

    for key, label, color in specs:
        xy = [(xpx(p["repair_tokens"]), ypx(p[key], lo, hi)) for p in pts]
        s.append(
            '<polyline fill="none" stroke="%s" stroke-width="2.5" points="%s"/>'
            % (color, " ".join(f"{x:.1f},{y:.1f}" for x, y in xy))
        )
        for x, y in xy:
            s.append(f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{color}"/>')
    strict_specs = [
        ("native_8b", BLUE),
        ("mapped_32b_fp8", ORANGE),
        ("native_32b_fp8", GRAY),
    ]
    for key, color in strict_specs:
        x = xpx(32)
        y = ypx(q[key]["accuracy"], lo, hi)
        d = 7
        s.append(
            f'<path d="M {x:.1f} {y - d:.1f} L {x + d:.1f} {y:.1f} L {x:.1f} {y + d:.1f} L {x - d:.1f} {y:.1f} Z" fill="#fff" stroke="{color}" stroke-width="2.5"/>'
        )
    for p in pts:
        s.append(
            f'<text x="{xpx(p["repair_tokens"]):.1f}" y="462" text-anchor="middle" class="a">{p["repair_tokens"]}</text>'
        )
    s += (
        [
            '<text x="475" y="490" text-anchor="middle" class="l">Repaired suffix tokens</text>'
        ]
        + [
            f'<line x1="{210 + i * 210}" y1="505" x2="{230 + i * 210}" y2="505" stroke="{color}" stroke-width="3"/><text x="{237 + i * 210}" y="509" class="a">{esc(label)}</text>'
            for i, (_, label, color) in enumerate(specs)
        ]
        + ["</svg>"]
    )
    path.write_text("\n".join(s) + "\n")


def operating(summary, path):
    arms = summary["long_context"]["arms"]
    specs = [
        ("native_draft_greedy", "Native 4B", BLUE),
        ("mapped_cache_approximate_speculative", "Mapped 4B→32B", ORANGE),
        ("native_target_greedy", "Native 32B BF16", GRAY),
    ]
    points = [
        (
            arms[ak]["ttft_ms"]["median_of_prompt_medians"],
            arms[ak]["effective_tps"]["median_of_prompt_medians"],
            label,
            color,
        )
        for ak, label, color in specs
    ]
    xmin = 0
    xmax = max(x for x, _, _, _ in points) * 1.08
    ymin = 0
    ymax = max(y for _, y, _, _ in points) * 1.18
    s = start(
        "Long-context latency–throughput trade-off",
        "Eight disjoint ~8K-token prompts; 256 generated tokens; median-of-prompt-medians",
        "Throughput (tokens/s; higher is better)",
    )
    axes(s, ymin, ymax, fmt="{:.0f}")
    for i in range(6):
        v = xmin + (xmax - xmin) * i / 5
        x = 85 + 780 * i / 5
        s += [
            f'<line x1="{x}" y1="90" x2="{x}" y2="440" class="g"/>',
            f'<text x="{x}" y="462" text-anchor="middle" class="a">{v:.0f}</text>',
        ]
    s.append(
        '<text x="475" y="490" text-anchor="middle" class="l">Time to first token (ms; lower is better)</text>'
    )
    offsets = [(12, -12), (12, -12), (-12, -12)]
    anchors = ["start", "start", "end"]
    for (ttft, tps, label, color), (dx, dy), anchor in zip(points, offsets, anchors):
        x = 85 + 780 * (ttft - xmin) / (xmax - xmin)
        y = ypx(tps, ymin, ymax)
        s += [
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="#fff" stroke-width="1.5"/>',
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="a">{esc(label)}</text>',
        ]
    s.append("</svg>")
    path.write_text("\n".join(s) + "\n")


def latency(summary, path):
    m = summary["long_context"]["arms"]["mapped_cache_approximate_speculative"]
    comps = [
        ("vs_native_source", "vs native 4B", BLUE),
        ("vs_native_target", "vs native 32B", GRAY),
    ]
    vals = [m[k]["latency_speedup"]["geometric_mean"] for k, _, _ in comps]
    cis = [m[k]["latency_speedup"]["bootstrap_ci"] for k, _, _ in comps]
    hi = max([c["high"] for c in cis] + [1.1]) * 1.12
    s = start(
        "Paired long-context latency speedups",
        "Reference latency / mapped latency; 95% prompt-cluster bootstrap CI",
        "Speedup (×)",
    )
    axes(s, 0, hi, fmt="{:.1f}")
    y = ypx(1, 0, hi)
    s.append(
        f'<line x1="85" y1="{y:.1f}" x2="865" y2="{y:.1f}" stroke="#777" stroke-dasharray="5 4"/>'
    )
    for i, ((_, label, color), v, ci) in enumerate(zip(comps, vals, cis)):
        x = 300 + i * 300
        yl, yh = ypx(ci["low"], 0, hi), ypx(ci["high"], 0, hi)
        yy = ypx(v, 0, hi)
        s += [
            f'<line x1="{x}" y1="{yl:.1f}" x2="{x}" y2="{yh:.1f}" stroke="{color}" class="ci"/>',
            f'<line x1="{x - 9}" y1="{yl:.1f}" x2="{x + 9}" y2="{yl:.1f}" stroke="{color}" class="ci"/>',
            f'<line x1="{x - 9}" y1="{yh:.1f}" x2="{x + 9}" y2="{yh:.1f}" stroke="{color}" class="ci"/>',
            f'<circle cx="{x}" cy="{yy:.1f}" r="6" fill="{color}"/>',
            f'<text x="{x}" y="466" text-anchor="middle" class="l">{esc(label)}</text>',
            f'<text x="{x}" y="{yy - 12:.1f}" text-anchor="middle" class="a">{v:.2f}×</text>',
        ]
    s.append("</svg>")
    path.write_text("\n".join(s) + "\n")


def main():
    p = H / "summary.json"
    if not p.is_file():
        raise SystemExit(
            "BLOCKED: summary.json absent; run analyze.py after mandatory artifacts arrive"
        )
    d = json.loads(p.read_text())
    shutil.rmtree(FIGURES, ignore_errors=True)
    FIGURES.mkdir()
    lineplot(d, FIGURES / "01_task_accuracy.svg")
    operating(d, FIGURES / "02_operating_point.svg")
    latency(d, FIGURES / "03_latency_speedup.svg")
    print("wrote exactly 3 deterministic 900x520 SVGs")


if __name__ == "__main__":
    main()
