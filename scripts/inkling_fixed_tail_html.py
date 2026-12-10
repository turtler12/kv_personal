"""Build the standalone Inkling report from a verified, paired fixed-tail snapshot."""

import argparse
import base64
import io
import json
from collections import defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from inkling_fig_length import summarize

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/inkling/figures"
TASKS = {
    "arc_chat@off": "ARC-Challenge",
    "hellaswag@off": "HellaSwag",
    "piqa@off": "PIQA",
    "zebralogic@off": "ZebraLogic",
    "quality_chat@off": "QuALITY",
    "contractnli@off": "ContractNLI",
    "bamboo@off": "BAMBOO PaperQA",
    "ruler@off": "RULER",
    "longbench2_chat@off": "LongBench v2",
    "mrcr@off": "MRCR",
    "locomo@off": "LoCoMo",
}
SHORT = {"arc_chat@off", "hellaswag@off", "piqa@off", "zebralogic@off"}
ARMS = {
    "mini": ("Native Mini", "#a4cddd"),
    "mapped": ("Mini → Small transfer", "#478aaa"),
    "small": ("Native Small", "#16567c"),
}


def image_uri(media, data):
    return f"data:image/{media};base64," + base64.b64encode(data).decode("ascii")


def svg(fig):
    with io.BytesIO() as stream:
        fig.savefig(stream, format="svg", bbox_inches="tight", pad_inches=0.12, metadata={"Date": None})
        plt.close(fig)
        return image_uri("svg+xml", stream.getvalue())


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e8e6df", linewidth=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b2a9")
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Mean benchmark score", labelpad=10)


def validate(snapshot):
    rows = snapshot["rows"]
    groups = defaultdict(list)
    coverage = snapshot["coverage"]
    if set(coverage) != set(TASKS) or len({row["uid"] for row in rows}) != len(rows):
        raise ValueError("expected known benchmarks and unique question IDs")
    if snapshot["policy"] != {
        "mapper": "full-state ridge",
        "native_document_tail": 1024,
        "maximum_document_fraction": 0.5,
    }:
        raise ValueError("expected full-state ridge with a capped, fixed document tail")
    for row in rows:
        if (
            row["benchmark"] not in TASKS
            or set(row["scores"]) != set(ARMS)
            or any(not 0 <= score <= 1 for score in row["scores"].values())
            or row["context_tokens"] <= 0
            or row["native_document_tokens"] != min(1024, row["context_tokens"] // 2)
        ):
            raise ValueError(f"invalid paired row {row['uid']}")
        groups[row["benchmark"]].append(row)
    for task, counts in coverage.items():
        if not len(groups[task]) == counts["completed"] <= counts["planned"]:
            raise ValueError(f"coverage mismatch for {task}")
    if sum(counts["planned"] for counts in coverage.values()) != snapshot["expected_total"]:
        raise ValueError("planned count mismatch")
    return groups


def quality(groups):
    tasks = [task for task in TASKS if groups[task]]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    style(ax)
    x = np.arange(len(tasks))
    width = 0.265
    for offset, (arm, (name, color)) in enumerate(ARMS.items(), start=-1):
        scores = [fmean(r["scores"][arm] for r in groups[task]) for task in tasks]
        bars = ax.bar(
            x + offset * width, scores, width * 0.90, label=name, color=color, edgecolor="#385565", linewidth=0.7
        )
        ax.bar_label(bars, labels=[f"{v:.2f}".lstrip("0") for v in scores], fontsize=8.5, padding=3)
    ax.set_xticks(x, [f"{TASKS[t]}\nn = {len(groups[t])}" for t in tasks], fontsize=9)
    ax.set_ylim(0, 1.07)
    nshort = sum(t in SHORT for t in tasks)
    if 0 < nshort < len(tasks):
        ax.axvline(nshort - 0.5, color="#a09d96", linewidth=1, linestyle=(0, (4, 4)))
        for pos, title in [(0, "Short context"), (nshort, "Long context")]:
            ax.text(pos - 0.39, 1.15, title, transform=ax.get_xaxis_transform(), weight="bold")
    return svg(fig)


def length_figures(groups):
    # Reuse the existing per-document bootstrap with bins covering the observed length range.
    records = []
    for task, rows in groups.items():
        for row in rows:
            length = row["context_tokens"]
            bucket = 1 << (length - 1).bit_length()
            for arm, score in row["scores"].items():
                records.append(
                    dict(
                        panel=task,
                        bucket_upper_tokens=bucket,
                        arm=arm,
                        document=row["doc"],
                        original_input_tokens=length,
                        score=score,
                    )
                )
    by_bin = summarize(records)
    images = {}
    for task in TASKS:
        buckets = sorted(b for t, b, arm in by_bin if t == task and arm == "mapped")
        if not buckets:
            continue
        xs = [by_bin[task, b, "mapped"]["tokens"] for b in buckets]
        fig, ax = plt.subplots(figsize=(12, 3.15))
        style(ax)
        ax.set_xscale("log", base=2)
        for arm, marker, pattern in (("mini", "o", "--"), ("small", "D", ":"), ("mapped", "s", "-")):
            points = [by_bin[task, b, arm] for b in buckets]
            color = ARMS[arm][1]
            ax.plot(
                xs,
                [p["mean"] for p in points],
                linestyle=pattern,
                marker=marker,
                color=color,
                markeredgecolor="#375c6e",
                markeredgewidth=0.65,
                linewidth=2.0,
                markersize=6,
            )
            if arm == "mapped":
                for x, p in zip(xs, points, strict=True):
                    if p["low"] is not None:
                        ax.vlines(x, p["low"], p["high"], color=color, alpha=0.6, linewidth=1.5)
                        ax.plot([x, x], [p["low"], p["high"]], marker="_", color=color, ls="none")
        for x, b in zip(xs, buckets, strict=True):
            ax.text(x, 1.06, f"n={by_bin[task, b, 'mapped']['n']}", ha="center", color="#586771", fontsize=9)
        # Use median tick labels only when adjacent medians can both fit.
        ticks = [xs[0]]
        for x in xs[1:]:
            if x / ticks[-1] >= 1.12:
                ticks.append(x)
        ax.set_xticks(ticks, [f"{int(v):,}" if v.is_integer() else f"{v:,.1f}" for v in ticks])
        ax.set_xlim(xs[0] / 1.22, xs[-1] * 1.22)
        ax.set_ylim(-0.025, 1.14)
        ax.set_xlabel("Original document length in tokens (log scale)", labelpad=10)
        images[task] = svg(fig)
    return images


def build(snapshot, latency_figure):
    groups = validate(snapshot)
    full = [t for t in TASKS if len(groups[t]) == snapshot["coverage"][t]["planned"]]
    means = {arm: fmean(fmean(r["scores"][arm] for r in groups[t]) for t in full) for arm in ARMS} if full else {}
    coverage = snapshot["coverage"]
    pending = [TASKS[t] for t in TASKS if not groups[t]]
    observed = sum(map(len, groups.values()))
    stamp = datetime.fromisoformat(snapshot["as_of"]).strftime("%d %b %Y, %H:%M UTC")
    legend = "".join(f'<span><i style="background:{color}"></i>{name}</span>' for name, color in ARMS.values())
    length = length_figures(groups)
    first = "ruler@off" if "ruler@off" in length else next(iter(length))
    options = "".join(
        f'<option value="{task}"{" selected" if task == first else ""}>{TASKS[task]}</option>' for task in length
    )
    panels = "".join(
        f'<img class="length" id="{task}" {"" if task == first else "hidden"} '
        f'alt="Quality by document length on {TASKS[task]}" src="{data}">'
        for task, data in length.items()
    )
    result = (
        (
            f"Across the {len(full)} completed benchmarks, transfer averaged <b>{means['mapped']:.1%}</b>, "
            f"native Mini <b>{means['mini']:.1%}</b> and native Small <b>{means['small']:.1%}</b>."
        )
        if full
        else ""
    )
    partial = [
        f"{TASKS[t]} ({len(groups[t])}/{coverage[t]['planned']})"
        for t in TASKS
        if 0 < len(groups[t]) < coverage[t]["planned"]
    ]
    notes = (("Partial: " + ", ".join(partial) + ". ") if partial else "") + (
        ("Awaiting scores: " + ", ".join(pending) + ".") if pending else ""
    )
    legend_html = f'<div class="legend" aria-label="Model colors">{legend}</div>'
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling Mini → Small | Fixed-tail results</title>
<style>
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:#fff;color:#242e33;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1280px;margin:auto;padding:38px clamp(16px,4vw,62px) 64px}}h1,h2{{line-height:1.18;letter-spacing:-.035em;margin:0 0 .4em}}
h1{{font-size:clamp(30px,4vw,48px)}}h2{{font-size:26px}}.meta,figcaption{{color:#526066}}.meta{{font-size:14px}}
header>p{{margin:.5em 0}}nav{{display:flex;gap:22px;flex-wrap:wrap;margin:18px 0}}a{{color:#16567c;text-underline-offset:3px}}
section{{border-top:1px solid #d6dcde;padding:25px 0 20px}}section p{{max-width:90ch;margin:.5em 0}}
figure{{margin:16px 0 0}}img{{display:block;width:100%;height:auto}}.wide{{overflow-x:auto}}.wide img{{min-width:820px}}
.legend{{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;margin:15px 0 8px}}.legend span{{display:flex;gap:7px;align-items:center}}
.legend i{{width:13px;height:13px;border:1px solid #395766;border-radius:2px}}figcaption{{font-size:14px;margin-top:7px}}
select{{font:inherit;color:#184c67;padding:3px 7px}}label{{font-size:15px;margin-right:5px}}[hidden]{{display:none!important}}
</style><main><header><h1>Inkling Mini → Small</h1>
<p class="meta">Fixed-tail cache transfer · {stamp} · {observed:,} of {snapshot["expected_total"]:,} questions scored across all three paths</p>
<p>{result}</p><nav><a href="#quality">Benchmark quality</a><a href="#length">Quality by context length</a><a href="#latency">Time to first token</a><a href="fixed-tail-speed.html">Updated speed experiments</a></nav></header>
<section id="quality"><h2>Benchmark quality</h2><p>Mini supplies the translated prefix. Small reads the last half of the document, up to 1,024 tokens, and answers the question. The split depends only on token position.</p>{legend_html}
<figure><div class="wide"><img alt="Grouped benchmark scores for native Mini, Mini to Small transfer, and native Small" src="{quality(groups)}"></div>
<figcaption>All three paths used the same original prompt for each question. The overall means above give equal weight to each completed benchmark. {escape(notes)}</figcaption></figure></section>
<section id="length"><h2>Quality by context length</h2><label for="bench">Benchmark</label><select id="bench">{options}</select>{legend_html}
<figure>{panels}<figcaption>Each point is the mean score of the questions in a length bucket, placed at its median document length. Labels give the paired question count. Whiskers show 95% document-bootstrap intervals for transfer when a bucket contains at least two documents. Each bucket contains different questions.</figcaption></figure></section>
<section id="latency"><h2>Cold time to first token</h2><p>This separate pilot used a 64-token document tail and three matched prompts per length. The stacked bars include Mini prefill, cache mapping, file writes and reloads, and Small’s first token.</p>
<figure><img alt="Cold latency pilot. At 32K, transfer took 20.49 seconds and native Small took 2.13 seconds." src="{image_uri("png", latency_figure.read_bytes())}">
<figcaption>The timed implementation passes state through shared-memory files. Timing for the 1,024-token policy and longer contexts was pending at the time of this snapshot.</figcaption></figure></section></main>
<script>const pick=document.querySelector('#bench');pick.addEventListener('change',()=>{{for(const p of document.querySelectorAll('.length'))p.hidden=p.id!==pick.value;}});</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--latency", type=Path, default=FIGURES / "fixed-tail-latency.png")
    parser.add_argument("--output", type=Path, default=FIGURES / "fixed-tail-results.html")
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "inkling-fixed-tail",
            "font.size": 10,
            "axes.labelcolor": "#37474d",
            "text.color": "#263439",
        }
    )
    snapshot = json.loads(args.snapshot.read_text())
    args.output.write_text(build(snapshot, args.latency), encoding="utf-8")


if __name__ == "__main__":
    main()
