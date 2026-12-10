"""Render paired benchmark quality and output length against the actual translated prefix."""

import argparse
import hashlib
import html
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.inkling_official_inventory import TASKS
from scripts.inkling_official_report import COLORS, LABELS, ORDER, metrics


def summarize(rows):
    seen = set()
    buckets = defaultdict(list)
    for r in rows:
        uid = (r["dataset"], r["uid"])
        if uid in seen:
            raise ValueError("duplicate question")
        seen.add(uid)
        n = r["actual_translated_prefix_tokens"]
        assert n > 0 and n + r["actual_native_suffix_tokens"] == r["prompt_tokens"]
        for arm in ORDER:
            a = r["answers"][arm]
            assert a["score_status"] == "scored" and a["input_ids_sha256"] == r["original_input_ids_sha256"]
        edge = max(128, 1 << ((n - 1).bit_length()))
        buckets[(r["dataset"], edge)].append(r)
    result = {}
    for (task, edge), items in sorted(buckets.items()):
        b = metrics(items)[task]
        b["median_prefix"] = int(np.median([r["actual_translated_prefix_tokens"] for r in items]))
        b["prefix_range"] = [
            min(r["actual_translated_prefix_tokens"] for r in items),
            max(r["actual_translated_prefix_tokens"] for r in items),
        ]
        b["upper_edge"] = edge
        for arm in ORDER:
            aa = [r["answers"][arm] for r in items]
            lens = [
                a["gen_tokens"]
                for a in aa
                if isinstance(a.get("gen_tokens"), int) and a.get("finish") in ("stop", "length")
            ]
            b["arms"][arm].update(
                generated=len(lens),
                median_generated=float(np.median(lens)) if lens else None,
                capped=sum(a.get("finish") == "length" for a in aa) if lens else None,
            )
        result.setdefault(task, []).append(b)
    return result


def label(n):
    return f"{n / 1024:.1f}K" if n >= 1024 else str(int(n))


def figure(task, points, png=None):
    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    for i, arm in enumerate(ORDER):
        x = np.array([p["median_prefix"] for p in points]) * (1.0 + (i - 1) * 0.025)
        y = np.array([p["arms"][arm]["mean"] for p in points])
        lo, hi = np.array([p["arms"][arm]["ci95"] for p in points]).T
        ax.plot(
            x,
            y,
            color=COLORS[arm],
            marker=("s", "o", "D")[i],
            markersize=6,
            lw=2.4,
            label=LABELS[arm],
            markeredgecolor="#364854",
            markeredgewidth=0.75,
        )
        mask = np.array([p["documents"] > 1 for p in points])
        if mask.any():
            ax.errorbar(
                x[mask],
                y[mask],
                yerr=np.array([np.maximum(y - lo, 0), np.maximum(hi - y, 0)])[:, mask],
                fmt="none",
                ecolor=COLORS[arm],
                capsize=3,
                lw=1.2,
                alpha=0.85,
            )
    ax.set_xscale("log", base=2)
    left = min(p["median_prefix"] for p in points)
    right = max(p["median_prefix"] for p in points)
    ax.set_xlim(left / 1.33, right * 1.33)
    ax.set_ylim(-0.025, 1.045)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticks([p["median_prefix"] for p in points], [f"{label(p['median_prefix'])}\nn={p['n']}" for p in points])
    ax.set_xlabel("Translated original prefix, tokens (median in each length bucket)")
    ax.set_ylabel("Benchmark score")
    ax.set_title(TASKS[task], loc="left", fontweight="bold", fontsize=16)
    ax.grid(axis="y", color="#e3e0d9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b9b5b0")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False)
    fig.tight_layout()
    if png:
        fig.savefig(png, dpi=165, bbox_inches="tight", facecolor="white")
    raw = io.StringIO()
    fig.savefig(raw, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = raw.getvalue()[raw.getvalue().index("<svg") :]
    return "\n".join(line.rstrip() for line in svg.splitlines())


def build(source, target):
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows:
        raise ValueError("no paired rows")
    candidates = {r["recipe_digest"] for r in rows}
    assert len(candidates) == 1
    result = summarize(rows)
    preferred = next(
        (k for k in ("longbench2_chat@off", "quality_chat@off", "ruler@off") if k in result), next(iter(result))
    )
    datasets = [preferred, *[k for k in TASKS if k in result and k != preferred]]
    panels = []
    opts = []
    for i, task in enumerate(datasets):
        points = result[task]
        svg = figure(task, points, target.with_suffix(".png") if not i else None)
        opts.append(f'<option value="t{i}">{html.escape(TASKS[task])}</option>')
        table = []
        for p in points:
            cells = [f"{label(p['prefix_range'][0])}–{label(p['prefix_range'][1])}", str(p["n"])]
            for arm in ORDER:
                a = p["arms"][arm]
                cells.append(
                    "—" if not a["generated"] else f"{a['median_generated']:g} / {a['capped']} of {a['generated']}"
                )
            table.append("<tr>" + "".join("<td>" + v + "</td>" for v in cells) + "</tr>")
        panels.append(
            f'<section id="t{i}"'
            + (" hidden" if i else "")
            + f">{svg}<h2>Generated output</h2><p>Each cell gives median output tokens and the number of responses that reached the generation cap. Likelihood tasks have no generated answer length.</p><table><thead><tr><th>Prefix range</th><th>Questions</th>"
            + "".join(f"<th>{LABELS[a]}</th>" for a in ORDER)
            + "</tr></thead><tbody>"
            + "".join(table)
            + "</tbody></table></section>"
        )
    payload = dict(
        source=str(source.resolve()),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        n=len(rows),
        recipe_digest=candidates.pop(),
        benchmarks=result,
        aggregation="powers-of-two prefix buckets; joint bootstrap over documents, 2000 draws; fixed questions, original budgets",
    )
    target.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    tmpl = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling transfer quality by context length</title><style>body{font:16px/1.48 system-ui;color:#262724;max-width:1050px;margin:36px auto;padding:0 20px}h1{font-size:28px}h2{font-size:19px}svg{width:100%;height:auto}select{font:inherit;border:1px solid #999;padding:5px}td,th{text-align:left;padding:8px 12px;border-bottom:1px solid #ddd}table{border-collapse:collapse}code{overflow-wrap:anywhere}p{color:#4d4f4d}</style>"""
    target.write_text(
        tmpl
        + "<h1>Transfer quality by context length</h1><p>"
        + str(len(rows))
        + " paired questions across "
        + str(len(datasets))
        + " benchmark(s). Each point uses the same original questions for all three routes. Whiskers show 95% document-bootstrap intervals. Points are offset slightly to make coincident scores visible.</p><label>Benchmark <select onchange=\"for(const s of document.querySelectorAll('section')) s.hidden=s.id!==this.value\">"
        + "".join(opts)
        + "</select></label>"
        + "".join(panels)
        + "<p>Paired answers and source lengths · <code>"
        + html.escape(str(source.resolve()))
        + '</code></p><p><a href="'
        + target.with_suffix(".json").name
        + '">Download figure data</a></p>'
    )
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    res = build(a.paired, a.output)
    print(res["n"], len(res["benchmarks"]), res["source_sha256"])
