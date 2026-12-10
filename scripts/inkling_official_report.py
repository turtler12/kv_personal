"""Standalone three-arm scientific quality figure from verified paired answer rows."""

from __future__ import annotations

import argparse
import html
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from scripts.inkling_official_inventory import ROLES, TASKS, sha

COLORS = {"small": "#b7c8d3", "mapped": "#9dc6d8", "big": "#15577e"}
LABELS = {"small": "Native Mini", "mapped": "Mini → Small", "big": "Native Small"}
ORDER = ("small", "mapped", "big")


def metrics(rows, *, draws=2000, seed=20261210):
    """Bootstrap documents jointly across arms; score ratio is not accuracy."""
    rng = np.random.default_rng(seed)
    result = {}
    for task, label in TASKS.items():
        subset = [r for r in rows if r["dataset"] == task]
        bydoc = defaultdict(list)
        for row in subset:
            scores = [row["answers"][arm]["score"] for arm in ORDER]
            if any(not isinstance(v, (int, float)) or not np.isfinite(v) or not 0 <= v <= 1 for v in scores):
                raise ValueError("invalid official score")
            bydoc[row["doc"]].append(scores)
        groups = [np.asarray(v, float) for v in bydoc.values()]
        if not groups:
            result[task] = dict(label=label, n=0, documents=0, arms={}, delta=None)
            continue
        values = np.concatenate(groups)
        means = values.mean(axis=0)
        sums = np.asarray([v.sum(axis=0) for v in groups])
        sizes = np.asarray([len(v) for v in groups])
        chosen = rng.integers(0, len(groups), (draws, len(groups)))
        boot = sums[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)[:, None]
        ci = np.quantile(boot, [0.025, 0.975], axis=0)
        arms = {arm: dict(mean=float(means[i]), ci95=[float(ci[0, i]), float(ci[1, i])]) for i, arm in enumerate(ORDER)}
        delta = boot[:, 1] - boot[:, 2]
        result[task] = dict(
            label=label,
            n=len(subset),
            documents=len(groups),
            arms=arms,
            delta=dict(mean=float(means[1] - means[2]), ci95=np.quantile(delta, [0.025, 0.975]).tolist()),
        )
    return result


def draw(stats, title, png=None, *, mapped_label="Mini → Small", tasks=None):
    labels = {**LABELS, "mapped": mapped_label}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    selected = list(TASKS) if tasks is None else list(tasks)
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(TASKS):
        raise ValueError("invalid chart benchmark subset")
    fig, ax = plt.subplots(figsize=(19 if len(selected) == len(TASKS) else 12, 6.2))
    tasks = selected
    width = 0.24
    for j, arm in enumerate(ORDER):
        for i, task in enumerate(tasks):
            cell = stats[task]
            if not cell["n"]:
                continue
            m = cell["arms"][arm]
            x = i + (j - 1) * width
            ax.bar(
                x,
                m["mean"],
                width,
                color=COLORS[arm],
                edgecolor="#466275",
                linewidth=1.1,
                label=labels[arm] if i == 0 else None,
                zorder=3,
            )
            ax.errorbar(
                x,
                m["mean"],
                yerr=[[max(0, m["mean"] - m["ci95"][0])], [max(0, m["ci95"][1] - m["mean"])]],
                color="#647480",
                alpha=0.55,
                capsize=2,
                lw=0.8,
                zorder=4,
            )
            ax.text(
                x,
                m["mean"] + 0.027,
                f"{m['mean']:.2f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=9,
                weight="bold",
            )
    short = {"ARC-Challenge": "ARC-C", "BAMBOO PaperQA": "BAMBOO", "LongBench v2": "LongBench v2", "DevEval": "DevEval"}
    ax.set_xticks(
        range(len(tasks)),
        [short.get(TASKS[t], TASKS[t]) + "\n" + (f"n={stats[t]['n']}" if stats[t]["n"] else "pending") for t in tasks],
    )
    ax.set_ylim(0, 1.12)
    ax.set_xlim(-0.6, len(tasks) - 0.4)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="y", color="#e7e5df", lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b8b5ac")
    ax.tick_params(length=0, pad=12, colors="#46443e")
    ax.set_ylabel("Official score (task-specific)")
    ax.legend(
        handles=[Patch(facecolor=COLORS[arm], edgecolor="#466275", label=labels[arm]) for arm in ORDER],
        ncol=3,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, 1.18),
    )
    ax.set_title(title, loc="left", pad=48, weight="bold", fontsize=16)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.15, top=0.76)
    stream = io.StringIO()
    fig.savefig(stream, format="svg", facecolor="white")
    if png:
        fig.savefig(png, dpi=160, facecolor="white")
    plt.close(fig)
    return "<svg" + stream.getvalue().split("<svg", 1)[1]


def build(paired, output, *, title="Previous mapper · 48 Mini visits · fixed 1,024-token tail"):
    paired, output = Path(paired), Path(output)
    rows = [json.loads(line) for line in paired.open() if line.strip()]
    seen = set()
    for row in rows:
        key = (row["dataset"], row["uid"])
        if key in seen:
            raise ValueError("duplicate paired item")
        seen.add(key)
        if set(row["answers"]) != set(ROLES):
            raise ValueError("requires all three actual model answers")
        for answer in row["answers"].values():
            if answer["score_status"] != "scored" or answer["input_ids_sha256"] != row["original_input_ids_sha256"]:
                raise ValueError("missing official score or mismatched original input")
    stats = metrics(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    svg = draw(stats, title, output.with_suffix(".png"))
    payload = dict(
        source=str(paired),
        source_sha256=sha(paired),
        rows=len(rows),
        requested_rows=1300,
        arm_roles=ROLES,
        benchmarks=stats,
        bootstrap=dict(unit="document", paired=True, draws=2000, seed=20261210),
        partition=sorted({r["partition"] for r in rows}),
        mapper_digests=sorted({r["mapper_digest"] for r in rows}),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    output.with_suffix(".svg").write_text(svg)
    table = []
    for task in TASKS:
        c = stats[task]
        vals = [f"{c['arms'][arm]['mean']:.3f}" if c["n"] else "—" for arm in ORDER]
        delta = f"{100 * c['delta']['mean']:+.1f} pp" if c["n"] else "—"
        table.append(
            "<tr><td>"
            + html.escape(TASKS[task])
            + "</td><td>"
            + str(c["n"])
            + "/100</td><td>"
            + str(c["documents"])
            + "</td>"
            + "".join("<td>" + v + "</td>" for v in vals)
            + "<td>"
            + delta
            + "</td></tr>"
        )
    partitions = ", ".join(payload["partition"])
    missing = [TASKS[task] for task, cell in stats.items() if cell["n"] < 100]
    coverage_note = (
        ("Incomplete: " + ", ".join(missing) + ". Missing rows are not scored as zero.")
        if missing
        else "All 13 tasks have 100 paired, scored questions."
    )
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>body{{font:16px/1.55 system-ui,sans-serif;color:#34342f;margin:32px auto;max-width:1600px;padding:0 24px}}h1{{font-size:28px}}.note{{background:#f4f3ef;border-left:4px solid #9dc6d8;padding:14px 20px}}svg{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px 14px;text-align:right;border-bottom:1px solid #e7e5df}}th:first-child,td:first-child{{text-align:left}}code{{font-size:13px;overflow-wrap:anywhere}}a{{color:#15577e}}.figure{{overflow-x:auto;min-height:420px}}.figure svg{{min-width:1000px}}</style>
<h1>{html.escape(title)}</h1><p>{len(rows):,} / 1,300 requested questions · three actual answers per plotted question · fixed original prompts.</p>
<div class="note"><strong>These are measured quality results, not a claim that transfer reaches native quality.</strong>
The historical 11-task sample has already been exposed and is a regression panel. {html.escape(coverage_note)} Each mapper population is reported separately.</div>
<div class="figure">{svg}</div><p>Whiskers: paired document-bootstrap 95% intervals (2,000 draws). Scores use each task’s repository scorer; MRCR, LoCoMo and RULER can give partial credit. Different tasks do not share an identical metric. Small samples and shared documents limit precision; LoCoMo contains only 10 conversations.</p>
<table><thead><tr><th>Benchmark</th><th>Paired count</th><th>Documents</th><th>Native Mini</th><th>Transfer</th><th>Native Small</th><th>Transfer − Small</th></tr></thead><tbody>{"".join(table)}</tbody></table>
<p>All raw questions, answers, output token IDs, scores, provenance and interesting flags: <code>{html.escape(str(paired))}</code>.</p>
<p>Snapshot SHA-256: <code>{payload["source_sha256"]}</code><br>Partition: <code>{html.escape(partitions)}</code></p>
<p><a href="fixed-tail-window2-speed.html">Measured latency · exact current checkpoint</a> · <a href="official-hillclimb-by-context.html">Quality by original context length</a> · <a href="{output.with_suffix(".json").name}">Figure data</a> · <a href="{output.with_suffix(".svg").name}">Export SVG</a></p></html>'''
    output.write_text(page)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--title", default="Previous mapper · 48 Mini visits · fixed 1,024-token tail")
    args = p.parse_args()
    result = build(args.paired, args.output, title=args.title)
    print(json.dumps(dict(rows=result["rows"], html=str(args.output))))


if __name__ == "__main__":
    main()
