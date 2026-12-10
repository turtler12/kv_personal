"""Compare raw, full-budget answers from frozen selector-free development cases."""

import argparse
import html
import io
import json
import os
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.inkling_official_inventory import sha

TASKS = {"quality_chat@off": "QuALITY", "ruler@off": "RULER", "longbench2_chat@off": "LongBench v2"}
ARMS = ("mini", "candidate", "small")
COLORS = ("#b6c5ce", "#99c6dc", "#19567b")
NAMES = {
    "native-full": "Small reads the full input",
    "blocks-all-native": "Small reads every block independently",
    "blocks-three-quarters": "Small reads three of four blocks, Mini maps the rest",
    "blocks-half": "Small reads every other block, Mini maps the rest",
    "blocks-quarter": "Small reads every fourth block, Mini maps the rest",
    "blocks-quarter-calibrated": "Every fourth Small block, gap K/V calibrated on fixed native observations",
    "blocks-half-calibrated": "Every other Small block, gap K/V calibrated on fixed native observations",
    "blocks-quarter-matched-readout": "Every fourth Small block, calibrated Mini keys and refitted values in the gaps",
    "anchor-refresh-matched": "Original Mini positions, learned K/V gains at fixed Small anchors",
    "grid-genuine-uniform": "Compact genuine Mini, uniform readout-trained value refit",
    "mini-matched-readout-values": "Original positions, values refitted under calibrated Mini keys",
    "mini-key-geometry-joint": "Original positions, calibrated Mini keys and earlier readout-trained values",
    "mini-prefix-distill-values": "Original positions, Mini values trained on the passage readout",
    "mini-transition-both": "Original positions, token-transition correction for Mini keys and values",
    "grid-receiver-logit": "Fixed grid, correction trained against receiver logits",
    "tail-2-native": "Fixed compact prefix, Small reads the final half of the document",
    "tail-2-value": "Fixed compact prefix with learned Mini values, Small reads the final half",
    "frozen-small17-mixed": "Mini + first 17 Small blocks",
    "grid-native-control": "Fixed grid, native Small",
    "grid-learned-memory": "Fixed grid, learned values from Mini",
    "grid-query-true": "Fixed grid, learned Mini keys and values",
    "grid-query-distilled": "Fixed grid, distilled Mini keys and values",
    "grid-query-smallonly": "Fixed grid, corrected from Small alone",
    "grid-v4-distilled-trained": "Fixed grid, distilled Mini values",
    "grid-lift-true": "Original positions, repeated Mini-corrected memory",
    "small11-native-query-k-refit-v": "Mini + 11 Small blocks, refitted keys and values",
}


def summarize(path):
    proof = json.loads((path.parent / "index.json").read_text())
    assert sha(path) == proof["paired_sha256"]
    rows = [json.loads(l) for l in path.open()]
    assert len(rows) == len({r["uid"] for r in rows}) == proof["n"] == 12
    stats = {}
    flags = []
    native = {}
    for key in TASKS:
        subset = [r for r in rows if r["benchmark"] == key]
        assert len(subset) == 4
        d = {}
        for label in ARMS:
            aa = []
            for r in subset:
                arm = r["answers"]
                a = arm["mapped" if "mapped" in arm else "control"] if label == "candidate" else arm[label]
                aa.append(a)
            d[label] = dict(
                score=mean(a["score"] for a in aa),
                output_tokens=mean(a["response"]["gen_tokens"] for a in aa),
                capped=sum(bool(a["response"]["truncated"]) for a in aa),
            )
        stats[key] = d
        for r in subset:
            native[r["uid"]] = [r["input_ids_sha256"], r["answers"]["mini"]["score"], r["answers"]["small"]["score"]]
            if r["flags"]:
                flags.append(dict(uid=r["uid"], flags=r["flags"]))
    return dict(
        n=12,
        membership_sha256=proof["inputs_sha256"],
        source_sha256=proof["paired_sha256"],
        answers=str(path.resolve()),
        by_task=stats,
        flags=flags,
    ), native


def draw(data):
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    x = np.arange(len(TASKS))
    width = 0.23
    for i, label in enumerate(ARMS):
        b = ax.bar(
            x + (i - 1) * width,
            [data["by_task"][k][label]["score"] for k in TASKS],
            width,
            color=COLORS[i],
            edgecolor="#344d5c",
            linewidth=0.7,
            label=("Native Mini", "Candidate", "Native Small")[i],
            zorder=2,
        )
        ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
    ax.set(
        ylim=(0, 1.12),
        yticks=np.arange(0, 1.01, 0.2),
        ylabel="Mean task score",
        xticks=x,
        xticklabels=list(TASKS.values()),
    )
    ax.grid(axis="y", color="#e5e3df", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=3)
    iofig = io.StringIO()
    fig.savefig(iofig, format="svg")
    plt.close(fig)
    svg = "<svg" + iofig.getvalue().split("<svg", 1)[1]
    return "\n".join(line.rstrip() for line in svg.splitlines())


def publish(root, output):
    results = {}
    expected = None
    for proof in sorted(root.glob("*/published.json")):
        assert json.loads(proof.read_text())["complete"]
        (path,) = list(proof.parent.glob("answer-data/*/paired.jsonl"))
        data, native = summarize(path)
        if expected is None:
            expected = native
        assert native == expected
        results[proof.parent.name] = data
    if not results:
        return
    names = list(results)
    first = next(
        (x for x in ("grid-query-true", "grid-learned-memory", "frozen-small17-mixed") if x in names), names[0]
    )
    ordered = [first, *[n for n in names if n != first]]
    options = []
    sections = []
    for i, k in enumerate(ordered):
        d = results[k]
        title = html.escape(NAMES.get(k, k))
        options.append(f'<option value="{i}">{title}</option>')
        stats = []
        for task, item in d["by_task"].items():
            tds = "".join(f"<td>{item[arm]['output_tokens']:.0f} · {item[arm]['capped']}/4</td>" for arm in ARMS)
            stats.append(f"<tr><th>{TASKS[task]}</th>{tds}</tr>")
        totals = {a: mean(z[a]["score"] for z in d["by_task"].values()) for a in ARMS}
        path = html.escape(d["answers"])
        rel = html.escape(os.path.relpath(d["answers"], output.parent))
        sections.append(
            f'<section id="chart{i}" {"hidden" if i else ""}><h2>{title}</h2>'
            f"<p>Mean across the three tasks: Mini {totals['mini']:.3f}, candidate {totals['candidate']:.3f}, Small {totals['small']:.3f}.</p>"
            + draw(d)
            + "<h3>Mean answer tokens · responses reaching the cap</h3><table><thead><tr><th>Task</th><th>Native Mini</th><th>Candidate</th><th>Native Small</th></tr></thead><tbody>"
            + "".join(stats)
            + f'</tbody></table><p><a href="{rel}">All 12 paired questions, answers and flags</a><br><small>{path}</small></p></section>'
        )
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Inkling transfer development comparisons</title>
<style>body{max-width:920px;margin:42px auto;padding:0 20px;font:16px/1.5 system-ui;color:#26323b}h1,h2,h3{line-height:1.2}h1{font-size:31px}select{padding:8px;max-width:100%}svg{width:100%;height:auto}td,th{padding:6px 15px;border-bottom:1px solid #dedbd6;text-align:right}th:first-child{text-align:left}small{overflow-wrap:anywhere}section{margin-top:25px}</style>
<h1>Inkling Mini → Small development quality</h1><p>Four fixed questions per benchmark. Each run keeps the original answer budget. RULER awards partial credit. The separate 100-question-per-task suite includes 11 historical regression panels and two newly sampled panels.</p><label>Candidate <select id="select">"""
        + "".join(options)
        + "</select></label>"
        + "".join(sections)
        + """<script>document.getElementById("select").onchange=e=>document.querySelectorAll("section").forEach((s,i)=>s.hidden=i!==Number(e.target.value));</script></html>"""
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, value in [(output, page), (output.with_suffix(".json"), json.dumps(results, indent=2))]:
        t = path.with_suffix(path.suffix + ".new")
        t.write_text(value)
        t.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    publish(a.root, a.output)
