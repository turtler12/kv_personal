"""Render paired real-development scores and independently measured TTFT from saved run receipts."""

import argparse
import html
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path

ARMS = {"mini": "Native Mini", "mapped": "Mini → Small", "small": "Native Small"}
NAMES = {
    "arc_chat": "ARC-Challenge",
    "quality_chat": "QuALITY",
    "ruler": "RULER",
    "longbench2_chat": "LongBench v2",
    "mrcr": "MRCR",
}
COLORS = ["#b7b4a9", "#81b5ce", "#185579"]


def load(path):
    return json.loads(path.read_text())


def summarize(run):
    ledger = load(run / "learned-answers/aux17-benchmark-dev.json")
    tasks, rows = {}, []
    for r in ledger["records"]:
        if r["answers"].keys() != ARMS.keys():
            continue
        task = NAMES[r["item"]["eval_id"].split("@")[0]]
        taskrows = tasks.setdefault(task, [])
        arms = {
            k: dict(
                score=a["score"],
                tokens=a["response"]["gen_tokens"],
                capped=a["response"]["truncated"],
                answer=a["response"]["text"],
            )
            for k, a in r["answers"].items()
        }
        taskrows.append(arms)
        rows.append(
            dict(
                uid=r["uid"],
                task=task,
                question=r["item"]["question"],
                gold=r["item"]["gold"],
                flags=r["flags"],
                arms=arms,
                input_ids_sha256=r["input_ids_sha256"],
            )
        )
    quality = [
        dict(
            task=t,
            n=len(rs),
            metrics={
                k: dict(
                    score=statistics.mean(r[k]["score"] for r in rs),
                    tokens=statistics.mean(r[k]["tokens"] for r in rs),
                    capped=sum(r[k]["capped"] for r in rs),
                )
                for k in ARMS
            },
        )
        for t, rs in tasks.items()
    ]
    speed = run / "speed"
    native = {}
    for chunk in (8192, 16384):
        for p in speed.glob(f"native-small-tp8-c{chunk}-*/summary.json"):
            for cell in load(p)["cells"]:
                n = cell["prompt_tokens"]
                if n not in native or native[n]["seconds"] > cell["median_seconds"]:
                    native[n] = dict(tokens=n, seconds=cell["median_seconds"], chunk=chunk, n=cell["n"])
    timed = load(speed / "singlepass-depth6-tails-64k-v4/summary.json")["records"]
    transfer = []
    for suffix in (1, 9, 65):
        rs = [r for r in timed if r["arm"] == "mapped" and r["status"] == "ok" and r["native_tail_tokens"] == suffix]
        assert len(rs) == len({r["original_input_ids_sha256"] for r in rs}) == 3 and all(
            r["prompt_tokens"] == 65536 for r in rs
        )
        sec = statistics.median(r["client_ttft_ms"] for r in rs) / 1000
        transfer.append(
            dict(
                suffix=suffix,
                seconds=sec,
                n=len(rs),
                speedup=native[65536]["seconds"] / sec,
                stages={k: statistics.median(r["phases_ms"][k] for r in rs) for k in rs[0]["phases_ms"]},
            )
        )
    return dict(
        date=datetime.now(UTC).strftime("%d %b %Y %H:%M UTC"),
        quality=quality,
        rows=rows,
        native=[native[n] for n in sorted(native)],
        transfer=transfer,
    )


def bars(categories, series, maximum, unit, title):
    width, height, l, r, top, bottom = 950, 292, 55, 13, 24, 53
    h = height - top - bottom
    step = (width - l - r) / len(categories)
    w = min(55, step * 0.82 / len(series))
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title, quote=True)}"><title>{html.escape(title)}</title>'
    ]
    for ix in range(5):
        value = maximum * ix / 4
        y = top + h - h * ix / 4
        parts.extend(
            [
                f'<path d="M {l} {y} H {width - r}" stroke="#e5e2d9"/>',
                f'<text x="{l - 7}" y="{y + 4}" text-anchor="end">{value:g}</text>',
            ]
        )
    for i, cat in enumerate(categories):
        x0 = l + (i + 0.5) * step
        parts.append(
            f'<text x="{x0}" y="{height - 21}" text-anchor="middle" font-weight="600">{html.escape(cat)}</text>'
        )
        for j, (label, values, color) in enumerate(series):
            v = values[i]
            y = top + h * (1 - v / maximum)
            x = x0 + w * (j - len(series) / 2)
            parts.append(
                f'<rect x="{x + 2}" y="{y}" width="{w - 4}" height="{top + h - y}" fill="{color}"><title>{html.escape(label)} · {v:.3g} {unit}</title></rect>'
            )
            val = f"{v:.2f}".rstrip("0").rstrip(".")
            parts.append(f'<text x="{x + w / 2}" y="{y - 5}" text-anchor="middle">{val}</text>')
    parts.append("</svg>")
    return "".join(parts)


def write_html(d, path):
    quality = d["quality"]
    tasks = [r["task"] for r in quality]
    legend = "".join(
        f'<span><i style="background:{c}"></i>{l}</span>' for l, c in zip(ARMS.values(), COLORS, strict=True)
    )

    def armseries(metric):
        return [
            (label, [r["metrics"][arm][metric] for r in quality], c)
            for (arm, label), c in zip(ARMS.items(), COLORS, strict=True)
        ]

    qplot = bars(tasks, armseries("score"), 1, "score", "Mean quality by benchmark and model")
    lplot = bars(
        tasks,
        armseries("tokens"),
        max(2048, max(max(v) for _, v, _ in armseries("tokens"))),
        "tokens",
        "Mean generated answer length",
    )
    speed = d["transfer"]
    native = next(r for r in d["native"] if r["tokens"] == 65536)
    native_table = "".join(
        f"<tr><td>{r['tokens']:,}</td><td>{r['seconds']:.3f} s</td><td>{r['chunk']:,}</td><td>{r['n']}</td></tr>"
        for r in d["native"]
    )
    timeplot = bars(
        [f"{r['suffix']}-token suffix" for r in speed],
        [
            ("Mini6 transfer", [r["seconds"] for r in speed], COLORS[1]),
            ("Tuned native Small", [native["seconds"]] * len(speed), COLORS[2]),
        ],
        2,
        "s",
        "Time to first token at 65,536 prompt tokens",
    )
    records = []

    def esc(v):
        return html.escape(str(v))

    for r in d["rows"]:
        body = "".join(
            f"<h4>{label} · score {r['arms'][arm]['score']:g} · {r['arms'][arm]['tokens']:,} generated tokens</h4><pre>{esc(r['arms'][arm]['answer'])}</pre>"
            for arm, label in ARMS.items()
        )
        records.append(
            f"<details><summary>{esc(r['uid'])} · {esc(', '.join(r['flags']) or 'paired answers')}</summary><p>{esc(r['question'])}</p><p>Reference answer · {esc(r['gold'])}</p>{body}</details>"
        )
    n = sum(r["n"] for r in quality)
    c = sum(r["metrics"]["mapped"]["capped"] for r in quality)
    counts = ", ".join(f"{r['task']} {r['n']}" for r in quality)
    speedups = ", ".join(f"{r['speedup']:.2f}×" for r in speed)
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling transfer measurements</title>
<style>body{{color:#282b28;max-width:1000px;margin:40px auto;padding:0 22px;font:17px/1.52 system-ui,sans-serif}}h1{{font-size:2.15rem;line-height:1.12}}h2{{margin:38px 0 2px}}p{{margin:8px 0}}small{{color:#575c55}}svg{{width:100%;height:auto;display:block;margin-top:15px}}svg text{{font:13px system-ui;fill:#343831}}.legend span{{margin-right:20px;white-space:nowrap}}i{{display:inline-block;height:10px;width:13px;margin-right:6px}}th,td{{text-align:right;padding:5px 14px;border-bottom:1px solid #ddd}}details{{border-top:1px solid #ddd;padding:10px 0}}summary{{cursor:pointer}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:17rem;overflow:auto;background:#f6f5f1;padding:12px}}</style>
<h1>Inkling Mini → Small transfer</h1><p>{d["date"]} · <a href="official-hillclimb.html">Official benchmark panel</a></p>
<h2>Quality on paired development questions</h2><p>Mean benchmark score, 0–1. Mini executes six visits. Small computes the first three global K/V banks at every translated position. The mapper predicts five later banks. Small reads a fixed document tail of up to 64 tokens and the question.</p>
<p class="legend">{legend}</p>{qplot}<small>Source · aux17 benchmark-development answers. Counts per task: {esc(counts)}. RULER awards partial credit. Each bar uses the same prompts as the other two.</small>
<h2>Answer length on the same questions</h2><p>Mean generated tokens by benchmark. {c} of {n} transfer answers reached the configured generation limit.</p><p class="legend">{legend}</p>{lplot}
<h2>Time to first token at 65,536 tokens</h2><p>Median request-to-first-token time in seconds over three fixed prompts. This sweep uses Mini6 and the base ridge. Small reads the stated suffix; the quality graph above uses an additional Small auxiliary whose timing is measured separately.</p>
<p class="legend"><span><i style="background:{COLORS[1]}"></i>Mini6 transfer</span><span><i style="background:{COLORS[2]}"></i>Tuned native Small</span></p>{timeplot}
<p>Measured speedups, in suffix order: {speedups}. Each median includes the original per-request observations.</p>
<h2>Native Small latency by context length</h2><p>Lowest measured median among the tested standalone TP8 chunk sizes at each length. Prefix caching disabled.</p><table><tr><th>Prompt tokens</th><th>Median TTFT</th><th>Prefill chunk tokens</th><th>Prompts</th></tr>{native_table}</table>
<h2>Paired questions and answers</h2><p>Expand a question to inspect all three answers and the benchmark reference. Flagged rows identify lost native quality and capped generations.</p>
{"".join(records)}</html>""")


def write_canvas(d, path):
    dataset = {k: v for k, v in d.items() if k != "rows"}
    src = """import { BarChart, H1, H2 } from "cursor/canvas"
const d = DATASET
export default function InklingTransfer() {
  const labels = d.quality.map(r => r.task)
  const small = d.native.find(r => r.tokens === 65536)!
  const models = [{key:"mini",label:"Native Mini",tone:"neutral"},{key:"mapped",label:"Mini → Small",tone:"success"},{key:"small",label:"Native Small",tone:"info"}] as const
  return <main style={{maxWidth:980,margin:"auto",padding:24}}>
    <H1>Inkling Mini → Small transfer</H1><p>{d.date} · Deterministic cache translation</p>
    <H2>Quality on paired development questions</H2>
    <p>Mean benchmark score (0–1) by task. Mini executes six visits. Small computes three global K/V banks and the mapper predicts five. The native document tail is capped at 64 tokens.</p>
    <BarChart categories={labels} series={models.map(m=>({name:m.label,tone:m.tone,data:d.quality.map(r=>r.metrics[m.key].score)}))} yMin={0} yMax={1} height={235} showValues/>
    <small>Saved three-arm answers · {d.quality.map(r=>r.task+" n="+r.n).join(" · ")}. RULER awards partial credit.</small>
    <H2>Mean generated tokens per answer</H2><p>Answer length by benchmark on the same paired questions.</p>
    <BarChart categories={labels} series={models.map(m=>({name:m.label,tone:m.tone,data:d.quality.map(r=>r.metrics[m.key].tokens)}))} height={230}/>
    <small>{d.quality.reduce((s,r)=>s+r.metrics.mapped.capped,0)} transfer responses hit the generation cap.</small>
    <H2>Time to first token at 65,536 prompt tokens</H2>
    <p>Median elapsed seconds by number of native suffix tokens. This separate latency experiment uses the Mini6 base ridge.</p>
    <BarChart categories={d.transfer.map(r=>r.suffix+" suffix tokens")} series={[{name:"Mini6 transfer",tone:"success",data:d.transfer.map(r=>Number(r.seconds.toFixed(3)))},{name:"Tuned native Small",tone:"info",data:d.transfer.map(()=>Number(small.seconds.toFixed(3)))}]} valueSuffix=" s" height={225} showValues/>
    <small>Three frozen real-text prompts. Native Small uses TP8 and the fastest tested standalone chunk size.</small>
  </main>
}"""
    path.write_text(src.replace("DATASET", json.dumps(dataset, separators=(",", ":"))) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--html", type=Path, required=True)
    p.add_argument("--canvas", type=Path)
    a = p.parse_args()
    data = summarize(a.run)
    write_html(data, a.html)
    if a.canvas:
        write_canvas(data, a.canvas)
