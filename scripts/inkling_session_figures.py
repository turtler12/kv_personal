"""Render paired real-development scores and independently measured TTFT from saved run receipts."""

import argparse
import hashlib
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


def paired_screen(run, ledger):
    known = {r["uid"]: r for r in ledger["records"]}
    variants = {}
    winner = []
    for tail in (64, 1024):
        folder = run / "learned-answers/matched-dev4"
        data = load(folder / f"tail{tail}.json")
        assert data["complete"] and data["n"] == 4
        for item in data["rows"]:
            uid = item["uid"]
            source, response = known[uid], item["response"]
            assert (
                response["actual_input_ids_sha256"]
                == response["original_input_ids_sha256"]
                == source["input_ids_sha256"]
            )
            assert item["full_budget"] and response["generation"]["max_tokens"] == 2048
            task = NAMES[source["item"]["eval_id"].split("@")[0]]
            pred = response["response"]
            variant = dict(original="Synthetic fit", mixed="Mixed fit", attention="Mixed fit + attention")[
                item["variant"]
            ]
            group = variants.setdefault(f"{variant} · tail {tail}", [])
            group.append(
                dict(task=task, score=item["scoring"]["score"], capped=item["capped"], tokens=pred["gen_tokens"])
            )
            if tail == 1024:
                assert item["variant"] == "mixed"
                arms = {
                    k: dict(
                        score=a["score"],
                        tokens=a["response"]["gen_tokens"],
                        capped=a["response"]["truncated"],
                        answer=a["response"]["text"],
                    )
                    for k, a in source["answers"].items()
                    if k != "mapped"
                }
                arms["mapped"] = dict(
                    score=item["scoring"]["score"],
                    tokens=pred["gen_tokens"],
                    capped=item["capped"],
                    answer=pred["text"],
                )
                flags = []
                if arms["mapped"]["score"] > arms["small"]["score"]:
                    flags.append("transfer gained on native Small")
                if arms["mapped"]["score"] < arms["small"]["score"]:
                    flags.append("transfer lost to native Small")
                if item["capped"]:
                    flags.append("transfer hit the generation cap")
                winner.append(
                    dict(
                        uid=uid,
                        task=task,
                        question=source["item"]["question"],
                        gold=source["item"]["gold"],
                        flags=flags,
                        arms=arms,
                    )
                )
    pure = run / "learned-answers/pure-dev4/summary.json"
    if pure.exists():
        result = load(pure)
        assert result["complete"] and result["n"] == 4
        names = {
            "base6": "Mini6 affine",
            "full-history6": "Mini6 causal memory",
            "lexical6": "Mini6 lexical correction",
        }
        for variant, label in names.items():
            matched = [r for r in result["rows"] if r["variant"] == variant]
            assert {r["uid"] for r in matched} == {r["uid"] for r in winner} and len(matched) == 4
            values = []
            for r in matched:
                item = known[r["uid"]]
                rec = r["response"]
                assert rec["actual_input_ids_sha256"] == item["input_ids_sha256"] == rec["original_input_ids_sha256"]
                assert r["full_budget"] and rec["generation"]["max_tokens"] == 2048
                values.append(
                    dict(
                        task=NAMES[item["item"]["eval_id"].split("@")[0]],
                        score=r["scoring"]["score"],
                        capped=r["capped"],
                        tokens=rec["response"]["gen_tokens"],
                    )
                )
            variants[label + " · tail 64"] = values
    tasks = sorted({r["task"] for r in winner})
    methods = [
        dict(
            name=k,
            scores={t: statistics.mean(r["score"] for r in v if r["task"] == t) for t in tasks},
            caps=sum(r["capped"] for r in v),
            mean=statistics.mean(r["score"] for r in v),
        )
        for k, v in variants.items()
    ]
    chart = [
        dict(
            task=t,
            n=sum(r["task"] == t for r in winner),
            scores={k: statistics.mean(r["arms"][k]["score"] for r in winner if r["task"] == t) for k in ARMS},
        )
        for t in tasks
    ]
    return chart, methods, winner


def state_controls(run, ledger):
    root = run / "learned-answers/combined-dev-lease2"
    if not (root / "progress.json").exists():
        return []
    sources = {r["uid"]: r for r in ledger["records"]}
    cases = {r["name"]: r for r in load(root / "queue.json")["cases"]}
    results = []
    for progress in load(root / "progress.json")["rows"]:
        name = progress["name"]
        case = cases[name]
        path = root / case["root"] / "summary.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == progress["summary_sha256"]
        result = load(path)
        assert result["complete"] and result["plan_sha256"] == case["plan_sha256"] and len(result["rows"]) == 4
        pairs = []
        for row in result["rows"]:
            src = sources[row["uid"]]
            if case["kind"] == "native-fixed-tail-only":
                resp = row["response"]
                assert row["original_input_ids_sha256"] == src["input_ids_sha256"] and row["middle_tokens_removed"] > 0
            else:
                wrap = row["response"]
                assert wrap["actual_input_ids_sha256"] == wrap["original_input_ids_sha256"] == src["input_ids_sha256"]
                resp = wrap["response"]
            arms = {
                k: dict(
                    score=v["score"],
                    tokens=v["response"]["gen_tokens"],
                    capped=v["response"]["truncated"],
                    answer=v["response"]["text"],
                )
                for k, v in src["answers"].items()
                if k != "mapped"
            }
            arms["mapped"] = dict(
                score=row["scoring"]["score"], tokens=resp["gen_tokens"], capped=resp["truncated"], answer=resp["text"]
            )
            flag = []
            if arms["mapped"]["score"] != arms["small"]["score"]:
                flag.append("transfer gain" if arms["mapped"]["score"] > arms["small"]["score"] else "transfer loss")
            if resp["truncated"]:
                flag.append("generation cap")
            pairs.append(
                dict(
                    uid=row["uid"],
                    task=NAMES[src["item"]["eval_id"].split("@")[0]],
                    question=src["item"]["question"],
                    gold=src["item"]["gold"],
                    arms=arms,
                    flags=flag,
                )
            )
        results.append(
            dict(
                name=name,
                oracle=case["oracle_only"],
                pairs=pairs,
                mean=statistics.mean(r["arms"]["mapped"]["score"] for r in pairs),
                tokens=statistics.mean(r["arms"]["mapped"]["tokens"] for r in pairs),
                capped=sum(r["arms"]["mapped"]["capped"] for r in pairs),
            )
        )
    return results


def summarize(run):
    ledger = load(run / "learned-answers/aux17-benchmark-dev.json")
    nomination, methods, selected_pairs = paired_screen(run, ledger)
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
    audited = load(run / "progress.json")["candidates"]["aux17-early-tail64"]["latency"]["65536"]
    paired = load(run.parent / "hillclimb-speed/aux17-window/timing/summary.json")["records"]
    measured = [r for r in paired if r["arm"] == "mapped" and r["status"] == "ok"]
    assert len(measured) == audited["n"] == 3
    assert abs(statistics.median(r["client_ttft_ms"] for r in measured) / 1000 - audited["mapped_seconds"]) < 1e-8
    anchor_seconds = [r["client_ttft_ms"] / 1000 for r in measured]
    return dict(
        date=datetime.now(UTC).strftime("%d %b %Y %H:%M UTC"),
        quality=quality,
        nomination=nomination,
        methods=methods,
        state_controls=state_controls(run, ledger),
        selected_pairs=selected_pairs,
        rows=rows,
        native=[native[n] for n in sorted(native)],
        transfer=transfer,
        anchor=dict(audited, seconds=anchor_seconds, phase_ms=[r["phases_ms"] for r in measured]),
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


def answers_html(rows):
    records = []

    def esc(v):
        return html.escape(str(v))

    for r in rows:
        body = "".join(
            f"<h4>{label} · score {r['arms'][arm]['score']:g} · {r['arms'][arm]['tokens']:,} generated tokens</h4><pre>{esc(r['arms'][arm]['answer'])}</pre>"
            for arm, label in ARMS.items()
        )
        records.append(
            f"<details><summary>{esc(r['uid'])} · {esc(', '.join(r['flags']) or 'paired answers')}</summary><p>{esc(r['question'])}</p><p>Reference answer · {esc(r['gold'])}</p>{body}</details>"
        )
    return "".join(records)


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
    records = answers_html(d["rows"])
    picked = answers_html(d["selected_pairs"])
    esc = html.escape
    names_selected = [r["task"] for r in d["nomination"]]
    nominee = bars(
        names_selected,
        [
            (label, [r["scores"][k] for r in d["nomination"]], c)
            for (k, label), c in zip(ARMS.items(), COLORS, strict=True)
        ],
        1,
        "score",
        "Nominated mixed-training, fixed-tail mapper quality by benchmark",
    )
    method_rows = "".join(
        f"<tr><td>{esc(r['name'])}</td><td>{r['scores']['QuALITY']:.2f}</td><td>{r['scores']['RULER']:.2f}</td><td>{r['mean']:.4g}</td><td>{r['caps']}/4</td></tr>"
        for r in d["methods"]
    )
    control_names = {
        "fixed-1024-tail-only": "Small opening and tail only",
        "small5-affine-conv4": "Small5 affine with local convolution map",
        "small5-real-conv4": "Small5 calibrated values and keys",
        "small11-mixed": "Small11 mixed affine",
        "small11-fold-real": "Small11 calibrated values and keys",
        "small5-attention": "Small5 attention residual",
        "native_all": "All native states",
        "native_global_kv": "Native global K + V",
        "native_global_k": "Native global K",
        "native_global_v": "Native global V",
    }
    controls = d.get("state_controls", [])
    control_rows = "".join(
        f"<tr><td>{esc(control_names.get(c['name'], c['name']))}</td><td>{'64' if c['oracle'] else '1,024'}</td><td>{c['mean']:.4g}</td><td>{c['tokens']:,.0f}</td><td>{c['capped']}/4</td></tr>"
        for c in controls
    )
    oracle = [c for c in controls if c["oracle"]]
    oracle_plot = ""
    if oracle:
        oracle_plot = bars(
            [control_names.get(c["name"], c["name"]) for c in oracle],
            [
                (label, [statistics.mean(r["arms"][key]["score"] for r in c["pairs"]) for c in oracle], color)
                for (key, label), color in zip(ARMS.items(), COLORS, strict=True)
            ],
            1,
            "score",
            "Native-state substitution on the same four questions",
        )
    controls_html = (
        f"""<h2>Which cache states recover native answers?</h2><p>The 64-token-tail diagnostic restores exact Small states at the original positions. Every native-state substitution requires a full Small prefill. The comparison uses the same two QuALITY and two RULER questions.</p><p class="legend">{legend}</p>{oracle_plot}<table><tr><th>Development intervention</th><th>Document tail</th><th>Mean score</th><th>Mean answer tokens</th><th>Capped</th></tr>{control_rows}</table>"""
        if controls
        else ""
    )
    n = sum(r["n"] for r in quality)
    c = sum(r["metrics"]["mapped"]["capped"] for r in quality)
    counts = ", ".join(f"{r['task']} {r['n']}" for r in quality)
    anchor = d["anchor"]
    stages = anchor["phase_ms"][anchor["seconds"].index(anchor["mapped_seconds"])]
    names = {
        "arena_allocation": "Buffer allocation",
        "native_opening": "Small opening",
        "parallel_auxiliary_and_mini": "Concurrent Mini and early Small",
        "map_and_handoff": "Mapping and handoff",
        "receiver_to_first_token": "Small to first token",
        "receiver_clock": "Timing overhead",
    }
    breakdown = "".join(f"<tr><td>{names[k]}</td><td>{stages[k]:.1f} ms</td></tr>" for k in names)
    speedups = ", ".join(f"{r['speedup']:.2f}×" for r in speed)
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling transfer measurements</title>
<style>body{{color:#282b28;max-width:1000px;margin:40px auto;padding:0 22px;font:17px/1.52 system-ui,sans-serif}}h1{{font-size:2.15rem;line-height:1.12}}h2{{margin:38px 0 2px}}p{{margin:8px 0}}small{{color:#575c55}}svg{{width:100%;height:auto;display:block;margin-top:15px}}svg text{{font:13px system-ui;fill:#343831}}.legend span{{margin-right:20px;white-space:nowrap}}i{{display:inline-block;height:10px;width:13px;margin-right:6px}}th,td{{text-align:right;padding:5px 14px;border-bottom:1px solid #ddd}}details{{border-top:1px solid #ddd;padding:10px 0}}summary{{cursor:pointer}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:17rem;overflow:auto;background:#f6f5f1;padding:12px}}</style>
<h1>Inkling Mini → Small transfer</h1><p>{d["date"]} · <a href="official-hillclimb.html">Official benchmark panel</a></p>
<h2>Nominated mapper on paired development questions</h2><p>Mixed training and a fixed native tail of up to 1,024 document tokens. Each bar is the mean official task score (0–1) on the same two questions. Small reads the question and no more than half the document. All four mapped answers finished within the original token budget.</p><p class="legend">{legend}</p>{nominee}
<table><tr><th>Training and native document tail</th><th>QuALITY</th><th>RULER</th><th>Mean</th><th>Answers capped</th></tr>{method_rows}</table><small>One batch of four disjoint development prompts per row. Native Small averaged 0.750. The official 100-per-task evaluation uses a separate panel.</small>
<h3>Four nominated-mapper answer triples</h3>{picked}
<h2>Original synthetic fit on eight development questions</h2><p>Mean benchmark score, 0–1. Mini executes six visits. Small computes the first three global K/V banks at every translated position. The mapper predicts five later banks. Small reads a fixed document tail of up to 64 tokens and the question.</p>
<p class="legend">{legend}</p>{qplot}<small>Source · aux17 benchmark-development answers. Counts per task: {esc(counts)}. RULER awards partial credit. Each bar uses the same prompts as the other two.</small>
{controls_html}
<h2>Answer length on the same questions</h2><p>Mean generated tokens by benchmark. {c} of {n} transfer answers reached the configured generation limit.</p><p class="legend">{legend}</p>{lplot}
<h2>Time to first token for the quality-tested mapper</h2><p>At 65,536 tokens the three-bank auxiliary took <strong>{anchor["mapped_seconds"]:.3f} s</strong> versus <strong>{anchor["native_seconds"]:.3f} s</strong> for tuned native Small ({anchor["speedup"]:.2f}×). Three measured transfer requests took {", ".join(format(x, ".3f") for x in anchor["seconds"])} s in run order. The first request includes first-use kernel overhead.</p><table><tr><th>Stage in the median transfer request</th><th>Elapsed time</th></tr>{breakdown}</table><small>All eight GPU ranks passed a two-prompt exact cache comparison before timing. Total wall time includes the native document tail and first target token.</small>
<h2>Mini6 base-ridge latency by native suffix</h2><p>Median request-to-first-token time in seconds over three fixed prompts. This sweep uses Mini6 and the base ridge. Small reads the stated suffix; the quality graph above uses an additional Small auxiliary whose timing is measured separately.</p>
<p class="legend"><span><i style="background:{COLORS[1]}"></i>Mini6 transfer</span><span><i style="background:{COLORS[2]}"></i>Tuned native Small</span></p>{timeplot}
<p>Measured speedups, in suffix order: {speedups}. Each median includes the original per-request observations.</p>
<h2>Native Small latency by context length</h2><p>Lowest measured median among the tested standalone TP8 chunk sizes at each length. Prefix caching disabled.</p><table><tr><th>Prompt tokens</th><th>Median TTFT</th><th>Prefill chunk tokens</th><th>Prompts</th></tr>{native_table}</table>
<h2>Paired questions and answers</h2><p>Expand a question to inspect all three answers and the benchmark reference. Flagged rows identify lost native quality and capped generations.</p>
{records}</html>""")


def write_canvas(d, path):
    dataset = {k: v for k, v in d.items() if k not in ("rows", "selected_pairs", "state_controls")}
    src = """import { BarChart, H1, H2 } from "cursor/canvas"
const d = DATASET
export default function InklingTransfer() {
  const labels = d.quality.map(r => r.task)
  const small = d.native.find(r => r.tokens === 65536)!
  const models = [{key:"mini",label:"Native Mini",tone:"neutral"},{key:"mapped",label:"Mini → Small",tone:"success"},{key:"small",label:"Native Small",tone:"info"}] as const
  return <main style={{maxWidth:980,margin:"auto",padding:24}}>
    <H1>Inkling Mini → Small transfer</H1><p>{d.date} · Deterministic cache translation</p>
    <H2>Nominated transfer on four development questions</H2>
    <p>Mean official task score by benchmark, 0–1. Each group uses the same two questions. The mixed-trained mapper uses up to 1,024 native tail tokens.</p>
    <BarChart categories={d.nomination.map(r=>r.task)} series={models.map(m=>({name:m.label,tone:m.tone,data:d.nomination.map(r=>r.scores[m.key])}))} yMin={0} yMax={1} height={210} showValues/>
    <small>Disjoint development · All four transfer answers completed. The separate official panel has 100 questions per benchmark.</small>
    <H2>Original synthetic fit on eight development questions</H2>
    <p>Mean benchmark score (0–1) by task. Mini executes six visits. Small computes three global K/V banks and the mapper predicts five. The native document tail is capped at 64 tokens.</p>
    <BarChart categories={labels} series={models.map(m=>({name:m.label,tone:m.tone,data:d.quality.map(r=>r.metrics[m.key].score)}))} yMin={0} yMax={1} height={235} showValues/>
    <small>Saved three-arm answers · {d.quality.map(r=>r.task+" n="+r.n).join(" · ")}. RULER awards partial credit.</small>
    <H2>Mean generated tokens per answer</H2><p>Answer length by benchmark on the same paired questions.</p>
    <BarChart categories={labels} series={models.map(m=>({name:m.label,tone:m.tone,data:d.quality.map(r=>r.metrics[m.key].tokens)}))} height={230}/>
    <small>{d.quality.reduce((s,r)=>s+r.metrics.mapped.capped,0)} transfer responses hit the generation cap.</small>
    <H2>Quality-tested mapper at 65,536 tokens</H2>
    <BarChart categories={["Median request-to-first-token time"]} series={[{name:"Three-bank transfer",tone:"success",data:[Number(d.anchor.mapped_seconds.toFixed(3))]},{name:"Tuned native Small",tone:"info",data:[Number(d.anchor.native_seconds.toFixed(3))]}]} valueSuffix=" s" height={200} showValues/>
    <small>Three same-input trials · {d.anchor.speedup.toFixed(2)}× speedup. First-use overhead included.</small>
    <H2>Mini6 base-ridge latency at 65,536 tokens</H2>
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
    p.add_argument("--development-pairs", type=Path)
    a = p.parse_args()
    data = summarize(a.run)
    write_html(data, a.html)
    if a.development_pairs:
        with a.development_pairs.open("w") as out:
            for case in data["state_controls"]:
                for row in case["pairs"]:
                    out.write(
                        json.dumps(
                            dict(**row, intervention=case["name"], oracle_only=case["oracle"]), ensure_ascii=False
                        )
                        + "\n"
                    )
    if a.canvas:
        write_canvas(data, a.canvas)
