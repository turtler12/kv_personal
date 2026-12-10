"""Render one local entry point for the paired quality, latency, and answer evidence."""

import argparse
import html
import json
import os
from base64 import b64encode
from pathlib import Path
from statistics import mean

from scripts.inkling_official_inventory import TASKS, read, sha


def answer_retention(path, complete_tasks):
    """Count exact-score outcomes within each native correctness stratum."""
    strata = ((1, 1), (0, 1), (1, 0), (0, 0))  # Mini, Small
    groups = {}
    counts = {}
    with path.open() as answers:
        for line in answers:
            row = json.loads(line)
            task = row["dataset"]
            if task not in complete_tasks or task in {"ruler@off", "locomo@off", "mrcr@off"}:
                continue
            mini, receiver, mapped = [row["answers"][arm]["score"] for arm in ("small", "big", "mapped")]
            if not all(s in (0, 1) for s in (mini, receiver, mapped)):
                raise ValueError(f"{task} has partial credit")
            cells = groups.setdefault(task, {s: [0, 0] for s in strata})
            cell = cells[mini, receiver]
            cell[0] += int(mapped)
            cell[1] += 1
            counts[task] = counts.get(task, 0) + 1
    if any(n != 100 for n in counts.values()):
        raise ValueError("incomplete retention panel")
    return groups


def retention_table(rows):
    table = []
    for task, label in TASKS.items():
        if task in rows:
            counts = "".join(
                f"<td>{wins}/{total}</td>" if total else "<td>—</td>" for wins, total in rows[task].values()
            )
            table.append(f"<tr><th scope='row'>{html.escape(label)}</th>{counts}</tr>")
    head = "".join(
        f"<th scope='col'>{label}</th>"
        for label in ("Benchmark", "Both correct", "Only Small correct", "Only Mini correct", "Neither correct")
    )
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(table)}</tbody></table></div>"


def paired_changes(previous, current):
    def load_answers(cell):
        path = Path(cell["answers"])
        assert sha(path) == read(path.parent / "index.json")["paired_sha256"]
        return {r["uid"]: r for r in (json.loads(line) for line in path.read_text().splitlines())}

    before, after = load_answers(previous), load_answers(current)
    assert before.keys() == after.keys() and len(before) == 12
    gains = losses = 0
    for uid, a in before.items():
        b = after[uid]
        assert a["input_ids_sha256"] == b["input_ids_sha256"] and a["generation"] == b["generation"]
        for name in ("mini", "small"):
            assert a["answers"][name]["response"]["raw_output_ids"] == b["answers"][name]["response"]["raw_output_ids"]
        old = a["answers"]["mapped"]["score"]
        new = b["answers"]["mapped"]["score"]
        gains += new > old
        losses += new < old
    return gains, losses


def build(repo, results):
    figures = repo / "docs/inkling/figures"
    official = results / "hillclimb-official/candidates"
    root = repo / "reports/inkling/hillclimb"
    root.mkdir(parents=True, exist_ok=True)

    def url(p):
        assert p.is_file(), p
        return html.escape(os.path.relpath(p, root), quote=True)

    def link(p, label):
        return f'<a href="{url(p)}">{html.escape(label)}</a>'

    j = read(figures / "official-hillclimb-current.json")
    proof = read(official / "aux17-mixed-tail1024/publication-verified.json")
    assert (
        j["source_sha256"] == proof["paired_sha256"]
        and j["rows"] == proof["actual_questions"]
        and proof["readback_verified"]
    )
    c = read(figures / "compact-value-quality100.json")
    assert (
        c["actual_questions"] == 100
        and c["paired_sha256"] == read(official / "compact-value-quality100/publication-verified.json")["paired_sha256"]
    )
    panels = [x for x in j["benchmarks"].values() if x["n"] == 100]
    scores = {k: 100 * mean(x["arms"][k]["mean"] for x in panels) for k in ("small", "mapped", "big")}
    paired_retention = answer_retention(
        official / "aux17-mixed-tail1024/paired.jsonl", {k for k, v in j["benchmarks"].items() if v["n"] == 100}
    )
    f = read(figures / "quality-speed-frontier.json")["rows"]
    # The timing comparison is identified by the actual numerical implementation
    # and rollout, independently of how many completed panels have been published.
    s = next(r for r in f if r["name"] == "Small-assisted transfer (17 layers)" and r["tokens"] == 65536)
    q = next(r for r in f if r["name"] == "Distilled Mini with fixed compression" and r["tokens"] == 65536)
    nomination = read(official / "compact-value-quality100/nomination.json")
    genuine = sorted(
        (r for r in f if r["checkpoint"] == nomination["weights_index_sha256"] and r["quality_n"] == 100),
        key=lambda r: r["tokens"],
    )
    genuine_text = ""
    if genuine:

        def token_label(n):
            return f"{n // 1024}K" if n % 1024 == 0 else f"{n:,} tokens"

        measured = ", ".join(f"{r['speedup']:.2f}× at {token_label(r['tokens'])} (n={r['n']})" for r in genuine)
        genuine_text = f"<p>The genuine Mini V-only route measured <b>{measured}</b> over native Small. The same cache recipe scored <b>{genuine[0]['quality']['mapped']:.0%}</b> on QuALITY100 versus <b>{genuine[0]['quality']['small']:.0%}</b> for native Small. Quality was evaluated on the benchmark's original prompts.</p>"
    candidates = read(figures / "fixed-grid-development.json")
    dev_labels = {
        "blocks-quarter": "Every fourth Small block, original gap mapper",
        "blocks-quarter-calibrated": "Every fourth Small block, gap K/V calibrated on fixed native observations",
        "blocks-half-calibrated": "Every other Small block, gap K/V calibrated on fixed native observations",
        "blocks-quarter-matched-readout": "Same Small blocks, calibrated Mini K/V in the gaps",
        "mini-key-geometry-joint": "Mini only, calibrated keys with previous values",
        "mini-matched-readout-values": "Mini only, calibrated keys with refitted values",
        "anchor-refresh-matched": "Refitted Mini K/V with learned fixed Small anchor gains",
        "grid-genuine-uniform": "Genuine Mini, refitted compact value correction",
    }
    dev_table = []
    for name, label in dev_labels.items():
        if name in candidates:
            cdev = candidates[name]
            assert cdev["n"] == 12
            tasks = [
                cdev["by_task"][key]["candidate"] for key in ("quality_chat@off", "ruler@off", "longbench2_chat@off")
            ]
            macro = mean(x["score"] for x in tasks)
            row = "".join(f"<td>{x['score']:.1%}</td>" for x in tasks)
            dev_table.append(
                f"<tr><th scope='row'>{link(Path(cdev['answers']), label)}</th>{row}<td>{macro:.1%}</td><td>{mean(x['output_tokens'] for x in tasks):.0f}</td><td>{sum(x['capped'] for x in tasks)}/12</td></tr>"
            )
    learned = ""
    if len(dev_table) > 1:
        head = "".join(
            f"<th scope='col'>{x}</th>"
            for x in ("Cache construction", "QuALITY", "RULER", "LongBench v2", "Mean", "Mean output tokens", "At cap")
        )
        learned = f"<p>These variants generated answers for the same 12 development questions, four per task, with the original output budgets. Native Mini and native Small each scored 83.3%.</p><div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(dev_table)}</tbody></table></div>"
    compare = [
        (
            "blocks-quarter",
            "blocks-quarter-matched-readout",
            "Changing only the Mini gap K/V between identical Small blocks",
        ),
        (
            "mini-key-geometry-joint",
            "mini-matched-readout-values",
            "Refitting the values under the same calibrated keys",
        ),
        (
            "mini-matched-readout-values",
            "anchor-refresh-matched",
            "Adding learned Small anchor updates to the original-position Mini map",
        ),
        (
            "grid-query-true",
            "grid-genuine-uniform",
            "Refitting compact values with the original compact keys and token access",
        ),
    ]
    for before, after, label in compare:
        if before in candidates and after in candidates:
            gained, lost = paired_changes(candidates[before], candidates[after])
            learned += f"<p>{label} improved {gained} question scores and lowered {lost}. The other {12 - gained - lost} scores were identical.</p>"
    clocks = (
        link(figures / "quality-speed-frontier.html", "Matched quality and timing")
        + " · "
        + link(repo / "docs/INKLING_64K_BOTTLENECKS.md", "64K time breakdown")
    )
    measured_long = figures / "compact-long-speed.html"
    if measured_long.is_file():
        clocks += " · " + link(measured_long, "Measured long-context and genuine Mini timing")
    for fixed in sorted(figures.glob("fixed-block*speed.html")):
        clocks += " · " + link(fixed, "Fixed-block timing")

    def section(title, img, links):
        image = b64encode(img.read_bytes()).decode("ascii")
        return f'<section><h2>{html.escape(title)}</h2><img src="data:image/png;base64,{image}" alt="{html.escape(title)}"><p class="links">{links}</p></section>'

    long_figure = ""
    if measured_long.is_file() and measured_long.with_suffix(".png").is_file():
        long_figure = section(
            "Measured time by context length",
            measured_long.with_suffix(".png"),
            link(measured_long, "Native controls, prompt lengths and timing components"),
        )

    accuracy_links = " · ".join(
        [
            link(figures / "official-hillclimb-current.html", "Scores and paired intervals"),
            link(
                figures / "official-hillclimb-by-context.html",
                "Quality, output length and generation caps by context length",
            ),
            link(official / "aux17-mixed-tail1024/answers.html", "Questions, answers and flags"),
        ]
    )
    model_links = " · ".join(
        [
            link(figures / "global-keys-calibration.html", "Global key errors by layer"),
            link(figures / "global-values-calibration.html", "Global value errors by layer"),
            link(figures / "fixed-grid-development.html", "Development comparisons"),
            link(repo / "docs/inkling/OVERNIGHT_HILLCLIMB.md", "Training and validation notes"),
        ]
    )
    if (root / "RESULTS.md").is_file():
        accuracy_links += " · " + link(root / "RESULTS.md", "Session results and interpretation")
    compact_links = (
        link(figures / "compact-value-quality100.html", "Compact QuALITY results")
        + " · "
        + link(official / "compact-value-quality100/answers.html", "All 100 answer triples")
    )
    if (official / "compact-value-quality100/paired-vs-17-layer.json").is_file():
        compact_links += " · " + link(
            official / "compact-value-quality100/paired-vs-17-layer.json", "Paired comparison with the 17-layer route"
        )
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling Mini → Small · transfer results</title><style>
*{{box-sizing:border-box}}body{{max-width:1220px;margin:0 auto;padding:32px clamp(16px,4vw,52px);color:#202e36;font:16px/1.5 system-ui,Arial,sans-serif;background:#fff}}
h1,h2{{line-height:1.15}}h1{{font:600 clamp(32px,4vw,52px)/1.1 Georgia,serif;margin:8px 0}}h2{{font-size:24px;margin:0 0 10px}}section{{border-top:1px solid #d7dfe2;margin-top:24px;padding-top:22px}}p{{max-width:91ch;margin:10px 0}}img{{width:100%;height:auto;display:block}}a{{color:#15577e;text-underline-offset:3px}}.links{{max-width:none;font-size:15px}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid #d7dfe2;padding:5px 12px;text-align:right}}th:first-child{{text-align:left}}
</style><main><header><h1>Inkling Mini → Small</h1><p><strong>{j["rows"]:,} of {j["requested_rows"]:,}</strong> paired official questions published for the 17-layer Small-assisted mapper. Across the {len(panels)} completed 100-question benchmarks, mean scores are <b>{scores["small"]:.1f} Mini</b>, <b>{scores["mapped"]:.1f} transfer</b> and <b>{scores["big"]:.1f} Small</b> on a 0–100 scale. Each benchmark has equal weight.</p>
<p>At 65,536 tokens the 17-layer route took <b>{s["transfer"]:.3f} s</b> to the first Small token, versus <b>{s["native"]:.3f} s</b> for tuned native Small. A separate compressed route using distilled Mini features achieved <b>{q["speedup"]:.2f}×</b> at this length, with <b>{q["quality"]["mapped"]:.1%}</b> quality against <b>{q["quality"]["small"]:.1%}</b> for Small on its 12 development questions.</p>{genuine_text}</header>
{section("Official benchmark quality", figures / "official-hillclimb-current.png", accuracy_links)}
<section><h2>Which answers did transfer retain?</h2><p>Each entry is the number of correct 17-layer transfer answers out of the questions in that column. “Only Small correct” shows how often transfer preserved a native Small success on a question Mini missed. The columns use native model scores on each identical prompt. Only completed benchmarks scored as correct or incorrect enter this table.</p>{retention_table(paired_retention)}</section>
{section("Quality and time to first token", figures / "quality-speed-frontier.png", clocks)}
{long_figure}
<section><h2>Fixed context and cache training</h2><p>A fixed subset of right-aligned blocks is read by Small. Mini supplies the global keys and values for the other blocks. The native Small controls measure the quality cost of splitting a continuous document into independent blocks.</p>{learned}<p>In a separate test, Small read eight tokens out of each 64 and supplied K/V at those original positions. Simply substituting its keys raised attention readout error from 0.1648 to 0.1875. Substituting its values reduced the error to 0.1589. Learning how much to mix each key and value reduced it to 0.1523 across 32 calibration documents. These errors measure what native Small queries read from the cache.</p><p class="links">{link(repo / "reports/inkling/block-context-fraction/index.html", "Quality versus actual native context")} · {model_links}</p></section>
<section><h2>Compact value transfer</h2><p>On the same 100 QuALITY prompts, native Mini answered 86 correctly, the compact V-only transfer answered 57, and native Small answered 82.</p><p class="links">{compact_links}</p></section></main></html>"""
    target = root / "index.html"
    temp = target.with_suffix(".tmp")
    temp.write_text(body)
    temp.replace(target)
    print(f"{j['rows']} published, {len(panels)} complete panels, {sha(target)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    build(a.repo.resolve(), a.results.resolve())
