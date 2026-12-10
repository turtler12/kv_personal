"""Measured dev12 quality versus unique native Small context access; no GPU calls."""

import argparse
import base64
import hashlib
import html
import json
import shutil
from pathlib import Path
from statistics import mean

from kvt_vllm.inkling_transfer import digest

MODES = ("quarter", "half", "three-quarters", "all-native")
LABELS = {
    "quarter": "Quarter blocks",
    "half": "Half blocks",
    "three-quarters": "Three-quarter blocks",
    "all-native": "All independent blocks",
    "mini": "Native Mini",
    "small": "Native Small",
}
BENCHES = {"quality_chat@off": "QuALITY", "ruler@off": "RULER", "longbench2_chat@off": "LongBench v2"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def access(job, recipe):
    """Count original positions, not token-value deduplication or repeated work."""
    b = job["boundary"]
    n, h, total = job["prefix_length"], b["native_head_tokens"], len(b["input_ids"])
    lo, hi = b["mapped_token_slice"]
    assert 0 <= lo < hi <= total and 0 < h < n <= total
    assert recipe["block_tokens"] == 1024 and recipe["preceding_overlap"] == 128
    assert recipe["right_aligned"] and recipe["original_positions"] and not recipe["selector"]
    seen = set(range(h)) | set(range(n, total))
    replaced = set(range(h))
    work, calls = total - n, 0
    for i, end in enumerate(range(n, h, -recipe["block_tokens"])):
        start = max(h, end - recipe["block_tokens"])
        overlap = max(h, start - recipe["preceding_overlap"])
        if i % recipe["modulus"] in recipe["kept_residues"] or i == 0:
            seen.update(range(overlap, end))
            replaced.update(range(start, end))
            work += h + end - overlap
            calls += 1
    context_seen = sum(lo <= position < hi for position in seen)
    native_rows = sum(lo <= position < hi for position in replaced | set(range(n, total)))
    return dict(
        context_tokens=hi - lo,
        unique_context_tokens=context_seen,
        context_fraction=context_seen / (hi - lo),
        native_global_context_rows=native_rows,
        unique_prompt_tokens=len(seen),
        prompt_tokens=total,
        unique_prompt_fraction=len(seen) / total,
        native_input_tokens_with_repeats=work,
        repeated_prompt_tokens=work - len(seen),
        native_block_calls=calls,
        native_suffix_tokens=total - n,
        context_slice=[lo, hi],
        prefix_length=n,
        native_head_tokens=h,
    )


def build(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    sources = out / "sources"
    sources.mkdir(exist_ok=True)
    answers = out / "answers"
    answers.mkdir(exist_ok=True)
    plan = read(a.inputs / "tail1024-plan.json")
    assert plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    jobs = {j["uid"]: j for j in plan["items"]}
    assert len(jobs) == 12
    pins = []
    data = []
    control = None
    for mode in MODES:
        name = "blocks-" + mode
        source = a.inputs / "answers" / name / "answer-data" / name / "paired.jsonl"
        index = read(source.parent / "index.json")
        assert sha(source) == index["paired_sha256"] and index["n"] == 12
        summary = a.inputs / "fixed-context-layouts/fixed-block/run" / name / "summary.json"
        assert sha(summary) == index["summary_sha256"]
        source_plan = read(summary.parent / "plan.json")
        assert source_plan == plan
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        assert len(rows) == 12 and {r["uid"] for r in rows} == set(jobs)
        recipe_path = sources / (name + "-variant.json")
        recipe = read(recipe_path)["recipe"]
        assert recipe["mode"] == mode
        assert all(r["answers"]["mapped"]["variant_sha256"] == sha(recipe_path) for r in rows)
        native = {r["uid"]: {k: r["answers"][k] for k in ("mini", "small")} for r in rows}
        if control is None:
            control = native
        else:
            assert control == native
        copied = sources / (name + "-paired.jsonl")
        shutil.copyfile(source, copied)
        pins.append(
            dict(
                mode=mode,
                original=str(source),
                paired_sha256=sha(source),
                summary_sha256=sha(summary),
                variant_sha256=sha(recipe_path),
                recipe=recipe,
            )
        )
        text = [
            '<!doctype html><meta charset="utf-8"><title>' + LABELS[mode] + " — paired answers</title>",
            "<style>body{max-width:1100px;margin:40px auto;font:16px system-ui;color:#202020}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{border-top:1px solid #ddd;padding:12px}h3{margin-bottom:4px}</style>",
            '<a href="../index.html">Back to quality report</a><h1>'
            + LABELS[mode]
            + "</h1><p>All 12 actual paired answers. Original question and output budget are unchanged.</p>",
        ]
        for row in rows:
            uid = row["uid"]
            job = jobs[uid]
            assert (
                row["input_ids_sha256"] == job["boundary"]["input_ids_sha256"]
                and row["generation"] == job["generation"]
            )
            assert digest(job["boundary"]["input_ids"]) == row["input_ids_sha256"]
            counts = access(job, recipe)
            item = dict(
                uid=uid,
                benchmark=row["benchmark"],
                mode=mode,
                original_input_ids_sha256=row["input_ids_sha256"],
                generation=job["generation"],
                **counts,
                answers={},
            )
            text.append(
                '<details id="'
                + html.escape(uid)
                + '"><summary>'
                + html.escape(uid)
                + " — "
                + html.escape(row["question"])
                + "</summary>"
            )
            text.append(
                "<p>Gold: "
                + html.escape(str(row["gold"]))
                + "</p><details><summary>Original context</summary><pre>"
                + html.escape(row["context"])
                + "</pre></details>"
            )
            for arm in ("mini", "small", "mapped"):
                ans = row["answers"][arm]
                response = ans["response"]
                length = response["gen_tokens"]
                assert length == len(response["raw_output_ids"])
                capped = response["finish"] == "length"
                item["answers"][arm] = dict(score=ans["score"], tokens=length, capped=capped)
                label = LABELS.get(arm, LABELS[mode])
                text.append(
                    "<h3>"
                    + label
                    + f" — score {ans['score']:g}, {length:,} generated tokens"
                    + (" · capped" if capped else "")
                    + "</h3><pre>"
                    + html.escape(response.get("raw_output_text") or response.get("text", ""))
                    + "</pre>"
                )
            text.append("</details>")
            data.append(item)
        (answers / (name + ".html")).write_text("\n".join(text))
    assert all(sum(r["benchmark"] == b and r["mode"] == "quarter" for r in data) == 4 for b in BENCHES)
    cells = []
    for benchmark in [None, *BENCHES]:
        for mode in MODES:
            rows = [r for r in data if r["mode"] == mode and (benchmark is None or r["benchmark"] == benchmark)]
            cells.append(
                dict(
                    benchmark=benchmark or "all",
                    mode=mode,
                    n=len(rows),
                    x=mean(r["context_fraction"] for r in rows),
                    xmin=min(r["context_fraction"] for r in rows),
                    xmax=max(r["context_fraction"] for r in rows),
                    score=mean(r["answers"]["mapped"]["score"] for r in rows),
                    mini=mean(r["answers"]["mini"]["score"] for r in rows),
                    small=mean(r["answers"]["small"]["score"] for r in rows),
                    generated_tokens=mean(r["answers"]["mapped"]["tokens"] for r in rows),
                    caps=sum(r["answers"]["mapped"]["capped"] for r in rows),
                    native_lengths={arm: mean(r["answers"][arm]["tokens"] for r in rows) for arm in ("mini", "small")},
                    native_caps={arm: sum(r["answers"][arm]["capped"] for r in rows) for arm in ("mini", "small")},
                )
            )
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axs = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
    for ax, benchmark in zip(axs, [None, *BENCHES], strict=True):
        selected = [c for c in cells if c["benchmark"] == (benchmark or "all")]
        ax.plot(
            [c["x"] * 100 for c in selected],
            [c["score"] for c in selected],
            color="#15577d",
            marker="o",
            lw=2,
            label="Independent block route",
        )
        for i, c in enumerate(selected):
            ax.annotate(
                f"{c['score']:.2f}\n{['¼', '½', '¾', 'all'][i]}",
                (c["x"] * 100, c["score"]),
                xytext=(0, -35 if i == 3 else 10),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
        ax.axhline(selected[0]["small"], color="#202020", lw=2, label="Continuous native Small")
        ax.axhline(selected[0]["mini"], color="#8b999f", ls="--", lw=2, label="Continuous native Mini (same mean)")
        ax.set(
            title=(BENCHES[benchmark] + " · n=4") if benchmark else "All benchmarks · n=12",
            xlim=(20, 104),
            ylim=(0, 1.13),
            xlabel="Unique context seen by Small (%)",
        )
        ax.grid(axis="y", color="#e8e6e2")
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    axs[0].set_ylabel("Mean official task score (0–1)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.79, bottom=0.18, wspace=0.15)
    fig.text(
        0.05,
        0.025,
        "Actual paired development answers · four questions per benchmark · 2048-token caps · x is the per-question mean including native document tail and overlap",
        fontsize=10,
        color="#666",
    )
    png = out / "quality-vs-native-context.png"
    fig.savefig(png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    page = [
        '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Quality versus native Small context access</title><style>body{font:16px system-ui;color:#242424;background:#fff;max-width:1450px;margin:40px auto;padding:0 24px}h1{font-size:30px}h2{font-size:22px;margin-top:38px}.note{color:#626262;max-width:1100px;line-height:1.6}img{width:100%}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #e3e1dc}th:first-child,td:first-child{text-align:left}a{color:#15577d}summary{cursor:pointer;padding:10px 0}code{font-size:12px;overflow-wrap:anywhere}.scroll{overflow:auto}</style></head><body>',
        '<h1>Quality versus context read natively by Small</h1><p class="note">12 paired development questions: four QuALITY, four RULER and four LongBench v2. Every point is measured from full-budget answers; these small, repeatedly inspected samples are diagnostics, not an untouched test set. No latency is inferred.</p>',
        '<img alt="Measured quality versus unique native context fraction, overall and by benchmark" src="data:image/png;base64,'
        + base64.b64encode(png.read_bytes()).decode()
        + '">',
        '<h2>What the horizontal axis counts</h2><p class="note">The union of original <strong>context-token positions</strong> presented to any native Small block or its final native suffix, divided by the frozen context slice length. A token repeated as overlap counts once; identical token values at different positions count separately. Points show the arithmetic mean of these fractions across questions. The labels ¼, ½ and ¾ describe fixed right-aligned block selection, not the final fraction: the 1024-token native document tail and preceding 128-token overlaps also count. The question/template suffix is processed by Small but excluded from this context-only denominator. Mini still processes the entire context for the transfer routes; positions not read directly by Small are represented by mapped Mini caches. The offline harness captured all blocks once to construct every cohort, then discarded unused block results. Thus the x-axis measures native information retained by each route, not the total capture calls performed for the whole experiment.</p>',
        '<h2>Why all independent blocks differs from native Small</h2><p class="note">Each selected 1024-token block runs separately with the repeated 12-token opening and up to 128 preceding tokens. It cannot attend to the entire earlier document during that prefill. Its global K/V rows are placed back at original context positions, and terminal-block local/convolution states seed the receiver. Small then processes the deterministic suffix and answers. Continuous native Small instead computes every layer with its full causal history. Original-position placement does not reconstruct that missing cross-block computation or its position-dependent effects. “All blocks” therefore reads all text but is a distinct context-processing algorithm. Mini supplies mapped global K/V only in skipped gaps of the transfer cohorts; all-blocks is a native-block diagnostic, not a transfer result.</p>',
        '<h2>Per-benchmark scores, lengths and caps</h2><p class="note">Answer length includes reasoning and template tokens. A cap means generation stopped at the original 2048-token limit; scores use the unchanged benchmark scorer. Each row has n=4.</p><div class="scroll"><table><tr><th>Benchmark / route</th><th>Context seen</th><th>Mini score</th><th>Small score</th><th>Route score</th><th>Mean tokens: Mini / Small / route</th><th>Caps: Mini / Small / route</th></tr>',
    ]
    for c in cells:
        if c["benchmark"] == "all":
            continue
        page.append(
            "<tr><td>"
            + BENCHES[c["benchmark"]]
            + " / "
            + LABELS[c["mode"]]
            + f"</td><td title='Per-item range {c['xmin']:.1%}–{c['xmax']:.1%}'>{c['x']:.1%}</td><td>{c['mini']:.3f}</td><td>{c['small']:.3f}</td><td>{c['score']:.3f}</td><td>{c['native_lengths']['mini']:.0f} / {c['native_lengths']['small']:.0f} / {c['generated_tokens']:.0f}</td><td>{c['native_caps']['mini']} / {c['native_caps']['small']} / {c['caps']} of 4</td></tr>"
        )
    page.append("</table></div><h2>All paired answers</h2><ul>")
    for mode in MODES:
        name = "blocks-" + mode
        page.append(
            f'<li><a href="answers/{name}.html">{LABELS[mode]}: 12 questions with Mini, Small and route outputs</a> · <a href="sources/{name}-paired.jsonl">raw paired JSONL</a></li>'
        )
    page.append(
        '</ul><details><summary>Unique access versus repeated processing: every question</summary><div class="scroll"><table><tr><th>Question / route</th><th>Unique context</th><th>Native global rows</th><th>Unique full prompt</th><th>Input tokens including repeats</th><th>Repeated positions</th><th>Block calls</th></tr>'
    )
    for r in data:
        page.append(
            "<tr><td>"
            + html.escape(r["uid"])
            + " / "
            + LABELS[r["mode"]]
            + f"</td><td>{r['unique_context_tokens']:,}/{r['context_tokens']:,}</td><td>{r['native_global_context_rows']:,}</td><td>{r['unique_prompt_tokens']:,}/{r['prompt_tokens']:,}</td><td>{r['native_input_tokens_with_repeats']:,}</td><td>{r['repeated_prompt_tokens']:,}</td><td>{r['native_block_calls']}</td></tr>"
        )
    page.append(
        '</table></div><p class="note">Work counts cover the route-required native calls, including repeated openings/overlap and native suffix; they exclude output decoding. The development harness captured all blocks once to construct all cohorts, so these are derived route work counts, not measured harness execution time.</p></details>'
    )
    report = dict(
        plan_sha256=plan["plan_sha256"],
        plan_file_sha256=sha(a.inputs / "tail1024-plan.json"),
        source_pins=pins,
        rows=data,
        cells=cells,
        report_code_sha256=sha(Path(__file__)),
        x_definition="mean per-item union of native context positions / original context slice length",
    )
    (out / "data.json").write_text(json.dumps(report, indent=2) + "\n")
    page.append(
        '<p class="note">Sources: frozen dev12 plan '
        + plan["plan_sha256"]
        + ' · <a href="data.json">derived metrics and SHA-256 provenance</a> · <a href="quality-vs-native-context.png">standalone PNG</a>. Calibrated quarter is omitted because it has no completed paired answers at report generation.</p></body></html>'
    )
    (out / "index.html").write_text("\n".join(page))
    print(json.dumps(cells, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    build(p.parse_args())
