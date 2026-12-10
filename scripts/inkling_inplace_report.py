"""Join matched time-to-first-token measurements and an independently evaluated cache recipe."""

import argparse
import base64
import html
import io
import json
from pathlib import Path
from statistics import mean, median

from scripts.inkling_official_inventory import read, save, sha

QUALITY = "grid-v4-distilled-trained"
LABELS = {"quality_chat@off": "QuALITY", "ruler@off": "RULER", "longbench2_chat@off": "LongBench v2"}


def compile_results(root, native_root, dev):
    quality = read(dev)[QUALITY]
    source = root / "quality-reference/repl12-grid-v4-distilled-trained/grid-distilled-memory"
    proof = root / "gate-reference/distilled/grid-distilled-memory/mapping.json"
    assert sha(proof) == sha(source / "mapping.json")
    checkpoint = read(source / "variant.json")["recipe"]["train_weights_sha256"]
    answers = Path(quality["answers"])
    assert quality["source_sha256"] == sha(answers)
    rows = [json.loads(line) for line in answers.open()]
    assert len(rows) == 12 and all(
        r["answers"]["mapped"]["variant_sha256"] == sha(source / "variant.json") for r in rows
    )
    gates = {}
    for folder in ("gate", "true-gate"):
        report = read(root / folder / "summary.json")
        assert report["complete"]
        for row in report["rows"]:
            assert row["audit_only"] and len(row["proof"]["ranks"]) == 8
            audit = [r["audit"] for r in row["proof"]["ranks"]]
            assert sum(r["compared"] for r in audit) == 2304
            gates.setdefault(row["source"] + "-" + row["arm"], []).append(sum(r["equal"] for r in audit))
    assert gates["distilled-cpu"] == [2304, 2304]
    assert read(root / "gate/deployment.json")["weight_index_sha256"] == checkpoint
    cells = []
    for directory in sorted(root.iterdir()):
        length = directory.name.removeprefix("true-")
        if not length.isdigit() or not directory.is_dir():
            continue
        L = int(length)
        record = read(directory / "summary.json")
        assert record["complete"]
        deployment = read(directory / "deployment.json")
        if not directory.name.startswith("true-"):
            assert deployment["weight_index_sha256"] == checkpoint
        baselines = list(native_root.glob(f"native-floor-{L}-*"))
        for arm in sorted(set(r["arm"] for r in record["rows"])):
            group = [r for r in record["rows"] if r["arm"] == arm]
            assert all(r["original_tokens"] == L and not r["audit_only"] for r in group)
            keys = {(r["uid"], r["original_input_ids_sha256"]) for r in group}
            assert len(keys) == len(group)
            candidates = []
            for base in baselines:
                raw = [read(f) for f in base.glob("*.json") if len(f.stem) == 64]
                if (
                    len(raw) == len(keys)
                    and {(r["uid"], r["input_ids_sha256"]) for r in raw} == keys
                    and all(r["status"] == "ok" for r in raw)
                ):
                    candidates.append((median(r["call_seconds"] for r in raw), raw))
            if not candidates:
                raise ValueError(f"Missing matched unquantized Small baseline for {directory}")
            native_s, native_rows = min(candidates, key=lambda v: v[0])
            route = group[0]["source"] + "-" + arm
            t = median(r["ttft_ms"] for r in group) / 1000
            cells.append(
                dict(
                    route=route,
                    tokens=L,
                    n=len(group),
                    native_s=native_s,
                    transfer_s=t,
                    speedup=native_s / t,
                    cache_gate=gates.get(route),
                    raw_sha256=sha(directory / "summary.json"),
                    input_hashes=sorted(h for _, h in keys),
                    native_sample_s=[r["call_seconds"] for r in native_rows],
                    transfer_sample_s=[r["ttft_ms"] / 1000 for r in group],
                    source_setup_sha256=sha(directory / "deployment.json"),
                )
            )
    return dict(
        cells=cells,
        gates=gates,
        paired_dev12=quality,
        weights_index_sha256=checkpoint,
        mapping_sha256=sha(proof),
        source_publication=read(root / "publication-verified.json"),
    )


def render(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cells = data["cells"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.12, 1]})
    plt.subplots_adjust(left=0.07, right=0.99, bottom=0.15, top=0.75, wspace=0.27)
    lengths = sorted({c["tokens"] for c in cells})
    x = np.arange(len(lengths))
    for i, (route, title, color) in enumerate(
        [("distilled-cpu", "Distilled Mini features", "#83b6ce"), ("mini6-gpu", "Live Mini, six visits", "#457d96")]
    ):
        for j, L in enumerate(lengths):
            c = next((r for r in cells if r["route"] == route and r["tokens"] == L), None)
            if c:
                bar = a.bar(
                    j + (i - 0.5) * 0.34,
                    c["speedup"],
                    0.34,
                    color=color,
                    edgecolor="#496579",
                    label=title if j == 0 else None,
                )
                a.bar_label(bar, labels=[f"{c['speedup']:.2f}×"], fontsize=9, padding=3)
    a.axhline(3, ls="--", lw=1, color="#737373")
    a.set_xticks(x, [f"{k // 1024}K\nn={max(c['n'] for c in cells if c['tokens'] == k)}" for k in lengths])
    a.set_title("Time to first Small token", loc="left")
    a.set_ylabel("Speedup over native Small")
    a.set_ylim(0, max(6.3, 1.1 * max(c["speedup"] for c in cells if c["route"] == "distilled-cpu")))
    a.legend(bbox_to_anchor=(0, 1.11), loc="lower left", frameon=False, ncol=1, fontsize=9)
    x = np.arange(len(LABELS))
    q = data["paired_dev12"]["by_task"]
    for i, (arm, name, color) in enumerate(
        [("mini", "Mini", "#c7d2d8"), ("candidate", "Distilled transfer", "#83b6ce"), ("small", "Small", "#18567d")]
    ):
        vals = [q[k][arm]["score"] for k in LABELS]
        bars = b.bar(x + (i - 1) * 0.245, vals, 0.245, color=color, edgecolor="#586977", label=name)
        b.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    b.set_xticks(x, list(LABELS.values()))
    b.set_ylim(0, 1.1)
    b.set_ylabel("Mean benchmark score")
    b.set_title("Distilled transfer on 12 development questions", loc="left")
    b.legend(bbox_to_anchor=(0, 1.11), loc="lower left", frameon=False, ncol=3, fontsize=9)
    for axis in (a, b):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e7e8e8")
        axis.set_axisbelow(True)
    fig.savefig(output.with_suffix(".png"), dpi=170)
    buf = io.BytesIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()
    table = []
    names = {
        "distilled-cpu": "Distilled Mini · CPU correction",
        "distilled-gpu": "Distilled Mini · GPU correction",
        "distilled-identity": "Fixed tokens only",
        "mini6-gpu": "Live Mini6 · GPU correction",
    }
    for c in sorted(cells, key=lambda r: (r["tokens"], r["route"])):
        gate = c["cache_gate"]
        g = ", ".join(map(str, gate)) + " / 2,304" if gate is not None else "Control"
        table.append(
            f"<tr><td>{c['tokens']:,}</td><td>{names[c['route']]}</td><td>{c['n']}</td><td>{c['native_s']:.3f}</td><td>{c['transfer_s']:.3f}</td><td>{c['speedup']:.2f}×</td><td>{g}</td></tr>"
        )
    tokens = {arm: mean(v[arm]["output_tokens"] for v in q.values()) for arm in ("mini", "candidate", "small")}
    score = {arm: mean(v[arm]["score"] for v in q.values()) for arm in tokens}
    qrows = [
        f"<tr><td>{a}</td><td>{score[k]:.1%}</td><td>{tokens[k]:.0f}</td><td>{sum(v[k]['capped'] for v in q.values())}/12</td></tr>"
        for k, a in [("mini", "Native Mini"), ("candidate", "Distilled transfer"), ("small", "Native Small")]
    ]
    output.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Inkling cache transfer timing and quality</title><style>body{{max-width:1160px;margin:40px auto;padding:0 18px;color:#28343d;font:16px/1.5 system-ui}}h1,h2{{line-height:1.2}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;margin-bottom:2em}}td,th{{padding:6px 9px;text-align:right;border-bottom:1px solid #d7dedf}}td:nth-child(2),th:nth-child(2){{text-align:left}}.scroll{{overflow-x:auto}}p{{max-width:950px}}</style><h1>Inkling cache transfer timing and quality</h1><p>Small reads a fixed opening, eight tokens from each block of 64, and the original suffix. The mapper updates eight global attention banks inside one resident Small request. The distilled route computes features with a table trained from Mini. The live route executes six Mini visits.</p><img alt="Matched speedup by context and paired development scores by benchmark" src="data:image/svg+xml;base64,{img}"><h2>First-token timing</h2><p>Each speedup divides the optimized native Small median by the transfer median on identical original token IDs. Transfer includes token layout, feature production, mapping, Small prefill and its first output. Weights are resident. Native timing excludes outer HTTP. The 256K measurement uses a single prompt. Each cache comparison counts bitwise-identical state tensors on each of two independent reference prompts.</p><div class="scroll"><table><tr><th>Tokens</th><th>Route</th><th>Prompts</th><th>Native s</th><th>Route s</th><th>Speedup</th><th>Identical tensors</th></tr>{"".join(table)}</table></div><h2>Answer quality and length</h2><p>Four separate questions per benchmark, with the same generation budget for all three arms. Raw-answer quality here uses the distilled CPU recipe. Its checkpoint and reference mapping match the ones used for the two in-place cache checks. The live Mini and GPU correction variants changed cached values and require separate generation scores.</p><table><tr><th>Route</th><th>Mean score</th><th>Mean output tokens</th><th>Reached limit</th></tr>{"".join(qrows)}</table><p>Files in this directory include <a href="official-hillclimb-current.html">the official benchmark comparison</a>, <a href="fixed-grid-development.html">all development candidates</a>, and <a href="{html.escape(output.with_suffix(".json").name)}">the measurement and provenance data</a>.</p></html>"""
    )
    save(output.with_suffix(".json"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "native-root", "dev", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    render(compile_results(a.root, a.native_root, a.dev), a.output)
