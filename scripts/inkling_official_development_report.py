"""Show all four frozen development variants separately from the official suite."""

import argparse
import html
import io
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_score_candidate import plan_digest

LABELS = {
    "mini": "Native Mini",
    "original64": "Original · tail64",
    "mixed64": "Mixed · tail64",
    "attention64": "Attention · tail64",
    "mixed1024": "Mixed · tail1024",
    "small": "Native Small",
}
COLORS = ["#c6ced2", "#e1e5e7", "#b9d7e5", "#75b3d0", "#3783ad", "#15577e"]


def build(root, output):
    plan = read(root / "tail64/plan.json")
    jobs = {j["uid"]: j for j in plan["items"]}
    if len(jobs) != 4:
        raise ValueError("development report requires the frozen four questions")
    items = {x["uid"]: x for x in plan["quality"]["manifest"]["items"]}
    controls = {x["uid"]: x for x in map(json.loads, (root / "native-controls.jsonl").read_text().splitlines())}
    ledger = {}
    for uid, job in jobs.items():
        control = controls[uid]
        if control["input_ids_sha256"] != job["boundary"]["input_ids_sha256"]:
            raise ValueError("native control prompt differs")
        answers = {}
        for arm, role in [("small", "mini"), ("big", "small")]:
            row = control["answers"][arm]
            if row["score_status"] != "scored" or row["generation"]["max_tokens"] != 2048:
                raise ValueError("native control score or budget differs")
            answers[role] = dict(
                score=row["score"],
                gen_tokens=row["gen_tokens"],
                capped=row["raw_response"]["finish"] == "length",
                batch=row["runtime_attempt"].get("batch_size"),
                actual_answer=row,
            )
        ledger[uid] = dict(
            uid=uid,
            benchmark=uid.split(":")[0],
            benchmark_item=items[uid],
            job=job,
            original_input_ids_sha256=control["input_ids_sha256"],
            answers=answers,
            flags=[],
        )
    for tail, variants in [(64, ["original", "mixed", "attention"]), (1024, ["mixed"])]:
        folder = root / f"tail{tail}"
        summary, this_plan = read(folder / "summary.json"), read(folder / "plan.json")
        if not summary["complete"] or summary["n"] != 4:
            raise ValueError("development run is incomplete")
        if {j["uid"] for j in this_plan["items"]} != set(jobs):
            raise ValueError("suffix comparison changed questions")
        for job in this_plan["items"]:
            if job["boundary"]["input_ids"] != jobs[job["uid"]]["boundary"]["input_ids"]:
                raise ValueError("suffix comparison changed full prompt")
        for variant in variants:
            selected = [r for r in summary["rows"] if r["variant"] == variant]
            if len(selected) != 4 or {r["uid"] for r in selected} != set(jobs):
                raise ValueError("variant population differs")
            for row in selected:
                response_path = folder / variant / "responses/mapped" / (plan_digest(row["uid"]) + ".json")
                if sha(response_path) != row["response_sha256"] or not row["full_budget"]:
                    raise ValueError("actual response bytes or budget changed")
                response = row["response"]
                if response["status"] != "ok" or sorted(r["rank"] for r in response["load_receipts"]) != list(range(8)):
                    raise ValueError("missing actual receiver state loads")
                ledger[row["uid"]]["answers"][variant + str(tail)] = dict(
                    score=row["scoring"]["score"],
                    gen_tokens=response["response"]["gen_tokens"],
                    capped=row["capped"],
                    batch=4,
                    actual_answer=row,
                    recipe=read(folder / variant / "variant.json")["recipe"],
                )
    for row in ledger.values():
        a = row["answers"]
        if set(a) != set(LABELS):
            raise ValueError("one of six actual model paths is missing")
        if a["mixed1024"]["score"] > a["mixed64"]["score"]:
            row["flags"].append("longer_fixed_tail_recovers_score")
        if a["attention64"]["score"] > a["mixed64"]["score"]:
            row["flags"].append("attention_correction_recovers_score")
        if a["mixed1024"]["score"] < a["small"]["score"]:
            row["flags"].append("selected_mapper_below_native_small")
        if any(x["capped"] for x in a.values()):
            row["flags"].append("one_or_more_capped_answers")
        row["flags"].append("native_batch8_transfer_batch4_not_exact_batch_control")
    rows = list(ledger.values())
    paired = root / "paired-development.jsonl"
    paired.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    groups = [
        ("QuALITY", [r for r in rows if r["benchmark"] == "quality_chat@off"]),
        ("RULER", [r for r in rows if r["benchmark"] == "ruler@off"]),
        ("All four", rows),
    ]
    stats = {
        name: {arm: mean(r["answers"][arm]["score"] for r in selected) for arm in LABELS} for name, selected in groups
    }
    fig, ax = plt.subplots(figsize=(14, 5.5))
    width = 0.125
    for j, (arm, label) in enumerate(LABELS.items()):
        positions = [i + (j - 2.5) * width for i in range(3)]
        values = [stats[name][arm] for name, _ in groups]
        ax.bar(positions, values, width, color=COLORS[j], edgecolor="#466275", label=label, zorder=3)
        for x, value in zip(positions, values, strict=True):
            ax.text(x, value + 0.025, f"{value:.2f}".lstrip("0"), ha="center", fontsize=9)
    ax.set_xticks(range(3), [f"{name}\nn={len(selected)}" for name, selected in groups])
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_ylabel("Repository benchmark score")
    ax.grid(axis="y", color="#e7e5df", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b8b5ac")
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.25))
    fig.subplots_adjust(top=0.78, bottom=0.14)
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    fig.savefig(stream, format="svg", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=160, facecolor="white")
    plt.close(fig)
    svg = "<svg" + stream.getvalue().split("<svg", 1)[1]
    output.with_suffix(".svg").write_text(svg)
    payload = dict(
        n=4,
        development_only=True,
        selected="mixed1024",
        scores=stats,
        source=str(paired),
        source_sha256=sha(paired),
        input_plan_sha256=sha(root / "tail64/plan.json"),
    )
    save(output.with_suffix(".json"), payload)
    table = "".join(
        "<tr><td>"
        + html.escape(r["uid"])
        + "</td>"
        + "".join(
            f"<td>{r['answers'][a]['score']:.2f} · {r['answers'][a]['gen_tokens']} tokens"
            + (" · capped" if r["answers"][a]["capped"] else "")
            + "</td>"
            for a in LABELS
        )
        + "</tr>"
        for r in rows
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four-question mapper development screen</title><style>body{{font:16px/1.6 system-ui;color:#34342f;max-width:1500px;margin:32px auto;padding:0 24px}}svg{{width:100%;height:auto}}.note{{background:#f4f3ef;padding:16px;border-left:4px solid #3783ad}}table{{border-collapse:collapse;font-size:12px;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:right}}td:first-child{{text-align:left;overflow-wrap:anywhere;max-width:230px}}code{{overflow-wrap:anywhere}}</style>
<h1>Four-question mapper development screen</h1><p>Four transfer variants, plus actual native Mini and native Small controls. All runs retain the original 2,048-token answer budget.</p>
<div class="note"><strong>Development selection only.</strong> These four questions are disjoint from the official 1,300-question panel. They are too few to establish general quality retention. Native controls were generated at batch8; these new transfer answers use batch4, so this is not an exact batching control.</div>
{svg}<p>Mixed training with a deterministic 1,024-token native document tail was selected. Native Small also computes the first 17 blocks over every prefix position; this is not a pure Mini-only prefill. RULER permits partial credit.</p>
<table><thead><tr><th>Question</th>{"".join("<th>" + html.escape(v) + "</th>" for v in LABELS.values())}</tr></thead><tbody>{table}</tbody></table>
<p>All original questions, full contexts, raw/parsed answers, output token IDs, hashes and interesting flags: <code>{html.escape(str(paired))}</code>.</p>
<p>Generic training had documented MIT-license boilerplate overlap with one DevEval input; zero literal overlap is not claimed. No official answers were used to fit this mapper.</p>
<p><a href="official-hillclimb-current.html">Current official 100-per-task results</a> · <a href="official-hillclimb.html">Previous mapper baseline</a></p></html>"""
    output.write_text(page)
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.root, a.output)))
