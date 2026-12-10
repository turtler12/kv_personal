"""Separate quality plots for true compact transfer and native-only routing."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from scripts.inkling_official_inventory import TASKS, read, save, sha
from scripts.inkling_official_report import draw, metrics


def build(paired, output):
    paired, output = Path(paired), Path(output)
    rows = [json.loads(line) for line in paired.read_text().splitlines()]
    requested = 1300
    tasks = list(TASKS)
    summary_path = paired.parent / "summary.json"
    if summary_path.exists():
        summary = read(summary_path)
        if summary["paired_sha256"] != sha(paired):
            raise ValueError("compact summary does not match paired answers")
        tasks = summary.get("requested_tasks", list(TASKS))
        if not tasks or len(tasks) != len(set(tasks)) or not set(tasks) <= set(TASKS):
            raise ValueError("invalid compact requested benchmarks")
        requested = 100 * len(tasks)
        if summary["requested_questions"] != requested or any(r["dataset"] not in tasks for r in rows):
            raise ValueError("compact report request denominator differs")
    seen = set()
    for row in rows:
        if row["uid"] in seen:
            raise ValueError("duplicate compact question")
        seen.add(row["uid"])
        audit = row["input_transformation"]
        route = row["execution_route"]
        if route not in ("compact_transfer", "compact_native_control", "native_small") or audit["route"] != route:
            raise ValueError("unknown compact execution route")
        full = row["original_input_ids_sha256"]
        for arm in ("small", "big"):
            if row["answers"][arm]["input_ids_sha256"] != full:
                raise ValueError("native controls do not see original input")
        mapped = row["answers"]["mapped"]
        if (
            audit["original_input_ids_sha256"] != full
            or mapped["input_ids_sha256"] != audit["receiver_input_ids_sha256"]
            or mapped["execution_route"] != route
            or mapped["changed_receiver_input"] != (mapped["input_ids_sha256"] != full)
        ):
            raise ValueError("compact receiver identity hidden or changed")
        if route == "native_small" and (mapped["input_ids_sha256"] != full or mapped.get("load_receipts")):
            raise ValueError("native-only route shortened or injected")
    output.parent.mkdir(parents=True, exist_ok=True)
    sections = []
    statistics = {}
    if rows:
        combined = metrics(rows)
        native_n = sum(r["execution_route"] == "native_small" for r in rows)
        overall = draw(
            combined,
            f"Fixed compact/native policy · {native_n}/{len(rows)} native-full routes",
            output.with_name(output.name + "-system.png"),
            mapped_label="Fixed compact/native policy",
            tasks=tasks,
        )
        output.with_name(output.name + "-system.svg").write_text(overall)
        statistics["overall_system"] = dict(n=len(rows), benchmarks=combined)
        sections.append(
            f"<section><h2>Overall system · route counts shown separately below</h2><p>{native_n} of {len(rows)} evaluated questions use native Small on the full prompt. Their quality is not evidence of cache-transfer retention.</p>{overall}</section>"
        )
    titles = {
        "compact_transfer": "Genuine Mini → Small compact transfer",
        "compact_native_control": "Compressed Small-only control · no Mini features",
        "native_small": "Deterministic native-full fallbacks · no transfer",
    }
    for route, title in titles.items():
        group = [r for r in rows if r["execution_route"] == route]
        stats = metrics(group)
        statistics[route] = dict(n=len(group), benchmarks=stats)
        if not group:
            sections.append(f"<section><h2>{html.escape(title)}</h2><p>No verified answers yet.</p></section>")
            continue
        label = {
            "compact_transfer": "Mini → Small",
            "compact_native_control": "Compressed Small",
            "native_small": "Native-full policy",
        }[route]
        image = draw(stats, title, output.with_name(output.name + "-" + route + ".png"), mapped_label=label, tasks=tasks)
        output.with_name(output.name + "-" + route + ".svg").write_text(image)
        sections.append(
            f"<section><h2>{html.escape(title)}</h2><p>{len(group)} matched questions. Native controls use the full original prompt.</p>{image}</section>"
        )
    evidence = dict(
        actual_questions=len(rows),
        requested_questions=requested,
        paired_sha256=sha(paired),
        routes=statistics,
        uncertainty="95% document-cluster bootstrap; n=100/task target is not a power guarantee",
        timing="No latency inferred from batched quality decoding",
    )
    save(output.with_suffix(".json"), evidence)
    page = """<!doctype html><html><head><meta charset="utf-8"><title>Compact transfer quality</title>
<style>body{font:16px system-ui;color:#343a3f;margin:36px auto;max-width:1500px;padding:0 24px}h1{font-size:30px}h2{font-size:21px}p{line-height:1.5}section{margin:36px 0}svg{width:100%;height:auto}.note{background:#f3f6f8;padding:16px;border-left:4px solid #15577e}</style></head><body>
<h1>Compact transfer · verified paired quality</h1><p class="note">The Mini-derived compact route, compressed-native control, and native-full fallbacks have separate denominators. The receiver sees a declared deterministic compressed prefix; full original and physical input hashes remain in every answer record. This is not a full-position KV translation claim. Error bars are 95% document-cluster bootstrap intervals. Quality decoding times are not serving latency.</p>"""
    page += f"<p>Completed {len(rows)} / {requested:,} requested questions for this declared candidate panel (full benchmark suite: 1,300). Source: {html.escape(str(paired))}.</p>"
    page += "".join(sections) + "</body></html>"
    output.with_suffix(".html").write_text(page)
    return evidence


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.paired, a.output)
