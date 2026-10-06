"""Post-hoc answer-format diagnostic over complete frozen MuSiQue outputs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Iterable

import musique_data


ARMS = ("source_native", "target_native", "target_native_no_context")


def file_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def normalized_tokens(text: str) -> list[str]:
    return musique_data.normalize_answer(text).split()


def contains_reference_span(prediction: str, references: Iterable[str]) -> bool:
    predicted = normalized_tokens(prediction)
    for reference in references:
        expected = normalized_tokens(reference)
        if expected and any(
            predicted[index : index + len(expected)] == expected
            for index in range(len(predicted) - len(expected) + 1)
        ):
            return True
    return False


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize an empty diagnostic group")
    lengths = [row["normalized_final_tokens"] for row in rows]
    return {
        "rows": len(rows),
        "normalized_final_token_length": {
            "min": min(lengths),
            "p25": _percentile(lengths, 0.25),
            "median": statistics.median(lengths),
            "mean": statistics.mean(lengths),
            "p75": _percentile(lengths, 0.75),
            "max": max(lengths),
            "zero_length": sum(length == 0 for length in lengths),
        },
        "full_answer": {
            "mean_f1": statistics.mean(row["f1"] for row in rows),
            "mean_em": statistics.mean(row["em"] for row in rows),
            "em_count": sum(row["em"] for row in rows),
        },
        "normalized_contiguous_reference_span": {
            "present_count": sum(row["reference_span_present"] for row in rows),
            "present_rate": statistics.mean(
                row["reference_span_present"] for row in rows
            ),
            "present_but_not_exact_count": sum(
                row["present_but_not_exact"] for row in rows
            ),
            "present_but_not_exact_rate": statistics.mean(
                row["present_but_not_exact"] for row in rows
            ),
        },
        "parse_failures": sum(not row["parse_ok"] for row in rows),
    }


def require_complete(
    native: dict[str, Any], no_context: dict[str, Any], selection: dict[str, Any]
) -> None:
    if native.get("status") != "complete" or native.get("evaluable") is not True:
        raise AssertionError("frozen MuSiQue native artifact is incomplete")
    if no_context.get("status") != "complete" or no_context.get("evaluable") is not True:
        raise AssertionError("frozen MuSiQue no-context artifact is incomplete")
    expected_ids = {case["id"] for case in selection["cases"]}
    expected = {
        (case_id, arm)
        for case_id in expected_ids
        for arm in ARMS
    }
    combined = [*native.get("rows", []), *no_context.get("rows", [])]
    observed = [(row.get("id"), row.get("arm")) for row in combined]
    if len(observed) != 192 or len(set(observed)) != 192 or set(observed) != expected:
        raise AssertionError("MuSiQue format diagnostic requires exact 64x3 coverage")
    hop_counts = Counter(case["hop_count"] for case in selection["cases"])
    if hop_counts != Counter({2: 22, 3: 21, 4: 21}):
        raise AssertionError("MuSiQue frozen hop strata changed")


def diagnostic_rows(
    native: dict[str, Any], no_context: dict[str, Any], selection: dict[str, Any]
) -> list[dict[str, Any]]:
    require_complete(native, no_context, selection)
    cases = {case["id"]: case for case in selection["cases"]}
    result = []
    for source in [*native["rows"], *no_context["rows"]]:
        case = cases[source["id"]]
        if source["hop_count"] != case["hop_count"]:
            raise AssertionError("MuSiQue diagnostic row hop changed")
        references = [case["answer"], *case["answer_aliases"]]
        if source.get("references") != references:
            raise AssertionError("MuSiQue diagnostic references changed")
        parsed = source.get("parse") or {}
        parse_ok = parsed.get("parse_ok") is True
        final_text = parsed.get("final_text", "") if parse_ok else ""
        score = (
            musique_data.answer_score(final_text, references)
            if parse_ok
            else {"f1": 0.0, "em": 0.0}
        )
        span_present = contains_reference_span(final_text, references) if parse_ok else False
        result.append(
            {
                "id": source["id"],
                "hop_count": source["hop_count"],
                "arm": source["arm"],
                "parse_ok": parse_ok,
                "final_text": final_text,
                "references": references,
                "normalized_final_tokens": len(normalized_tokens(final_text)),
                "f1": score["f1"],
                "em": score["em"],
                "reference_span_present": span_present,
                "present_but_not_exact": bool(span_present and not score["em"]),
            }
        )
    return result


def build_diagnostic(
    native_path: Path,
    no_context_path: Path,
    selection_path: Path,
) -> dict[str, Any]:
    native = json.loads(native_path.read_text())
    no_context = json.loads(no_context_path.read_text())
    selection = json.loads(selection_path.read_text())
    rows = diagnostic_rows(native, no_context, selection)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    metrics = {}
    for arm in ARMS:
        arm_rows = grouped[arm]
        metrics[arm] = {
            "overall": summarize(arm_rows),
            "by_hop": {
                str(hop): summarize(
                    [row for row in arm_rows if row["hop_count"] == hop]
                )
                for hop in (2, 3, 4)
            },
        }
    row_index = {(row["id"], row["arm"]): row for row in rows}
    examples = []
    for case in selection["cases"][:4]:
        examples.append(
            {
                "id": case["id"],
                "hop_count": case["hop_count"],
                "question": case["question"],
                "references": [case["answer"], *case["answer_aliases"]],
                "final_answers": {
                    arm: row_index[(case["id"], arm)]["final_text"] for arm in ARMS
                },
            }
        )
    return {
        "status": "complete-post-hoc-format-diagnostic",
        "schema": "onetriangle.musique-format-diagnostic.v1",
        "scope": {
            "post_hoc": True,
            "changes_frozen_metric_or_gate": False,
            "reference_span_interpretation": "Exact contiguous token-span presence after official MuSiQue normalization is a string-format diagnostic only. It is not semantic accuracy, correctness, or an acceptance criterion.",
            "example_selection": "First four cases in the frozen selection order; not selected by score or output.",
        },
        "inputs": {
            "native": file_metadata(native_path),
            "no_context": file_metadata(no_context_path),
            "selection": file_metadata(selection_path),
        },
        "coverage": {"rows": len(rows), "cases": 64, "arms": list(ARMS)},
        "metrics": metrics,
        "examples": examples,
        "rows": rows,
    }


def render_markdown(document: dict[str, Any]) -> str:
    lines = [
        "# MuSiQue post-hoc answer-format diagnostic",
        "",
        "**Status:** complete post-hoc diagnostic over the frozen 128-row native and 64-row no-context artifacts. The original MuSiQue metric, receiver-headroom gate, cases, and outputs remain unchanged.",
        "",
        "Exact contiguous reference-span presence below uses the official MuSiQue normalization and checks literal normalized token spans. It is a string-format diagnostic only. It is not semantic accuracy, correctness, or an acceptance criterion.",
        "",
        "## Overall format results",
        "",
        "| Arm | Rows | Normalized tokens median | Mean | Full-answer F1 | Full-answer EM | Span present | Present, not exact |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        item = document["metrics"][arm]["overall"]
        length = item["normalized_final_token_length"]
        answer = item["full_answer"]
        span = item["normalized_contiguous_reference_span"]
        lines.append(
            f"| `{arm}` | {item['rows']} | {length['median']:g} | {length['mean']:.4f} | {answer['mean_f1']:.4f} | {answer['em_count']} | {span['present_count']} | {span['present_but_not_exact_count']} |"
        )
    lines.extend(["", "## By hop", ""])
    for arm in ARMS:
        lines.extend(
            [
                f"### `{arm}`",
                "",
                "| Hops | Rows | Median tokens | Mean tokens | Mean F1 | EM count | Span present | Present, not exact |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for hop in (2, 3, 4):
            item = document["metrics"][arm]["by_hop"][str(hop)]
            length = item["normalized_final_token_length"]
            answer = item["full_answer"]
            span = item["normalized_contiguous_reference_span"]
            lines.append(
                f"| {hop} | {item['rows']} | {length['median']:g} | {length['mean']:.4f} | {answer['mean_f1']:.4f} | {answer['em_count']} | {span['present_count']} | {span['present_but_not_exact_count']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Fixed illustrative cases",
            "",
            "These are the first four cases in frozen selection order. They were not selected by score or output. References and final answers are reproduced verbatim for auditability.",
            "",
        ]
    )
    for index, example in enumerate(document["examples"], start=1):
        lines.extend(
            [
                f"### {index}. `{example['id']}` ({example['hop_count']}-hop)",
                "",
                "**Question**",
                "",
                "```text",
                example["question"],
                "```",
                "",
                "**References**",
                "",
                "```json",
                json.dumps(example["references"], ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
        for arm in ARMS:
            lines.extend(
                [
                    f"**{arm} final answer**",
                    "",
                    "```text",
                    example["final_answers"][arm],
                    "```",
                    "",
                ]
            )
    lines.extend(
        [
            "## Interpretation boundary",
            "",
            "This diagnostic describes answer length and literal normalized string inclusion. Full-answer F1 and EM remain the official quality measures reported here. The span counts cannot establish that a longer answer is semantically correct, grounded in the cached document, or acceptable under any protocol.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True)
    parser.add_argument("--no-context", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    args = parser.parse_args()
    output_json, output_markdown = Path(args.output_json), Path(args.output_markdown)
    if output_json.exists() or output_markdown.exists():
        raise ValueError("refusing to overwrite MuSiQue format diagnostic")
    document = build_diagnostic(
        Path(args.native), Path(args.no_context), Path(args.selection)
    )
    output_json.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    output_markdown.write_text(render_markdown(document))


if __name__ == "__main__":
    main()
