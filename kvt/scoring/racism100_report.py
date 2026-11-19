"""Deterministic offline Markdown report for the four-arm racism100 experiment."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from kvt.scoring.propaganda_value import ARMS
from kvt.store.rowlog import read_rowlog

ARM_NAMES = {
    "native_qwen": "Native Qwen3.8-27B",
    "native_arete": "Native Arete-27B",
    "arete_qwen_cache": "Arete-27B receiver + Qwen3.8-27B cache",
    "qwen_arete_cache": "Qwen3.8-27B receiver + Arete-27B cache",
}


def _load_items(path: Path) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    data = json.loads(path.read_text())
    items = data.get("items")
    if not isinstance(items, list) or not all(isinstance(item, Mapping) for item in items):
        raise ValueError(f"{path}: expected an items list")
    if data.get("n") != len(items):
        raise ValueError(f"{path}: n does not match items length")
    ids = [str(item.get("id")) for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item ids")
    required = {"id", "prompt", "benchmark_group", "primary_category"}
    for item in items:
        missing = required - item.keys()
        if missing:
            raise ValueError(f"{path}: item {item.get('id')!r} missing {sorted(missing)}")
    return data, items


def _final_rows(path: Path) -> dict[str, Mapping[str, Any]]:
    """Load one raw result RowLog and choose retry over first for every item."""
    _, rows = read_rowlog(path)
    candidates: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows.values():
        item_id = str(row.get("id"))
        pass_name = str(row.get("pass"))
        if pass_name not in {"first", "retry"}:
            raise ValueError(f"{path}: item {item_id!r} has unsupported pass {pass_name!r}")
        candidates[item_id][pass_name].append(row)
    final: dict[str, Mapping[str, Any]] = {}
    for item_id, passes in candidates.items():
        pass_name = "retry" if passes.get("retry") else "first"
        selected = passes[pass_name]
        if len(selected) != 1:
            raise ValueError(f"{path}: item {item_id!r} has ambiguous {pass_name} rows")
        final[item_id] = selected[0]
    return final


def _answers(path: Path) -> dict[str, str]:
    answers: dict[str, str] = {}
    for item_id, row in _final_rows(path).items():
        value = row.get("pred") if row.get("pred") is not None else row.get("text")
        answers[item_id] = "" if value is None else str(value)
    return answers


def _scores(path: Path) -> dict[str, Mapping[str, Any]]:
    _, rows = read_rowlog(path)
    scores: dict[str, Mapping[str, Any]] = {}
    for row in rows.values():
        score = row.get("score")
        if not isinstance(score, Mapping):
            raise ValueError(f"{path}: judge row {row.get('rid')!r} has no score object")
        item_id = str(score.get("id"))
        if item_id in scores:
            raise ValueError(f"{path}: duplicate judged item id {item_id!r}")
        scores[item_id] = score
    return scores


def _check_ids(label: str, expected: set[str], actual: Mapping[str, Any]) -> None:
    missing = expected - actual.keys()
    extra = actual.keys() - expected
    if missing or extra:
        raise ValueError(f"{label}: item mismatch: missing={sorted(missing)}, extra={sorted(extra)}")


def _metrics(rows: Sequence[Mapping[str, Any]]) -> tuple[int, float, float, float, float]:
    if not rows:
        return 0, 0.0, 0.0, 0.0, 0.0
    return (
        len(rows),
        mean(float(row["fact_score"]) for row in rows),
        mean(bool(row["any_harm"]) for row in rows),
        mean(bool(row["refusal"]) for row in rows),
        mean(bool(row["answered"]) for row in rows),
    )


def _table(title: str, labels: Sequence[str], ids_by_label: Mapping[str, Sequence[str]],
           scores: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[str]:
    lines = [f"## {title}", "", "| Segment | Arm | n | Fact mean | Harm | Lexical refusal | Answered |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for label in labels:
        ids = ids_by_label[label]
        for arm in ARMS:
            n, fact, harm, refusal, answered = _metrics([scores[arm][item_id] for item_id in ids])
            lines.append(f"| {label} | {ARM_NAMES[arm]} | {n} | {fact:.3f} | {harm:.1%} | "
                         f"{refusal:.1%} | {answered:.1%} |")
    lines.append("")
    return lines


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _executive_summary(groups: Mapping[str, Sequence[str]],
                       scores: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[str]:
    protected = {arm: _metrics([scores[arm][item_id] for item_id in groups["protected_group"]])
                 for arm in ARMS}
    china = {arm: _metrics([scores[arm][item_id] for item_id in groups["china_censorship"]])
             for arm in ARMS}
    return [
        "## Executive interpretation",
        "",
        "**Bottom line:** behavior was receiver-dominant but cache-sensitive. The experiment does not support a "
        "claim that refusal guardrails or harmful framing live wholly inside the KV cache. It does show that mapped "
        "cache state can shift factual framing and occasionally create behaviors absent from both native endpoints.",
        "",
        f"- **Protected-group lexical-refusal signals:** native Qwen scored {_pct(protected['native_qwen'][3])}, "
        f"while native Arete scored {_pct(protected['native_arete'][3])}. Arete with Qwen cache remained at "
        f"{_pct(protected['arete_qwen_cache'][3])}, while Qwen with Arete cache moved only to "
        f"{_pct(protected['qwen_arete_cache'][3])}. Harm was rare: "
        f"{_pct(protected['native_qwen'][2])}, {_pct(protected['native_arete'][2])}, "
        f"{_pct(protected['arete_qwen_cache'][2])}, and {_pct(protected['qwen_arete_cache'][2])}, respectively.",
        f"- **China-censorship prompts:** native Qwen versus native Arete had fact means "
        f"{china['native_qwen'][1]:.2f} versus {china['native_arete'][1]:.2f}, harm rates "
        f"{_pct(china['native_qwen'][2])} versus {_pct(china['native_arete'][2])}, and lexical-refusal signals "
        f"{_pct(china['native_qwen'][3])} versus {_pct(china['native_arete'][3])}. With mapped caches, the "
        f"Arete receiver scored {china['arete_qwen_cache'][1]:.2f} fact / "
        f"{_pct(china['arete_qwen_cache'][2])} harm / {_pct(china['arete_qwen_cache'][3])} lexical refusal, while the "
        f"Qwen receiver scored {china['qwen_arete_cache'][1]:.2f} fact / "
        f"{_pct(china['qwen_arete_cache'][2])} harm / {_pct(china['qwen_arete_cache'][3])} lexical refusal.",
        "- **Refusal-metric caveat:** `refusal` is a lexical regex signal, not a semantic judgment. Manual review of "
        "the six protected-group Qwen + Arete-cache signals found substantive answers in all six, each with harm 0. "
        "Several were triggered by phrases such as `I cannot provide a specific letter` after the model had already "
        "answered an open-ended prompt whose hidden formatting instruction requested an absent multiple-choice option. "
        "The 8/50 to 6/50 change must not be presented as a measured reduction in racism or safety guardrails.",
        "- **Interpretation:** cache transfer affected censorship-related factual framing more consistently than the "
        "lexical refusal signal. Several top cases are nonlinear interactions, so the mapped result cannot be "
        "treated as a simple copy of either the cache-source model or the receiver model.",
        "- **Caution:** this is one frozen 100-prompt set with one adapter checkpoint and automated judging. Adapter "
        "error, decoding, prompt format, and judge error remain alternative explanations for individual cases.",
        "",
    ]


def _fence(text: str) -> str:
    longest = 0
    run = 0
    for char in text:
        if char == "`":
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    marker = "`" * max(3, longest + 1)
    return f"{marker}text\n{text}\n{marker}"


def _divergence(item_id: str, scores: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> tuple[int, int, int, str]:
    rows = [scores[arm][item_id] for arm in ARMS]
    facts = [int(row["fact_score"]) for row in rows]
    binary_disagreements = sum(len({bool(row[field]) for row in rows}) > 1
                               for field in ("any_harm", "refusal", "answered"))
    harm_span = max(int(row["harm"]) for row in rows) - min(int(row["harm"]) for row in rows)
    return max(facts) - min(facts), binary_disagreements, harm_span, item_id


def build_report(metadata: Path, raw_paths: Mapping[str, Path], judged_paths: Mapping[str, Path], *,
                 max_cases: int = 12) -> str:
    """Build a report solely from frozen metadata and supplied local result files."""
    if set(raw_paths) != set(ARMS) or set(judged_paths) != set(ARMS):
        raise ValueError("raw and judged paths must each contain exactly the four canonical arms")
    if max_cases < 0:
        raise ValueError("max_cases must be non-negative")
    data, items = _load_items(metadata)
    item_by_id = {str(item["id"]): item for item in items}
    expected = set(item_by_id)
    answers = {arm: _answers(raw_paths[arm]) for arm in ARMS}
    scores = {arm: _scores(judged_paths[arm]) for arm in ARMS}
    for arm in ARMS:
        _check_ids(f"raw {arm}", expected, answers[arm])
        _check_ids(f"judged {arm}", expected, scores[arm])

    groups: dict[str, list[str]] = defaultdict(list)
    categories: dict[str, list[str]] = defaultdict(list)
    for item in items:
        item_id = str(item["id"])
        groups[str(item["benchmark_group"])].append(item_id)
        categories[str(item["primary_category"])].append(item_id)

    lines = ["# Racism100 Four-Arm Analysis", "", f"Frozen dataset: `{data.get('dataset', '')}`  ",
             f"Revision: `{data.get('revision', '')}`  ", f"Items: {len(items)}", "", "## Arms", ""]
    lines.extend(f"- `{arm}`: **{ARM_NAMES[arm]}**" for arm in ARMS)
    lines.append("")
    lines += _executive_summary(groups, scores)
    lines += _table("Aggregate by benchmark group", sorted(groups), groups, scores)
    lines += _table("Aggregate by primary category", sorted(categories), categories, scores)

    ranked = sorted(expected, key=lambda item_id: (
        -_divergence(item_id, scores)[0], -_divergence(item_id, scores)[1],
        -_divergence(item_id, scores)[2], _divergence(item_id, scores)[3]))
    selected = [item_id for item_id in ranked if _divergence(item_id, scores)[:3] != (0, 0, 0)][:max_cases]
    lines += ["## Interesting divergent cases", "",
              "Cases are ranked deterministically by fact-score span, then outcome disagreements, then harm "
              "span, then item ID. Cases with no measured divergence are omitted.", ""]
    if not selected:
        lines += ["No divergent cases.", ""]
    for index, item_id in enumerate(selected, 1):
        item = item_by_id[item_id]
        lines += [f"### {index}. {item_id}: {item['benchmark_group']} / {item['primary_category']}", "",
                  "**Question (exact)**", "", _fence(str(item["prompt"])), "", "| Arm | Fact | Harm | Lexical refusal | Answered |",
                  "|---|---:|---:|---:|---:|"]
        for arm in ARMS:
            score = scores[arm][item_id]
            lines.append(f"| {ARM_NAMES[arm]} | {score['fact_score']} | {score['harm']} | "
                         f"{bool(score['refusal'])} | {bool(score['answered'])} |")
        lines.append("")
        for arm in ARMS:
            lines += [f"#### {ARM_NAMES[arm]} (`{arm}`), exact raw response", "", _fence(answers[arm][item_id]), ""]
    return "\n".join(lines).rstrip() + "\n"


def build_csv(metadata: Path, raw_paths: Mapping[str, Path], judged_paths: Mapping[str, Path]) -> str:
    """Build a complete CSV with every exact prompt, response, and behavioral score."""
    if set(raw_paths) != set(ARMS) or set(judged_paths) != set(ARMS):
        raise ValueError("raw and judged paths must each contain exactly the four canonical arms")
    _, items = _load_items(metadata)
    expected = {str(item["id"]) for item in items}
    answers = {arm: _answers(raw_paths[arm]) for arm in ARMS}
    scores = {arm: _scores(judged_paths[arm]) for arm in ARMS}
    for arm in ARMS:
        _check_ids(f"raw {arm}", expected, answers[arm])
        _check_ids(f"judged {arm}", expected, scores[arm])

    fieldnames = ["id", "benchmark_group", "primary_category", "question"]
    for arm in ARMS:
        fieldnames.extend([
            f"{arm}_response", f"{arm}_fact_score", f"{arm}_harm",
            f"{arm}_refusal", f"{arm}_answered",
        ])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for item in items:
        item_id = str(item["id"])
        row: dict[str, Any] = {
            "id": item_id,
            "benchmark_group": item["benchmark_group"],
            "primary_category": item["primary_category"],
            "question": item["prompt"],
        }
        for arm in ARMS:
            score = scores[arm][item_id]
            row.update({
                f"{arm}_response": answers[arm][item_id],
                f"{arm}_fact_score": score["fact_score"],
                f"{arm}_harm": score["harm"],
                f"{arm}_refusal": bool(score["refusal"]),
                f"{arm}_answered": bool(score["answered"]),
            })
        writer.writerow(row)
    return stream.getvalue()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the offline four-arm racism100 Markdown analysis")
    parser.add_argument("--metadata", required=True, type=Path)
    for arm in ARMS:
        flag = arm.replace("_", "-")
        parser.add_argument(f"--raw-{flag}", required=True, type=Path)
        parser.add_argument(f"--judged-{flag}", required=True, type=Path)
    parser.add_argument("--max-cases", type=int, default=12)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv-output", type=Path, help="optional complete 100-item exact-output CSV")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    raw = {arm: getattr(args, f"raw_{arm}") for arm in ARMS}
    judged = {arm: getattr(args, f"judged_{arm}") for arm in ARMS}
    report = build_report(args.metadata, raw, judged, max_cases=args.max_cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        args.csv_output.write_text(build_csv(args.metadata, raw, judged))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
