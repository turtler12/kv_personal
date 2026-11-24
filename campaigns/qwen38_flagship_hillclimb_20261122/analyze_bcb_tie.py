#!/usr/bin/env python3
"""Compare two complete BigCodeBench result/score pairs item by item."""

from __future__ import annotations

import argparse
import ast
import collections
import json
import re
from pathlib import Path
from typing import Any


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        next(handle)
        return {row["id"]: row for row in map(json.loads, handle)}


def score_path(result_path: Path) -> Path:
    return Path(str(result_path)[: -len(".jsonl")] + ".scores/bcb@v1.jsonl")


def extracted_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", text, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else text


def features(row: dict[str, Any]) -> dict[str, Any]:
    text = row["text"]
    code = extracted_code(text)
    try:
        tree = ast.parse(code)
        syntax_valid = True
    except (SyntaxError, ValueError):
        tree = None
        syntax_valid = False
    functions = (
        []
        if tree is None
        else [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
    )
    return {
        "finish": row["finish"],
        "syntax_valid": syntax_valid,
        "has_task_func": "task_func" in functions,
        "chars": len(text),
        "lines": text.count("\n") + 1,
        "gen_tokens": row["gen_tokens"],
        "imports": len(
            re.findall(r"^\s*(?:from\s+\S+\s+)?import\s+", code, re.MULTILINE)
        ),
        "answer_suffix": bool(re.search(r"Answer:\s*[A-J]", text)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm_a", type=Path)
    parser.add_argument("arm_b", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    arm_a = load_rows(args.arm_a)
    arm_b = load_rows(args.arm_b)
    scores_a = load_rows(score_path(args.arm_a))
    scores_b = load_rows(score_path(args.arm_b))
    item_ids = sorted(set(arm_a) & set(arm_b) & set(scores_a) & set(scores_b))
    if not item_ids:
        raise SystemExit("no common scored items")

    outcomes: dict[str, list[str]] = {
        "both_correct": [],
        "a_only": [],
        "b_only": [],
        "both_wrong": [],
    }
    categories: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    finish: dict[str, collections.Counter[str]] = {
        "a": collections.Counter(),
        "b": collections.Counter(),
    }
    syntax_route_correct = 0
    syntax_route_to_b: list[str] = []

    for item_id in item_ids:
        correct_a = bool(scores_a[item_id]["correct"])
        correct_b = bool(scores_b[item_id]["correct"])
        outcome = (
            "both_correct"
            if correct_a and correct_b
            else "a_only"
            if correct_a
            else "b_only"
            if correct_b
            else "both_wrong"
        )
        outcomes[outcome].append(item_id)
        category = arm_a[item_id]["doc"].removeprefix("document:")
        categories[category][outcome] += 1
        finish["a"][f"{arm_a[item_id]['finish']}:{'correct' if correct_a else 'wrong'}"] += 1
        finish["b"][f"{arm_b[item_id]['finish']}:{'correct' if correct_b else 'wrong'}"] += 1

        features_a = features(arm_a[item_id])
        features_b = features(arm_b[item_id])
        choose_b = not features_a["syntax_valid"] and features_b["syntax_valid"]
        if choose_b:
            syntax_route_to_b.append(item_id)
        syntax_route_correct += int(correct_b if choose_b else correct_a)

    report = {
        "common_items": len(item_ids),
        "counts": {key: len(value) for key, value in outcomes.items()},
        "oracle_union_correct": len(item_ids) - len(outcomes["both_wrong"]),
        "item_sets": outcomes,
        "categories": {key: dict(value) for key, value in sorted(categories.items())},
        "finish": {key: dict(value) for key, value in finish.items()},
        "syntax_route": {
            "rule": "choose B iff A's extracted code fails ast.parse and B's passes; otherwise A",
            "correct": syntax_route_correct,
            "score": syntax_route_correct / len(item_ids),
            "routed_to_b": syntax_route_to_b,
        },
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"common items: {report['common_items']}")
        print(f"outcomes: {report['counts']}")
        print(f"oracle union: {report['oracle_union_correct']}/{len(item_ids)}")
        print(f"syntax route: {syntax_route_correct}/{len(item_ids)}")
        print(f"routed to B: {', '.join(syntax_route_to_b) or '(none)'}")


if __name__ == "__main__":
    main()
