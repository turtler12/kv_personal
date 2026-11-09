"""Strict exact-match evaluator for all preregistered experiment arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ARMS
from .io import read_jsonl


def normalize_prediction(text: object) -> str:
    return str(text).strip()


def score(gold_rows: list[dict[str, object]], prediction_rows: list[dict[str, object]]) -> dict[str, object]:
    gold = {str(row["id"]): str(row["answer"]) for row in gold_rows}
    predictions: dict[str, str] = {}
    for row in prediction_rows:
        case_id = str(row.get("id", ""))
        if case_id in predictions:
            raise ValueError(f"duplicate prediction id: {case_id}")
        predictions[case_id] = normalize_prediction(row.get("prediction", ""))
    if set(predictions) != set(gold):
        missing = sorted(set(gold) - set(predictions))[:5]
        extra = sorted(set(predictions) - set(gold))[:5]
        raise ValueError(f"prediction coverage mismatch; missing={missing}, extra={extra}")
    failures = [case_id for case_id in sorted(gold) if predictions[case_id] != gold[case_id]]
    total = len(gold)
    return {
        "correct": total - len(failures),
        "total": total,
        "exact_match": (total - len(failures)) / total if total else 0.0,
        "failure_ids": failures,
    }


def evaluate(gold_path: Path, predictions_dir: Path, output: Path) -> dict[str, object]:
    gold = read_jsonl(gold_path)
    arms = {}
    for arm in ARMS:
        arms[arm] = score(gold, read_jsonl(predictions_dir / f"{arm}.jsonl"))
    result = {"schema": "qwen-warmstart-evaluation.v1", "gold": str(gold_path), "arms": arms}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.gold, args.predictions_dir, args.output), sort_keys=True))


if __name__ == "__main__":
    main()

