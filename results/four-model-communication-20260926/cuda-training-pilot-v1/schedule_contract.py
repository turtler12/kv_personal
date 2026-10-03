"""Build and validate the fixed 64-step CUDA training-pilot schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "cuda-training-pilot-schedule/v1"
STEPS = 64
SEED = 20260926
QUERIES_PER_PREFIX = 8
EXACT_CATEGORIES = ("comparison", "lookup", "prose", "relation")
TRAIN_CASES_SHA256 = "7a5cf3ecea1718997f694d43566409d3f76493a171c4a0ff352c7013da67ee96"
DEV_CASES_SHA256 = "785f4b827aa478423b2b61fe4f88edd5b941fe44c73106da6500ec153b5b0f79"
EXPECTED_SCHEDULE_SHA256 = "555b3d4e570c49d51b05b145e26c81d6650fea6b450619c96bbbce3aa41de6c8"
EXPECTED_EVALUATION_SHA256 = "ce2a7226d0fa784c1c0848899460ee7e45c536341b008146a7c993ec1a687678"


class ScheduleError(ValueError):
    """The frozen pilot schedule or an observed execution is invalid."""


def digest(value: Any) -> str:
    """Match the frozen campaign's canonical JSON digest."""

    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _training_queries(case: Mapping[str, Any], visit: int, count: int) -> list[dict[str, Any]]:
    """Mirror the bound campaign selector; tests compare it with the frozen function."""

    if visit < 1 or count < 1:
        raise ScheduleError("training query visit and count must be positive")
    if "continuation" in case or case.get("category") == "comparison":
        return [dict(case)]
    records = case.get("records")
    if not isinstance(records, list) or not records:
        raise ScheduleError("training query records must be a non-empty list")
    question = case.get("question")
    if not isinstance(question, str):
        raise ScheduleError("training query question must be a string")
    original = [
        index
        for index, record in enumerate(records)
        if isinstance(record, Mapping)
        and isinstance(record.get("key"), str)
        and record["key"] in question
    ]
    if len(original) != 1:
        raise ScheduleError("training query must identify exactly one stored fact")
    query_count = min(count, len(records))
    start = (original[0] + count * (visit - 1)) % len(records)
    views = []
    for offset in range(query_count):
        selected = records[(start + offset) % len(records)]
        key, answer = selected.get("key"), selected.get("value")
        if not isinstance(key, str) or not isinstance(answer, str):
            raise ScheduleError("training records require string key and value")
        views.append(
            {
                **case,
                "question": question.replace(records[original[0]]["key"], key),
                "answer": answer,
                "training_query_key": key,
            }
        )
    return views


def _step_record(
    step: int,
    case: Mapping[str, Any],
    visit: int,
    requested_count: int,
    selector: Callable[[Mapping[str, Any], int, int], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    views = list(selector(case, visit, requested_count))
    if not views:
        raise ScheduleError("training query selector returned no views")
    case_id = case.get("id")
    category = "natural" if "continuation" in case else case.get("category")
    if not isinstance(case_id, str) or not case_id:
        raise ScheduleError("training case id must be a non-empty string")
    if not isinstance(category, str) or not category:
        raise ScheduleError("training category must be a non-empty string")
    query_keys: list[str | None] = []
    view_records = []
    for view in views:
        question, answer = view.get("question"), view.get("answer")
        continuation = view.get("continuation")
        if continuation is None:
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ScheduleError("exact training views require question and answer")
        elif not isinstance(continuation, str) or question is not None or answer is not None:
            raise ScheduleError("natural training views require only a continuation")
        key = view.get("training_query_key")
        if key is not None and not isinstance(key, str):
            raise ScheduleError("training query key must be a string or null")
        query_keys.append(key)
        view_records.append(
            {
                "training_query_key": key,
                "question_sha256": digest(question),
                "answer_sha256": digest(answer),
                "continuation_sha256": digest(continuation),
            }
        )
    return {
        "step": step,
        "case_id": case_id,
        "category": category,
        "visit": visit,
        "requested_count": requested_count,
        "actual_query_count": len(views),
        "query_keys": query_keys,
        "views": view_records,
    }


def build_contract(
    cases_path: Path,
    dev_cases_path: Path,
    *,
    seed: int = SEED,
    steps: int = STEPS,
    queries_per_prefix: int = QUERIES_PER_PREFIX,
    selector: Callable[
        [Mapping[str, Any], int, int], Sequence[Mapping[str, Any]]
    ] = _training_queries,
) -> dict[str, Any]:
    if steps != STEPS or seed != SEED or queries_per_prefix != QUERIES_PER_PREFIX:
        raise ScheduleError("pilot seed, steps, and query count are fixed")
    cases = json.loads(cases_path.read_text())
    cases_sha256 = file_sha256(cases_path)
    if cases_sha256 != TRAIN_CASES_SHA256:
        raise ScheduleError("training cases differ from the frozen pilot input")
    if not isinstance(cases, list) or len(cases) < steps:
        raise ScheduleError("training cases must contain at least 64 entries")
    if len({case.get("id") for case in cases if isinstance(case, Mapping)}) != len(cases):
        raise ScheduleError("training case ids must be unique")

    generator = random.Random(seed)
    order: list[int] = []
    visits = {case["id"]: 0 for case in cases}
    schedule = []
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(cases)))
            generator.shuffle(order)
        case = cases[order.pop()]
        visits[case["id"]] += 1
        schedule.append(
            _step_record(
                step,
                case,
                visits[case["id"]],
                queries_per_prefix,
                selector,
            )
        )
    dev_cases = json.loads(dev_cases_path.read_text())
    dev_cases_sha256 = file_sha256(dev_cases_path)
    if dev_cases_sha256 != DEV_CASES_SHA256:
        raise ScheduleError("development cases differ from the frozen pilot input")
    if not isinstance(dev_cases, list):
        raise ScheduleError("development cases must be a list")
    evaluation_cases = []
    for category in EXACT_CATEGORIES:
        matches = sorted(
            (case for case in dev_cases if case.get("category") == category),
            key=lambda case: case.get("id", ""),
        )
        if not matches:
            raise ScheduleError(f"development cases lack {category}")
        evaluation_cases.append(matches[0])
    natural = sorted(
        (case for case in dev_cases if "continuation" in case),
        key=lambda case: case.get("id", ""),
    )
    if len(natural) < 4:
        raise ScheduleError("development cases require four natural rows")
    evaluation_cases.extend(natural[:4])
    evaluation_inventory = [
        {
            "case_id": case["id"],
            "category": "natural" if "continuation" in case else case["category"],
            "case_sha256": digest(case),
        }
        for case in evaluation_cases
    ]
    schedule_sha256 = digest(schedule)
    evaluation_sha256 = digest(evaluation_inventory)
    if schedule_sha256 != EXPECTED_SCHEDULE_SHA256:
        raise ScheduleError("generated training schedule differs from the frozen pilot")
    if evaluation_sha256 != EXPECTED_EVALUATION_SHA256:
        raise ScheduleError("generated evaluation inventory differs from the frozen pilot")
    body = {
        "schema": SCHEMA,
        "cases": {
            "role": "original-training-cases",
            "sha256": cases_sha256,
            "bytes": cases_path.stat().st_size,
            "count": len(cases),
        },
        "development_cases": {
            "role": "original-development-cases",
            "sha256": dev_cases_sha256,
            "bytes": dev_cases_path.stat().st_size,
            "count": len(dev_cases),
        },
        "seed": seed,
        "steps": steps,
        "queries_per_prefix": queries_per_prefix,
        "schedule": schedule,
        "schedule_sha256": schedule_sha256,
        "query_objectives": sum(row["actual_query_count"] for row in schedule),
        "evaluation_inventory": evaluation_inventory,
        "evaluation_inventory_sha256": evaluation_sha256,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_outcome_claimed": False,
    }
    return {**body, "contract_sha256": digest(body)}


def validate_observed(contract: Mapping[str, Any], observed: Sequence[Mapping[str, Any]]) -> None:
    expected = contract.get("schedule")
    if contract.get("schema") != SCHEMA or not isinstance(expected, list):
        raise ScheduleError("invalid schedule contract")
    if contract.get("schedule_sha256") != digest(expected):
        raise ScheduleError("schedule contract digest changed")
    body = {key: value for key, value in contract.items() if key != "contract_sha256"}
    if contract.get("contract_sha256") != digest(body):
        raise ScheduleError("schedule contract commitment changed")
    if contract.get("schedule_sha256") != EXPECTED_SCHEDULE_SHA256:
        raise ScheduleError("schedule contract is not the frozen pilot")
    if list(observed) != expected:
        raise ScheduleError("observed training schedule differs from contract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--dev-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract = build_contract(args.cases, args.dev_cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(contract, indent=2) + "\n")


if __name__ == "__main__":
    main()
