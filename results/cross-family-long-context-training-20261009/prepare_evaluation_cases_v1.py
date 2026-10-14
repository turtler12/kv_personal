#!/usr/bin/env python3
"""CPU-only materializer for the frozen one-question-per-base evaluation cases.

It selects the original prepared context and its generator-selected question;
it does not run an evaluation model or inspect any model output.  The public
projection contains hashes only.  Selected text stays in immutable private JSONL
beside the already attested preparation on the executing host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_evaluation_v1 as evaluation


HERE = Path(__file__).resolve().parent
SCHEMA = "scale72-long-context-evaluation-case-materialization/v1"
PREPARATION_SCHEMA = "scale72-long-context-preparation/v1"
SPLITS = {"smoke": 2, "development": 64, "final": 64}
BUDGETS = evaluation.BUDGETS
CONTEXTS = ("original", "counterfactual", "permuted", "permuted_counterfactual")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    require(path.is_file() and not path.is_symlink(), "prepared private cases are absent")
    values = [json.loads(line) for line in path.read_text().splitlines() if line]
    require(bool(values) and all(isinstance(value, dict) for value in values), "prepared private cases differ")
    return values


def _stable_evaluation_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve the original generator question and every control input exactly."""

    required = {
        "id", "base_id", "base_index", "context_name", "total_token_budget", "prefix", "wrong_prefix",
        "suffix", "empty", "answer", "wrong_answer", "questions", "original_identity", "wrong_identity",
    }
    require(required <= set(case), "prepared original case schema differs")
    require(
        case["context_name"] == "original"
        and isinstance(case["id"], str)
        and isinstance(case["base_id"], str)
        and isinstance(case["base_index"], int)
        and isinstance(case["total_token_budget"], int)
        and all(isinstance(case[field], str) and case[field] for field in ("prefix", "wrong_prefix", "suffix", "empty", "answer", "wrong_answer"))
        and isinstance(case["questions"], list)
        and len(case["questions"]) == 8,
        "prepared original case values differ",
    )
    generator_questions = [
        question
        for question in case["questions"]
        if isinstance(question, Mapping)
        and all(question.get(field) == case[field] for field in ("suffix", "empty", "answer", "wrong_answer"))
    ]
    require(len(generator_questions) == 1, "generator-selected question is absent or ambiguous")
    question = dict(generator_questions[0])
    geometry_fields = {
        "target_prefix_tokens", "max_question_suffix_tokens", "max_new_tokens", "unused_budget_tokens",
    }
    require(
        geometry_fields <= set(case)
        and all(isinstance(case[field], int) and not isinstance(case[field], bool) and case[field] >= 0
                for field in geometry_fields)
        and all(isinstance(question.get(field), int) and not isinstance(question[field], bool)
                and question[field] > 0 for field in ("suffix_tokens", "target_total_tokens"))
        and case["max_new_tokens"] == 8
        and question["target_total_tokens"]
        == case["target_prefix_tokens"] + question["suffix_tokens"] + case["max_new_tokens"]
        and question["target_total_tokens"] <= case["total_token_budget"]
        and question["suffix_tokens"] <= case["max_question_suffix_tokens"]
        and case["target_prefix_tokens"] + case["max_question_suffix_tokens"]
        + case["max_new_tokens"] + case["unused_budget_tokens"] == case["total_token_budget"],
        "generator-selected question geometry differs",
    )
    source_case = dict(case)
    selected = {
        # The base identity is shared across lengths. The case identity remains
        # budget-specific because each padded private prompt is different.
        "id": case["id"],
        "base_id": case["base_id"],
        "base_index": case["base_index"],
        "budget": case["total_token_budget"],
        "prefix": case["prefix"],
        "wrong_prefix": case["wrong_prefix"],
        "suffix": case["suffix"],
        "empty": case["empty"],
        "answer": case["answer"],
        "wrong_answer": case["wrong_answer"],
        "target_prefix_tokens": case["target_prefix_tokens"],
        "selected_suffix_tokens": question["suffix_tokens"],
        "selected_target_total_tokens": question["target_total_tokens"],
        "max_question_suffix_tokens": case["max_question_suffix_tokens"],
        "max_new_tokens": case["max_new_tokens"],
        "unused_budget_tokens": case["unused_budget_tokens"],
        "original_identity_sha256": case["original_identity"],
        "wrong_identity_sha256": case["wrong_identity"],
        "prepared_case_id_sha256": hashlib.sha256(case["id"].encode()).hexdigest(),
        "prepared_case_sha256": hash_json(source_case),
        "selected_question_sha256": hash_json(question),
        "selection_rule": "original-context/generator-selected-question",
    }
    return selected


def materialize_split(rows: Sequence[Mapping[str, Any]], *, split: str) -> dict[int, list[dict[str, Any]]]:
    """Select exactly one original case per base/budget, before any model call."""

    require(split in SPLITS, "evaluation split differs")
    grouped: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        require(
            isinstance(row.get("base_id"), str)
            and row.get("total_token_budget") in BUDGETS
            and row.get("context_name") in CONTEXTS,
            "prepared row grouping fields differ",
        )
        key = (int(row["total_token_budget"]), row["base_id"])
        contexts = grouped.setdefault(key, {})
        name = str(row["context_name"])
        require(name not in contexts, "prepared context repeats")
        contexts[name] = row
    result: dict[int, list[dict[str, Any]]] = {}
    seen_case_ids: set[str] = set()
    for budget in BUDGETS:
        selected: list[dict[str, Any]] = []
        for (found_budget, _base_id), contexts in grouped.items():
            if found_budget != budget:
                continue
            require(set(contexts) == set(CONTEXTS), "prepared base lacks the four frozen contexts")
            selected.append(_stable_evaluation_case(contexts["original"]))
        selected.sort(key=lambda case: int(case["base_index"]))
        require(
            len(selected) == SPLITS[split]
            and [case["base_index"] for case in selected] == list(range(SPLITS[split]))
            and len({case["base_id"] for case in selected}) == len(selected),
            "prepared original base coverage differs",
        )
        current_case_ids = {case["id"] for case in selected}
        require(len(current_case_ids) == len(selected) and not (current_case_ids & seen_case_ids),
                "budget-specific case identities repeat")
        seen_case_ids.update(current_case_ids)
        reference = [case["base_id"] for case in selected]
        if result:
            first = next(iter(result.values()))
            require(reference == [case["base_id"] for case in first], "bases differ across evaluation lengths")
        result[budget] = selected
    return result


def hash_projection(*, split: str, materialized: Mapping[int, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Return an export-safe projection; private text/tokens are never included."""

    require(split in SPLITS and set(materialized) == set(BUDGETS), "materialized split inventory differs")
    rows = []
    for budget in BUDGETS:
        for case in materialized[budget]:
            rows.append({
                "budget": budget,
                "base_index": case["base_index"],
                "base_id_sha256": hashlib.sha256(str(case["base_id"]).encode()).hexdigest(),
                "case_id_sha256": hashlib.sha256(str(case["id"]).encode()).hexdigest(),
                "prepared_case_id_sha256": case["prepared_case_id_sha256"],
                "prepared_case_sha256": case["prepared_case_sha256"],
                "selected_question_sha256": case["selected_question_sha256"],
                "original_identity_sha256": case["original_identity_sha256"],
                "wrong_identity_sha256": case["wrong_identity_sha256"],
            })
    projection = {
        "schema_version": SCHEMA,
        "split": split,
        "bases": SPLITS[split],
        "budgets": list(BUDGETS),
        "selection_rule": "original-context/generator-selected-question",
        "model_outcomes_read": False,
        "evaluation_model_calls": 0,
        "private_case_text_or_tokens_in_projection": False,
        "rows": rows,
    }
    projection["rows_sha256"] = hash_json(rows)
    return projection


def write_new(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("x") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    path.chmod(0o400)


def write_private_cases(path: Path, materialized: Mapping[int, Sequence[Mapping[str, Any]]]) -> str:
    if path.exists():
        raise FileExistsError(path)
    with path.open("x") as stream:
        for budget in BUDGETS:
            for case in materialized[budget]:
                stream.write(json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    path.chmod(0o400)
    return sha(path)


def materialize_to_output(*, output: Path, split: str, rows: Sequence[Mapping[str, Any]], input_sha256: str) -> dict[str, Any]:
    """Write private selection plus hash-only projection and shared-base lock once."""

    if output.exists():
        raise FileExistsError(output)
    require(output.absolute() == output.resolve(), "new absolute materialization output is required")
    materialized = materialize_split(rows, split=split)
    projection = hash_projection(split=split, materialized=materialized)
    lock = evaluation.held_out_lock_payload(split=split, cases_by_budget=materialized)
    output.mkdir(mode=0o700)
    private = output / "private"
    private.mkdir(mode=0o700)
    try:
        private_hash = write_private_cases(private / f"{split}-evaluation-cases.jsonl", materialized)
        write_new(output / f"{split}-held-out-lock.json", lock)
        projection.update(
            source_private_cases_sha256=input_sha256,
            selected_private_cases_sha256=private_hash,
            held_out_lock_sha256=evaluation.hash_json(lock),
        )
        write_new(output / "projection.json", projection)
        terminal = {
            "schema_version": SCHEMA,
            "status": "materialized",
            "split": split,
            "source_private_cases_sha256": input_sha256,
            "selected_private_cases_sha256": private_hash,
            "projection_sha256": sha(output / "projection.json"),
            "held_out_lock_sha256": evaluation.hash_json(lock),
            "model_outcomes_read": False,
            "evaluation_model_calls": 0,
        }
        write_new(output / "DONE.json", terminal)
        return terminal
    except BaseException as error:
        write_new(output / "FAILED.json", {
            "schema_version": SCHEMA,
            "status": "failed",
            "error_type": type(error).__name__,
        })
        raise


def require_admitted_preparation(**_kwargs: Any) -> None:
    """A CLI must not read private cases until a reviewed admission call is supplied."""

    raise RuntimeError(
        "evaluation materialization needs the reviewed v4 preparation/freshness admission contract; refusing private-case input"
    )


def run(*, output: Path, split: str, prepared_cases: Path, **admission: Any) -> dict[str, Any]:
    """Fail closed pending explicit integration with the reviewed preparation verifier."""

    require_admitted_preparation(**admission)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SPLITS), required=True)
    parser.add_argument("--prepared-cases", type=Path, required=True)
    # Required evidence paths are explicit even while the reviewed cross-host
    # verifier integration is intentionally not yet frozen.
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--expected-auditor-sha256", required=True)
    parser.add_argument("--public-manifest", type=Path, required=True)
    parser.add_argument("--preparer", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-done", type=Path, required=True)
    parser.add_argument("--selection-reservation", type=Path, required=True)
    parser.add_argument("--selector-source", type=Path, required=True)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
