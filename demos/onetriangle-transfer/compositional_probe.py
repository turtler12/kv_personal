#!/usr/bin/env python3
"""Frozen-mapper probe for novel cross-record operational questions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time
from typing import Any

import benchmark
import dataset_v3
from onetriangle import Client


DEFAULT_SEED = 20261004
DEFAULT_DOCUMENTS = 32
MAX_QUERY_WORDS = 48


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _context_facts(context: str) -> dict[str, dict[str, Any]]:
    """Independently recover evaluated fields from rendered record blocks."""
    result: dict[str, dict[str, Any]] = {}
    for block in context.split("\n\n"):
        service_match = re.search(r"Service ([\w-]+) is tracked under project", block)
        owner_match = re.search(r"Accountability: (.+?) owns this service", block)
        capacity_match = re.search(
            r"Capacity reservation: primary=(\d+) units; standby=(\d+) units", block
        )
        if service_match and owner_match and capacity_match:
            service = service_match.group(1)
            result[service] = {
                "owner": owner_match.group(1),
                "primary_capacity": int(capacity_match.group(1)),
                "standby_capacity": int(capacity_match.group(2)),
            }
    return result


def _answer_from_context(context: str, question: dict[str, Any]) -> str:
    facts = _context_facts(context)
    services = question["services"]
    if any(service not in facts for service in services):
        raise ValueError("question references a service absent from rendered context")
    totals = {
        service: facts[service]["primary_capacity"]
        + facts[service]["standby_capacity"]
        for service in services
    }
    if question["category"] == "multi_service_capacity_sum":
        return str(sum(totals.values()))
    if question["category"] == "largest_total_capacity_owner":
        largest = max(totals.values())
        winners = [service for service, total in totals.items() if total == largest]
        if len(winners) != 1:
            raise ValueError("largest-capacity question has a tie")
        return facts[winners[0]]["owner"]
    raise ValueError(f"unknown category: {question['category']}")


def _strict_suffix() -> str:
    return "Your entire response must be exactly the requested value."


def _make_document(index: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + index * 1_000_003)
    # A distant train-namespace index plus a new seed avoids every sealed record,
    # while retaining the operational format used to train the frozen mapper.
    base_index = 80_000 + index * 17
    facts = [
        dataset_v3._facts("train", base_index + offset, rng, distractor=offset)
        for offset in range(8)
    ]
    unique_totals: list[dict[str, Any]] = []
    seen_totals: set[int] = set()
    for item in facts:
        total = item["primary_capacity"] + item["standby_capacity"]
        if total not in seen_totals:
            seen_totals.add(total)
            unique_totals.append(item)
    if len(unique_totals) < 3:
        # Deterministic retry is extraordinarily rare, but ties must never leak.
        return _make_document(index, seed + 97_409)
    selected = unique_totals[:3]
    remaining = [item for item in facts if item not in selected]
    context = dataset_v3._render_context(
        selected[0], selected[1:] + remaining[:2], rng, target_tokens=512
    )
    sum_count = 2 + index % 2
    sum_services = [item["service"] for item in selected[:sum_count]]
    largest_services = [item["service"] for item in selected]
    questions = [
        {
            "category": "multi_service_capacity_sum",
            "services": sum_services,
            "query": (
                f"Across services {', '.join(sum_services)}, add every primary and standby "
                f"capacity. Return only the integer. {_strict_suffix()}"
            ),
        },
        {
            "category": "largest_total_capacity_owner",
            "services": largest_services,
            "query": (
                f"Among services {', '.join(largest_services)}, which has the largest primary-plus-standby "
                f"capacity? Return only that service's owner name. {_strict_suffix()}"
            ),
        },
    ]
    for question in questions:
        if len(question["query"].split()) > MAX_QUERY_WORDS:
            raise AssertionError("probe query exceeds the 48-word prompt budget")
        question["answer"] = _answer_from_context(context, question)

    hidden = {item["service"]: item for item in selected}
    # Cross-check helper-derived facts against an independent parse of the exact
    # rendered text. Hidden source facts are intentionally not returned.
    parsed = _context_facts(context)
    for service, item in hidden.items():
        expected_total = item["primary_capacity"] + item["standby_capacity"]
        observed_total = (
            parsed[service]["primary_capacity"] + parsed[service]["standby_capacity"]
        )
        if expected_total != observed_total or item["owner"] != parsed[service]["owner"]:
            raise AssertionError("rendered context does not preserve private ground truth")
    signature = hashlib.sha256(
        _canonical_json({"context": context, "questions": questions}).encode()
    ).hexdigest()
    return {
        "id": f"compositional-{index + 1:03d}-{signature[:10]}",
        "context": context,
        "questions": questions,
    }


def build_probe(documents: int = DEFAULT_DOCUMENTS, seed: int = DEFAULT_SEED):
    if documents <= 0:
        raise ValueError("documents must be positive")
    corpus = [_make_document(index, seed) for index in range(documents)]
    if len({doc["id"] for doc in corpus}) != documents:
        raise AssertionError("probe document IDs are not unique")
    return corpus


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    arms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["arm"], row["category"])].append(row)
        arms[row["arm"]].append(row)

    def metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "passed": sum(item["correct"] for item in items),
            "total": len(items),
            "accuracy": statistics.mean(item["correct"] for item in items),
            "strict_accuracy": statistics.mean(
                item["strict_correct"] for item in items
            ),
            "median_full_first_token_ms": statistics.median(
                item["full_first_token_ms"] for item in items
            ),
        }

    return {
        "arms": [dict(arm=arm, **metrics(items)) for arm, items in sorted(arms.items())],
        "categories": [
            dict(arm=arm, category=category, **metrics(items))
            for (arm, category), items in sorted(grouped.items())
        ],
    }


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    documents = build_probe(args.documents, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("refusing to overwrite an existing compositional probe")
    registry = benchmark.fetch_registry(args.base_url)
    identities = benchmark.validate_registry(registry)
    client = Client(args.base_url, timeout=900)
    rows: list[dict[str, Any]] = []
    provenance = {
        "schema": "onetriangle.compositional-probe.v1",
        "seed": args.seed,
        "documents": len(documents),
        "queries_per_document": 2,
        "query_types": [
            "multi_service_capacity_sum",
            "largest_total_capacity_owner",
        ],
        "max_new_tokens": args.max_new_tokens,
        "selection_policy": "frozen mapper; no tuning or checkpoint selection",
        "score_definition": "whitespace-normalized exact match and EOS",
        "strict_score_retained": True,
        "model_registry": registry,
        "validated_identities": identities,
        "started": time.time(),
    }

    def save(status: str, error: str | None = None) -> None:
        artifact = {
            "status": status,
            "provenance": provenance,
            "summary": summarize(rows) if rows else {"arms": [], "categories": []},
            "rows": rows,
        }
        if error is not None:
            artifact["error"] = error
        atomic_json(output, artifact)

    mapper_sha256: str | None = None
    try:
        for document_index, document in enumerate(documents):
            handles: list[dict[str, Any]] = []
            try:
                # Alternate heavyweight native preparation order by document.
                if document_index % 2:
                    native = client.prefill("qwen3-32b", document["context"])
                    benchmark.require_prefill_evidence(native)
                    handles.append(native)
                source = client.prefill("qwen3-8b", document["context"])
                benchmark.require_prefill_evidence(source)
                handles.append(source)
                mapped = client.transfer(source, "qwen3-32b", mode="mapped")
                mapper_sha256 = benchmark.require_mapped_transfer(
                    mapped, mapper_sha256
                )
                provenance["mapper_sha256"] = mapper_sha256
                handles.append(mapped)
                if not document_index % 2:
                    native = client.prefill("qwen3-32b", document["context"])
                    benchmark.require_prefill_evidence(native)
                    handles.append(native)

                prepared = {
                    "source_native": (source, source["prefill_ms"], 0.0),
                    "mapped": (
                        mapped,
                        source["prefill_ms"],
                        mapped["transfer_ms"],
                    ),
                    "target_native": (native, native["prefill_ms"], 0.0),
                }
                arm_order = list(prepared)
                offset = document_index % len(arm_order)
                arm_order = arm_order[offset:] + arm_order[:offset]
                for question_index, question in enumerate(document["questions"]):
                    for arm in arm_order:
                        cache, prefill_ms, transfer_ms = prepared[arm]
                        decode = client.decode(
                            cache,
                            question["query"],
                            max_new_tokens=args.max_new_tokens,
                        )
                        benchmark.require_decode_evidence(decode)
                        rows.append(
                            {
                                "document_id": document["id"],
                                "question_index": question_index,
                                "category": question["category"],
                                "services": question["services"],
                                "query": question["query"],
                                "answer": question["answer"],
                                "arm": arm,
                                "correct": benchmark.correct_answer(
                                    decode, question["answer"]
                                ),
                                "strict_correct": benchmark.strict_answer(
                                    decode, question["answer"]
                                ),
                                "context_tokens": source["context_tokens"],
                                "source_prefill_ms": source["prefill_ms"],
                                "target_prefill_ms": native["prefill_ms"],
                                "arm_prefill_ms": prefill_ms,
                                "transfer_ms": transfer_ms,
                                "full_first_token_ms": prefill_ms
                                + transfer_ms
                                + decode["first_token_ms"],
                                "preparation_order": (
                                    "target_native_then_source_mapped"
                                    if document_index % 2
                                    else "source_mapped_then_target_native"
                                ),
                                "decode_order": arm_order,
                                "decode": decode,
                            }
                        )
                save("running")
                print(
                    json.dumps(
                        {
                            "stage": "compositional_probe",
                            "document": document_index + 1,
                            "total": len(documents),
                        }
                    ),
                    flush=True,
                )
            finally:
                cleanup_errors = []
                for handle in reversed(handles):
                    try:
                        client.delete(handle)
                    except Exception as error:  # cleanup must fail closed
                        cleanup_errors.append(error)
                if cleanup_errors:
                    raise RuntimeError(
                        f"failed to delete {len(cleanup_errors)} probe caches"
                    ) from cleanup_errors[0]
        provenance["completed"] = time.time()
        save("complete")
        return json.loads(output.read_text())
    except Exception as error:
        save("failed", f"{type(error).__name__}: {error}")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", required=True, help="Path to compositional.json")
    parser.add_argument("--documents", type=int, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 48:
        parser.error("--max-new-tokens must be between 1 and 48")
    return args


if __name__ == "__main__":
    run(parse_args())
