#!/usr/bin/env python3
"""Explore explicit Qwen thinking on frozen-V4 cross-record questions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any

import benchmark
import compositional_probe
from onetriangle import Client


DEFAULT_SEED = 20261004
CORPUS_DOCUMENTS = 32
SELECTED_DOCUMENTS = 4
MAX_NEW_TOKENS = 1024
THINK_END = "</think>"
V4_MAPPER_SHA256 = "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"


def parse_final_content(text: str) -> dict[str, Any]:
    """Split one explicit thinking block without searching it for an answer."""
    delimiter_count = text.count(THINK_END)
    if delimiter_count != 1:
        return {
            "valid_delimiter": False,
            "delimiter_count": delimiter_count,
            "reasoning_text": None,
            "final_text": None,
        }
    reasoning, final = text.split(THINK_END, 1)
    return {
        "valid_delimiter": True,
        "delimiter_count": 1,
        "reasoning_text": reasoning,
        "final_text": final.strip(),
    }


def score_decode(decode: dict[str, Any], answer: str) -> dict[str, Any]:
    parsed = parse_final_content(str(decode["text"]))
    eos = decode.get("finish_reason") == "eos"
    final_text = parsed["final_text"]
    return {
        **parsed,
        "eos": eos,
        "truncated": decode.get("finish_reason") == "length",
        "raw_exact_eos": str(decode["text"]).strip() == answer.strip() and eos,
        "parsed_final_exact_eos": (
            parsed["valid_delimiter"]
            and isinstance(final_text, str)
            and final_text == answer.strip()
            and eos
        ),
    }


def require_context_hashes(
    source: dict[str, Any],
    native: dict[str, Any],
    mapped: dict[str, Any],
    context: str,
) -> None:
    context_sha256 = hashlib.sha256(context.encode()).hexdigest()
    if source.get("context_sha256") != context_sha256:
        raise AssertionError("source prefill context hash does not match probe context")
    if native.get("context_sha256") != context_sha256:
        raise AssertionError("native prefill context hash does not match probe context")
    token_sha256 = source.get("token_sha256")
    if not token_sha256 or native.get("token_sha256") != token_sha256:
        raise AssertionError("source and native canonical token hashes differ")
    if mapped.get("token_sha256") != token_sha256:
        raise AssertionError("mapped cache token hash differs from source prefill")


def build_documents(seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    # Build the canonical 32-document corpus first. Calling build_probe(4)
    # directly is intentionally avoided so selection cannot drift by count.
    corpus = compositional_probe.build_probe(CORPUS_DOCUMENTS, seed)
    selected = corpus[:SELECTED_DOCUMENTS]
    documents = []
    for document in selected:
        questions = []
        for question_index, question in enumerate(document["questions"]):
            questions.append(
                {
                    **question,
                    "question_id": (
                        f"{document['id']}:q{question_index}:{question['category']}"
                    ),
                }
            )
        documents.append({**document, "questions": questions})
    return documents


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    categories: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        arms[row["arm"]].append(row)
        categories[(row["arm"], row["category"])].append(row)

    def metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "total": len(items),
            "parsed_final_passed": sum(
                item["score"]["parsed_final_exact_eos"] for item in items
            ),
            "parsed_final_accuracy": statistics.mean(
                item["score"]["parsed_final_exact_eos"] for item in items
            ),
            "raw_exact_passed": sum(item["score"]["raw_exact_eos"] for item in items),
            "raw_exact_accuracy": statistics.mean(
                item["score"]["raw_exact_eos"] for item in items
            ),
            "valid_delimiters": sum(
                item["score"]["valid_delimiter"] for item in items
            ),
            "eos": sum(item["score"]["eos"] for item in items),
            "truncations": sum(item["score"]["truncated"] for item in items),
            "median_generated_tokens": statistics.median(
                item["decode"]["generated_tokens"] for item in items
            ),
            "median_full_first_token_ms": statistics.median(
                item["full_first_token_ms"] for item in items
            ),
        }

    return {
        "arms": [dict(arm=arm, **metrics(items)) for arm, items in sorted(arms.items())],
        "categories": [
            dict(arm=arm, category=category, **metrics(items))
            for (arm, category), items in sorted(categories.items())
        ],
    }


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    documents = build_documents(args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("refusing to overwrite an existing thinking probe")
    registry = benchmark.fetch_registry(args.base_url)
    identities = benchmark.validate_registry(registry)
    client = Client(args.base_url, timeout=1800)
    rows: list[dict[str, Any]] = []
    dataset = {
        "seed": args.seed,
        "generated_documents": CORPUS_DOCUMENTS,
        "selection": "first four documents after generating the canonical 32-document corpus",
        "selected_documents": documents,
    }
    provenance = {
        "schema": "onetriangle.thinking-probe.v1",
        "mapper_label": "V4",
        "mapper_sha256": args.mapper_sha256,
        "dataset_sha256": hashlib.sha256(
            json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "documents": len(documents),
        "questions": sum(len(document["questions"]) for document in documents),
        "arms": ["source_native", "mapped", "target_native"],
        "thinking": True,
        "max_new_tokens": MAX_NEW_TOKENS,
        "score_definition": (
            "exact final content after exactly one literal </think> delimiter, "
            "with whitespace stripped and EOS required"
        ),
        "raw_score_retained": True,
        "selection_policy": "frozen V4 mapper; no training, tuning, or checkpoint selection",
        "model_registry": registry,
        "validated_identities": identities,
        "started": time.time(),
    }

    def save(status: str, error: str | None = None) -> None:
        artifact = {
            "status": status,
            "provenance": provenance,
            "dataset": dataset,
            "summary": summarize(rows) if rows else {"arms": [], "categories": []},
            "rows": rows,
        }
        if error is not None:
            artifact["error"] = error
        atomic_json(output, artifact)

    try:
        for document_index, document in enumerate(documents):
            handles: list[dict[str, Any]] = []
            try:
                if document_index % 2:
                    native = client.prefill("qwen3-32b", document["context"])
                    benchmark.require_prefill_evidence(native)
                    handles.append(native)
                source = client.prefill("qwen3-8b", document["context"])
                benchmark.require_prefill_evidence(source)
                handles.append(source)
                mapped = client.transfer(source, "qwen3-32b", mode="mapped")
                observed_mapper = benchmark.require_mapped_transfer(
                    mapped, args.mapper_sha256
                )
                if observed_mapper != args.mapper_sha256:
                    raise AssertionError("thinking probe did not use the frozen V4 mapper")
                handles.append(mapped)
                if not document_index % 2:
                    native = client.prefill("qwen3-32b", document["context"])
                    benchmark.require_prefill_evidence(native)
                    handles.append(native)
                require_context_hashes(source, native, mapped, document["context"])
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
                for question in document["questions"]:
                    for arm in arm_order:
                        cache, prefill_ms, transfer_ms = prepared[arm]
                        decode = client.decode(
                            cache,
                            question["query"],
                            max_new_tokens=MAX_NEW_TOKENS,
                            thinking=True,
                        )
                        benchmark.require_decode_evidence(decode)
                        if decode.get("thinking") is not True:
                            raise AssertionError(
                                "decode response did not confirm thinking mode"
                            )
                        score = score_decode(decode, question["answer"])
                        rows.append(
                            {
                                "document_id": document["id"],
                                "question_id": question["question_id"],
                                "category": question["category"],
                                "services": question["services"],
                                "query": question["query"],
                                "answer": question["answer"],
                                "arm": arm,
                                "thinking": True,
                                "max_new_tokens": MAX_NEW_TOKENS,
                                "score": score,
                                "context_tokens": source["context_tokens"],
                                "source_prefill_ms": source["prefill_ms"],
                                "target_prefill_ms": native["prefill_ms"],
                                "arm_prefill_ms": prefill_ms,
                                "transfer_ms": transfer_ms,
                                "full_first_token_ms": prefill_ms
                                + transfer_ms
                                + decode["first_token_ms"],
                                "decode_order": arm_order,
                                "decode": decode,
                            }
                        )
                save("running")
                print(
                    json.dumps(
                        {
                            "stage": "thinking_probe",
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
                    except Exception as error:
                        cleanup_errors.append(error)
                if cleanup_errors:
                    raise RuntimeError(
                        f"failed to delete {len(cleanup_errors)} thinking-probe caches"
                    ) from cleanup_errors[0]
        provenance["completed"] = time.time()
        save("complete")
        return json.loads(output.read_text())
    except Exception as error:
        save("failed", f"{type(error).__name__}: {error}")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8766")
    parser.add_argument("--output", required=True, help="Path to thinking-probe.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--mapper-sha256", default=V4_MAPPER_SHA256)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
