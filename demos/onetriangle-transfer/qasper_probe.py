#!/usr/bin/env python3
"""Run a frozen three-arm QASPER generalization probe through the public API."""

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
from onetriangle import Client
import qasper_data


ARMS = ("source_native", "mapped", "target_native")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def require_context_identity(
    source: dict[str, Any],
    native: dict[str, Any],
    mapped: dict[str, Any],
    context: str,
    expected_tokens: int,
    expected_token_sha256: str,
) -> None:
    context_sha256 = hashlib.sha256(context.encode()).hexdigest()
    if source.get("context_sha256") != context_sha256:
        raise AssertionError("source prefill context hash does not match frozen paper")
    if native.get("context_sha256") != context_sha256:
        raise AssertionError("target prefill context hash does not match frozen paper")
    if source.get("context_tokens") != expected_tokens:
        raise AssertionError("runtime context tokens differ from frozen tokenization")
    if native.get("context_tokens") != expected_tokens:
        raise AssertionError("source and target context token counts differ")
    token_hash = source.get("token_sha256")
    if token_hash != expected_token_sha256:
        raise AssertionError("runtime prefix token hash differs from frozen token IDs")
    if not token_hash or native.get("token_sha256") != token_hash:
        raise AssertionError("source and target canonical context tokens differ")
    if mapped.get("token_sha256") != token_hash:
        raise AssertionError("mapped cache token hash differs from source")


def require_suffix_identity(
    decode: dict[str, Any], question: dict[str, Any]
) -> None:
    if decode.get("query_tokens") != question["query_tokens"]:
        raise AssertionError("runtime query token count differs from frozen query")
    if decode.get("suffix_token_ids") != question["suffix_token_ids"]:
        raise AssertionError("runtime suffix token IDs differ from frozen suffix")
    if decode.get("suffix_token_sha256") != question["suffix_token_sha256"]:
        raise AssertionError("runtime suffix token hash differs from frozen suffix")
    lengths = decode.get("target_forward_lengths") or []
    if not lengths or lengths[0] != question["suffix_tokens"]:
        raise AssertionError("runtime first forward length differs from frozen suffix")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    typed: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
        typed[(row["arm"], row["score"]["chosen_reference_type"])].append(row)

    def metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "questions": 0,
                "answer_f1": 0.0,
                "normalized_exact": 0.0,
                "eos_rate": 0.0,
                "truncated": 0,
                "median_full_first_token_ms": None,
                "median_full_answer_ms": None,
            }
        return {
            "questions": len(items),
            "answer_f1": statistics.mean(
                item["score"]["answer_f1"] for item in items
            ),
            "normalized_exact": statistics.mean(
                item["score"]["normalized_exact"] for item in items
            ),
            "eos_rate": statistics.mean(item["eos"] for item in items),
            "truncated": sum(item["truncated"] for item in items),
            "median_full_first_token_ms": statistics.median(
                item["full_first_token_ms"] for item in items
            ),
            "median_full_answer_ms": statistics.median(
                item["full_answer_ms"] for item in items
            ),
        }

    return {
        "arms": [
            {"arm": arm, **metrics(grouped[arm])}
            for arm in ARMS
        ],
        "answer_types": [
            {"arm": arm, "answer_type": answer_type, **metrics(items)}
            for (arm, answer_type), items in sorted(typed.items())
        ],
        "notes": [
            "Primary quality is official normalized token Answer F1, maximized over human references.",
            "Normalized exact match, EOS, and truncation are retained separately and do not gate Answer F1.",
            "Answer-type denominators are prediction-selected by the official max-reference scorer and can differ across arms for mixed-type references.",
            "Timing is diagnostic only: complete first-token/full-answer values add arm preparation to decode timing; HTTP, model loading, and cross-process scheduling are excluded.",
            "All arms share one host and receiver GPUs, so these sequential timings are not independent deployment or concurrency measurements.",
        ],
    }


def coverage_report(
    rows: list[dict[str, Any]],
    preparations: list[dict[str, Any]],
    selection: dict[str, Any],
) -> dict[str, Any]:
    expected = {
        (paper["paper_id"], question["question_id"], arm)
        for paper in selection["papers"]
        for question in paper["questions"]
        for arm in ARMS
    }
    observed_list = [
        (row["paper_id"], row["question_id"], row["arm"]) for row in rows
    ]
    observed = set(observed_list)

    def records(items):
        return [
            {"paper_id": paper, "question_id": question, "arm": arm}
            for paper, question, arm in sorted(items)
        ]

    expected_papers = {paper["paper_id"] for paper in selection["papers"]}
    observed_papers = [item["paper_id"] for item in preparations]
    duplicate_rows = len(observed_list) - len(observed)
    return {
        "expected_case_arms": len(expected),
        "observed_case_arms": len(observed_list),
        "unique_observed_case_arms": len(observed),
        "missing_case_arms": records(expected - observed),
        "extra_case_arms": records(observed - expected),
        "duplicate_case_arms": duplicate_rows,
        "expected_preparations": len(expected_papers),
        "observed_preparations": len(observed_papers),
        "missing_preparation_papers": sorted(
            expected_papers - set(observed_papers)
        ),
        "duplicate_preparations": len(observed_papers) - len(set(observed_papers)),
        "complete": (
            observed == expected
            and duplicate_rows == 0
            and set(observed_papers) == expected_papers
            and len(observed_papers) == len(expected_papers)
        ),
    }


def validate_complete_coverage(
    rows: list[dict[str, Any]],
    preparations: list[dict[str, Any]],
    selection: dict[str, Any],
) -> None:
    coverage = coverage_report(rows, preparations, selection)
    if not coverage["complete"]:
        raise AssertionError(f"QASPER output coverage mismatch: {coverage}")
    for item in preparations:
        transfer = item["mapped_transfer"]
        if (
            transfer.get("target_prefill_tokens") != 0
            or transfer.get("target_forward_lengths") != []
            or transfer.get("mapper", {}).get("sha256")
            != qasper_data.MAPPER_SHA256
        ):
            raise AssertionError("QASPER mapped preparation lacks frozen zero-prefix evidence")


def _tokenizer(tokenizer: Any):
    def tokenize(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    return tokenize


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    payload = json.dumps(
        sorted(tokenizer.get_vocab().items()),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def prepare_data(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    train_path = Path(args.train)
    validation_path = Path(args.validation)
    scorer_path = Path(args.official_scorer)
    train_metadata = qasper_data.validate_parquet_source(
        train_path, qasper_data.TRAIN_PIN
    )
    validation_metadata = qasper_data.validate_parquet_source(
        validation_path, qasper_data.VALIDATION_PIN
    )
    scorer_metadata = qasper_data.validate_exact_file(
        scorer_path, qasper_data.SCORER_PIN
    )
    train_rows = qasper_data.load_validated_split(
        train_path, qasper_data.TRAIN_PIN
    )
    validation_rows = qasper_data.load_validated_split(
        validation_path, qasper_data.VALIDATION_PIN
    )
    tokenizer_snapshot = snapshot_download(
        qasper_data.SOURCE_MODEL_ID,
        revision=qasper_data.SOURCE_MODEL_REVISION,
        cache_dir=args.tokenizer_cache,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_snapshot,
        local_files_only=True,
    )
    tokenizer_metadata = {
        "model_id": qasper_data.SOURCE_MODEL_ID,
        "revision": qasper_data.SOURCE_MODEL_REVISION,
        "class": type(tokenizer).__name__,
        "vocab_sha256": _tokenizer_fingerprint(tokenizer),
    }
    selection = qasper_data.freeze_selection(
        train_rows,
        validation_rows,
        _tokenizer(tokenizer),
        train_metadata=train_metadata,
        validation_metadata=validation_metadata,
        scorer_metadata=scorer_metadata,
        tokenizer_metadata=tokenizer_metadata,
        papers=args.papers,
        questions_per_paper=args.questions_per_paper,
        max_context_tokens=args.max_context_tokens,
        response_budget=args.max_new_tokens,
        runtime_token_cap=args.runtime_token_cap,
    )
    qasper_data.validate_frozen_selection(
        selection, _tokenizer(tokenizer)
    )
    return selection


def run_data_only(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("refusing to overwrite an existing QASPER selection")
    selection = prepare_data(args)
    atomic_json(output, selection)
    return selection


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    if not args.selection or not args.selection_receipt:
        raise ValueError(
            "live QASPER evaluation requires --selection and --selection-receipt"
        )
    selection_path = Path(args.selection)
    receipt_path = Path(args.selection_receipt)
    receipt = qasper_data.validate_selection_receipt(
        selection_path, receipt_path
    )
    selection = json.loads(selection_path.read_text())
    qasper_data.validate_frozen_selection(
        selection,
        expected_semantic_sha256=qasper_data.EXPECTED_SELECTION_SEMANTIC_SHA256,
    )
    if args.max_new_tokens != selection["constraints"]["response_budget"]:
        raise ValueError("live response budget must equal the frozen selection budget")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("refusing to overwrite an existing QASPER evaluation")
    registry = benchmark.fetch_registry(args.base_url)
    identities = benchmark.validate_registry(registry)
    client = Client(args.base_url, timeout=args.timeout)
    rows: list[dict[str, Any]] = []
    preparations: list[dict[str, Any]] = []
    provenance = {
        "schema": "onetriangle.qasper-probe.v2",
        "selection_path": str(selection_path),
        "selection_receipt_path": str(receipt_path),
        "selection_receipt": receipt,
        "selection_semantic_sha256": selection["selection_semantic_sha256"],
        "selection_file_sha256": qasper_data.file_metadata(selection_path)["sha256"],
        "dataset_revision": qasper_data.DATASET_REVISION,
        "official_scorer_url": qasper_data.OFFICIAL_SCORER_URL,
        "score_definition": "official normalized token Answer F1, max over human references",
        "model_registry": registry,
        "validated_identities": identities,
        "mapper_sha256": qasper_data.MAPPER_SHA256,
        "thinking": False,
        "decoding": "greedy",
        "max_new_tokens": args.max_new_tokens,
        "test_split_accessed": False,
        "started": time.time(),
    }

    def save(status: str, error: str | None = None) -> None:
        coverage = coverage_report(rows, preparations, selection)
        evaluable = status == "complete" and coverage["complete"]
        artifact = {
            "status": status,
            "evaluable": evaluable,
            "provenance": provenance,
            "coverage": coverage,
            "summary": summarize(rows) if evaluable else None,
            "partial_diagnostics": summarize(rows) if rows and not evaluable else None,
            "preparations": preparations,
            "rows": rows,
        }
        if error is not None:
            artifact["error"] = error
        atomic_json(output, artifact)

    try:
        for paper_index, paper in enumerate(selection["papers"]):
            handles: list[dict[str, Any]] = []
            try:
                if paper_index % 2:
                    native = client.prefill("qwen3-32b", paper["context"])
                    benchmark.require_prefill_evidence(native)
                    handles.append(native)
                source = client.prefill("qwen3-8b", paper["context"])
                benchmark.require_prefill_evidence(source)
                handles.append(source)
                mapped = client.transfer(source, "qwen3-32b", mode="mapped")
                digest = benchmark.require_mapped_transfer(
                    mapped, qasper_data.MAPPER_SHA256
                )
                if digest != qasper_data.MAPPER_SHA256:
                    raise AssertionError("runtime mapper differs from frozen V4 mapper")
                handles.append(mapped)
                if not paper_index % 2:
                    native = client.prefill("qwen3-32b", paper["context"])
                    benchmark.require_prefill_evidence(native)
                    handles.append(native)
                require_context_identity(
                    source,
                    native,
                    mapped,
                    paper["context"],
                    paper["prefix_tokens"],
                    paper["prefix_token_sha256"],
                )
                preparation_order = (
                    "target_native_then_source_mapped"
                    if paper_index % 2
                    else "source_mapped_then_target_native"
                )
                preparations.append(
                    {
                        "paper_id": paper["paper_id"],
                        "context_sha256": paper["context_sha256"],
                        "context_chars": paper["context_chars"],
                        "prefix_tokens": paper["prefix_tokens"],
                        "prefix_token_sha256": paper["prefix_token_sha256"],
                        "preparation_order": preparation_order,
                        "source_prefill": source,
                        "target_prefill": native,
                        "mapped_transfer": mapped,
                    }
                )
                prepared = {
                    "source_native": (source, source["prefill_ms"], 0.0),
                    "mapped": (mapped, source["prefill_ms"], mapped["transfer_ms"]),
                    "target_native": (native, native["prefill_ms"], 0.0),
                }
                for question_index, question in enumerate(paper["questions"]):
                    offset = (paper_index + question_index) % len(ARMS)
                    decode_order = list(ARMS[offset:] + ARMS[:offset])
                    for arm in decode_order:
                        cache, prefill_ms, transfer_ms = prepared[arm]
                        decode = client.decode(
                            cache,
                            question["query"],
                            max_new_tokens=args.max_new_tokens,
                            thinking=False,
                        )
                        benchmark.require_decode_evidence(decode)
                        require_suffix_identity(decode, question)
                        score = qasper_data.score_prediction(
                            decode["text"], question["references"]
                        )
                        rows.append(
                            {
                                "paper_id": paper["paper_id"],
                                "paper_title": paper["title"],
                                "selection_rank": paper["selection_rank"],
                                "context_sha256": paper["context_sha256"],
                                "context_chars": paper["context_chars"],
                                "prefix_tokens": source["context_tokens"],
                                "question_index": question_index,
                                "question_id": question["question_id"],
                                "question": question["question"],
                                "query": question["query"],
                                "frozen_query_tokens": question["query_tokens"],
                                "runtime_query_tokens": decode["query_tokens"],
                                "frozen_query_token_ids": question[
                                    "query_token_ids"
                                ],
                                "frozen_query_token_sha256": question[
                                    "query_token_sha256"
                                ],
                                "frozen_suffix_token_ids": question[
                                    "suffix_token_ids"
                                ],
                                "frozen_suffix_token_sha256": question[
                                    "suffix_token_sha256"
                                ],
                                "references": question["references"],
                                "arm": arm,
                                "prediction": decode["text"],
                                "score": score,
                                "eos": decode["finish_reason"] == "eos",
                                "truncated": decode["finish_reason"] == "length",
                                "source_prefill_ms": source["prefill_ms"],
                                "target_prefill_ms": native["prefill_ms"],
                                "arm_prefill_ms": prefill_ms,
                                "transfer_ms": transfer_ms,
                                "receiver_first_token_ms": decode["first_token_ms"],
                                "full_first_token_ms": prefill_ms
                                + transfer_ms
                                + decode["first_token_ms"],
                                "full_answer_ms": prefill_ms
                                + transfer_ms
                                + decode["decode_ms"],
                                "preparation_order": preparation_order,
                                "decode_order": decode_order,
                                "decode": decode,
                            }
                        )
                save("running")
                print(
                    json.dumps(
                        {
                            "stage": "qasper_probe",
                            "paper": paper_index + 1,
                            "total": len(selection["papers"]),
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
                        f"failed to delete {len(cleanup_errors)} QASPER caches"
                    ) from cleanup_errors[0]
        validate_complete_coverage(rows, preparations, selection)
        provenance["completed"] = time.time()
        save("complete")
        return json.loads(output.read_text())
    except Exception as error:
        save("failed", f"{type(error).__name__}: {error}")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection")
    parser.add_argument("--selection-receipt")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--train")
    parser.add_argument("--validation")
    parser.add_argument("--official-scorer")
    parser.add_argument("--train-url")
    parser.add_argument("--validation-url")
    parser.add_argument("--tokenizer-cache")
    parser.add_argument("--papers", type=int, default=qasper_data.DEFAULT_PAPERS)
    parser.add_argument(
        "--questions-per-paper",
        type=int,
        default=qasper_data.DEFAULT_QUESTIONS_PER_PAPER,
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=qasper_data.DEFAULT_MAX_CONTEXT_TOKENS,
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=qasper_data.DEFAULT_RESPONSE_BUDGET,
    )
    parser.add_argument(
        "--runtime-token-cap",
        type=int,
        default=qasper_data.DEFAULT_RUNTIME_TOKEN_CAP,
    )
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.data_only:
        required = {
            "--train": args.train,
            "--validation": args.validation,
            "--official-scorer": args.official_scorer,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            parser.error(f"--data-only requires {', '.join(missing)}")
    elif not args.selection or not args.selection_receipt:
        parser.error("live evaluation requires --selection and --selection-receipt")
    if args.max_new_tokens != qasper_data.DEFAULT_RESPONSE_BUDGET:
        parser.error("QASPER evaluation is frozen to a 1024-token response budget")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.data_only:
        run_data_only(arguments)
    else:
        run_probe(arguments)
