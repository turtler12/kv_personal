#!/usr/bin/env python3
"""Compare full and externally compressed long prompts over streaming chat.

Input is JSONL with ``context``, ``query``, and ``expected_answer`` fields. Each
case must also provide ``compressed_context`` (configurable) or be processed by
an importable compressor callable. The compressor is deliberately outside the
server request so its selector latency is visible rather than hidden in TTFT.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import string
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from benchmark_openai_sse import _token_count, sha256_text, stream_request, summary

Compressor = Callable[..., str]
RequestFn = Callable[..., dict[str, Any]]


def normalize_answer(text: str) -> str:
    """Apply the standard English QA normalization used by LongBench/SQuAD."""
    lowered = text.lower()
    without_punctuation = "".join(character for character in lowered if character not in string.punctuation)
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def token_f1(prediction: str, references: list[str]) -> float:
    """Return maximum normalized token F1 against any accepted reference."""
    prediction_tokens = normalize_answer(prediction).split()
    best = 0.0
    for reference in references:
        reference_tokens = normalize_answer(reference).split()
        if not prediction_tokens or not reference_tokens:
            score = float(prediction_tokens == reference_tokens)
        else:
            overlap = sum((Counter(prediction_tokens) & Counter(reference_tokens)).values())
            if not overlap:
                score = 0.0
            else:
                precision = overlap / len(prediction_tokens)
                recall = overlap / len(reference_tokens)
                score = 2.0 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


def contains_reference(prediction: str, references: list[str]) -> bool:
    normalized_prediction = normalize_answer(prediction)
    return any(
        normalized_reference and normalized_reference in normalized_prediction
        for normalized_reference in map(normalize_answer, references)
    )


def load_cases(path: Path, compressed_field: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(case, dict):
                raise ValueError(f"{path}:{line_number}: case must be an object")
            missing = [key for key in ("context", "query", "expected_answer") if not isinstance(case.get(key), str)]
            if missing:
                raise ValueError(f"{path}:{line_number}: string field(s) required: {', '.join(missing)}")
            if compressed_field in case and not isinstance(case[compressed_field], str):
                raise ValueError(f"{path}:{line_number}: {compressed_field} must be a string")
            normalized = dict(case)
            normalized["case_id"] = str(case.get("case_id", line_number - 1))
            cases.append(normalized)
    if not cases:
        raise ValueError(f"{path}: no cases")
    return cases


def load_callable(spec: str) -> Compressor:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("compressor must use MODULE:CALLABLE syntax")
    value: Any = importlib.import_module(module_name)
    for component in attribute.split("."):
        value = getattr(value, component)
    if not callable(value):
        raise TypeError(f"{spec} is not callable")
    return value


def select_compressed_context(
    case: dict[str, Any], compressed_field: str, compressor: Compressor | None, clock: Callable[[], float]
) -> tuple[str, float]:
    if compressed_field in case:
        selector = case.get("selector") or {}
        compression = case.get("compression") or {}
        latency = selector.get("latency_ms", compression.get("selector_latency_ms", 0.0))
        return case[compressed_field], float(latency)
    if compressor is None:
        raise ValueError(f"case {case['case_id']!r} has no {compressed_field!r} and no compressor was configured")
    started = clock()
    parameters = inspect.signature(compressor).parameters
    if len(parameters) >= 3:
        selected = compressor(case["context"], case["query"], case)
    elif len(parameters) == 2:
        selected = compressor(case["context"], case["query"])
    else:
        selected = compressor(case["context"])
    elapsed_ms = (clock() - started) * 1000.0
    if not isinstance(selected, str):
        raise TypeError("compressor must return a string")
    return selected, elapsed_ms


def build_payload(args: argparse.Namespace, context: str, query: str, salt: str) -> dict[str, Any]:
    return {
        "model": args.model,
        "messages": [
            {"role": "system", "content": args.system_prompt},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{query}\n\nReturn only the short answer.",
            },
        ],
        "temperature": 0,
        "seed": args.seed,
        "max_tokens": args.output_cap,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": salt,
    }


def _paired_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row["full"].get("ok") and row["compressed"].get("ok")]

    def deltas(metric: str) -> dict[str, float | int] | None:
        return summary(
            float(row["compressed"][metric]) - float(row["full"][metric])
            for row in successful
            if row["full"].get(metric) is not None and row["compressed"].get(metric) is not None
        )

    def ratios(metric: str) -> dict[str, float | int] | None:
        values = []
        for row in successful:
            if row["full"].get(metric) is None or row["compressed"].get(metric) is None:
                continue
            denominator = float(row["full"][metric])
            if denominator:
                values.append(float(row["compressed"][metric]) / denominator)
        return summary(values)

    return {
        "pair_count": len(rows),
        "successful_pair_count": len(successful),
        "full_vs_compressed_agreement_count": sum(row["full_vs_compressed_agreement"] for row in successful),
        "both_exact_expected_count": sum(row["full"]["exact_expected"] and row["compressed"]["exact_expected"] for row in successful),
        "full_contains_reference_count": sum(row["full"]["contains_reference"] for row in successful),
        "compressed_contains_reference_count": sum(row["compressed"]["contains_reference"] for row in successful),
        "full_token_f1": summary(float(row["full"]["token_f1"]) for row in successful),
        "compressed_token_f1": summary(float(row["compressed"]["token_f1"]) for row in successful),
        "selector_latency_ms": summary(float(row["selector_latency_ms"]) for row in rows),
        "compressed_minus_full": {
            metric: deltas(metric)
            for metric in ("prompt_tokens", "ttft_ms", "wall_ms", "effective_ttft_ms", "effective_wall_ms")
        },
        "compressed_over_full": {
            metric: ratios(metric)
            for metric in ("prompt_tokens", "ttft_ms", "wall_ms", "effective_ttft_ms", "effective_wall_ms")
        },
    }


def run_benchmark(
    args: argparse.Namespace,
    *,
    request_fn: RequestFn = stream_request,
    compressor: Compressor | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    cases = load_cases(args.cases, args.compressed_field)
    if compressor is None and args.compressor:
        compressor = load_callable(args.compressor)
    token = args.bearer_token or (os.environ.get(args.bearer_token_env) if args.bearer_token_env else None)
    run_id = args.run_id or uuid.uuid4().hex
    pairs: list[dict[str, Any]] = []

    def run_arm(case: dict[str, Any], context: str, references: list[str], salt: str) -> dict[str, Any]:
        arm_row: dict[str, Any] = {"ok": False, "cache_salt": salt, "input_sha256": sha256_text(context)}
        try:
            arm_row.update(request_fn(
                args.endpoint, build_payload(args, context, case["query"], salt),
                timeout_seconds=args.timeout_seconds, bearer_token=token,
            ))
            arm_row["prompt_tokens"] = _token_count(arm_row.get("usage"), "prompt_tokens")
            arm_row["exact_expected"] = arm_row["response_text"] == case["expected_answer"]
            arm_row["contains_reference"] = contains_reference(arm_row["response_text"], references)
            arm_row["token_f1"] = token_f1(arm_row["response_text"], references)
            arm_row["ok"] = True
            arm_row["error"] = None
        except Exception as exc:
            arm_row["error"] = {"type": type(exc).__name__, "message": str(exc)}
        return arm_row

    def finish_pair(pair: dict[str, Any]) -> None:
        selector_ms = pair["selector_latency_ms"]
        pair["full_vs_compressed_agreement"] = bool(
            pair["full"]["ok"] and pair["compressed"]["ok"]
            and pair["full"]["response_text"] == pair["compressed"]["response_text"]
        )
        if pair["compressed"].get("ttft_ms") is not None:
            pair["compressed"]["effective_ttft_ms"] = float(pair["compressed"]["ttft_ms"]) + selector_ms
        if pair["compressed"].get("wall_ms") is not None:
            pair["compressed"]["effective_wall_ms"] = float(pair["compressed"]["wall_ms"]) + selector_ms
        pair["full"]["effective_ttft_ms"] = pair["full"].get("ttft_ms")
        pair["full"]["effective_wall_ms"] = pair["full"].get("wall_ms")

    for repetition in range(args.repetitions):
        repetition_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        for case_index, case in enumerate(cases):
            compressed, selector_ms = select_compressed_context(case, args.compressed_field, compressor, clock)
            references = [str(answer) for answer in case.get("answers", [case["expected_answer"]])]
            pair: dict[str, Any] = {
                "case_id": case["case_id"], "case_index": case_index, "repetition": repetition,
                "selector_latency_ms": selector_ms,
                "dataset": case.get("dataset"),
                "references": references,
            }
            if args.concurrency == 1:
                for arm, context in (("full", case["context"]), ("compressed", compressed)):
                    salt = f"external-compression:{run_id}:{repetition}:{case_index}:{arm}:{uuid.uuid4().hex}"
                    pair[arm] = run_arm(case, context, references, salt)
                finish_pair(pair)
                pairs.append(pair)
            else:
                repetition_pairs.append((pair, case, compressed))
        if args.concurrency > 1:
            for arm in ("full", "compressed"):
                with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                    futures = []
                    for pair, case, compressed in repetition_pairs:
                        context = case["context"] if arm == "full" else compressed
                        salt = f"external-compression:{run_id}:{repetition}:{pair['case_index']}:{arm}:{uuid.uuid4().hex}"
                        futures.append(executor.submit(run_arm, case, context, pair["references"], salt))
                    for (pair, _, _), future in zip(repetition_pairs, futures):
                        pair[arm] = future.result()
            for pair, _, _ in repetition_pairs:
                finish_pair(pair)
                pairs.append(pair)
    return {
        "schema_version": 1,
        "configuration": {
            "endpoint": args.endpoint, "model": args.model, "case_count": len(cases),
            "repetitions": args.repetitions, "output_cap": args.output_cap, "seed": args.seed,
            "concurrency": args.concurrency,
            "run_id": run_id, "compressed_field": args.compressed_field,
            "compressor": args.compressor, "timeout_seconds": args.timeout_seconds,
            "bearer_auth_configured": bool(token),
        },
        "paired_summary": _paired_summary(pairs),
        "pairs": pairs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="default")
    parser.add_argument("--compressed-field", default="compressed_context")
    parser.add_argument("--compressor", help="Import path MODULE:CALLABLE; called with context[, query[, case]]")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--output-cap", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run-id", help="Optional reproducibility label; salts remain unique per request")
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--bearer-token")
    parser.add_argument("--bearer-token-env", default="OPENAI_API_KEY")
    parser.add_argument("--system-prompt", default="Answer only from the supplied context. Return only the shortest exact answer, with no explanation.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repetitions < 1 or args.concurrency < 1 or args.output_cap < 1 or args.timeout_seconds <= 0:
        raise ValueError("repetitions, concurrency, output-cap, and timeout-seconds must be positive")
    result = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["paired_summary"]["successful_pair_count"] == result["paired_summary"]["pair_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
