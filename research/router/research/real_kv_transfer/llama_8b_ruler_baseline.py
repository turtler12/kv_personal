# pyright: reportMissingImports=false
"""Native Llama-3.1-8B RULER baseline for transfer-system diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic
from .functional_benchmark_runner import extract_final_response
from .llama_8b_to_70b_probe import SOURCE_MODEL_ID, SOURCE_REVISION, _load_model
from .llama_8b_to_70b_ruler import (
    _greedy_generate,
    _prefill_cache,
    _state_with_first_token,
    _synchronize,
    filter_cases,
    parse_csv_ints,
    parse_csv_strings,
)
from .ruler_recall import _score as score_response
from .ruler_recall import read_jsonl, validate_cases
from .ruler_recall_runner import canonical_token_ids


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    model: Any,
    tokenizer: Any,
    max_new_tokens: int,
) -> dict[str, Any]:
    import torch

    rows: list[dict[str, Any]] = []
    for case in cases:
        prefix_ids, probe_ids = canonical_token_ids(tokenizer, case)
        prefix = torch.tensor([prefix_ids], dtype=torch.long)
        probe = torch.tensor([probe_ids], dtype=torch.long)
        _synchronize(torch)
        started = time.perf_counter()
        prefill = _prefill_cache(model, prefix, None, position=0)
        logits, cache, first_token = _state_with_first_token(
            model, probe, prefill.past_key_values, position=len(prefix_ids)
        )
        _synchronize(torch)
        ttft_ms = (time.perf_counter() - started) * 1000.0
        generated = _greedy_generate(
            model,
            logits,
            cache,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            start_position=len(prefix_ids) + len(probe_ids),
        )
        response = extract_final_response(tokenizer, generated)
        rows.append(
            {
                "case_id": str(case["id"]),
                "task": str(case["task"]),
                "context_length": int(case["context_length"]),
                "response": response,
                "first_token_id": first_token,
                "ttft_ms": ttft_ms,
                **score_response(case["expected_answer_atoms"], response),
            }
        )
        del prefill, logits, cache
        torch.cuda.empty_cache()
    return {
        "model_id": SOURCE_MODEL_ID,
        "revision": SOURCE_REVISION,
        "case_count": len(rows),
        "mean_f1": sum(float(row["f1"]) for row in rows) / len(rows),
        "mean_official_ruler_containment_score": sum(
            float(row["official_ruler_containment_score"]) for row in rows
        )
        / len(rows),
        "mean_ttft_ms": sum(float(row["ttft_ms"]) for row in rows) / len(rows),
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-lengths", type=parse_csv_ints)
    parser.add_argument("--tasks", type=parse_csv_strings)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from transformers import AutoTokenizer

    args = build_parser().parse_args(argv)
    cases = filter_cases(
        read_jsonl(args.cases),
        context_lengths=args.context_lengths,
        tasks=args.tasks,
        limit=args.limit,
    )
    validate_cases(cases)
    tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    model = _load_model(SOURCE_MODEL_ID, SOURCE_REVISION, device_map={"": "cuda:0"})
    payload = run_cases(
        cases=cases,
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=args.max_new_tokens,
    )
    write_json_atomic(args.output, payload)
    print(json.dumps({key: payload[key] for key in payload if key != "rows"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
