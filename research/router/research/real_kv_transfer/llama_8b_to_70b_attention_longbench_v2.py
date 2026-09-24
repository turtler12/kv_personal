# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Paired LongBench v2 evaluation for the Llama attention prompt bridge.

The source 8B model reads the complete document.  The multiple-choice query
then attends to that source cache to select exact document-token blocks.  The
target 70B model compares a native full-document prefill with a normal prefill
over only the selected exact tokens followed by the identical query.  This is
prompt selection, not KV-cache mapping.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic
from .llama_8b_to_70b_attention_bridge import (
    AttentionScorer,
    score_prefix_with_query_attention,
    select_attention_blocks,
)
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _load_model,
    _parse_max_memory,
    _synchronize,
)
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _prefill_cache,
    _state_with_first_token,
    _target_cuda_shards,
)
from .longbench_v2 import PILOT_CASE_COUNT, read_jsonl, validate_cases
from .longbench_v2_runner import _argmax_choice, _choice_token_ids, _encode_boundary
from .ruler_recall_runner import token_ids_sha256

SCHEMA_VERSION = "llama-8b-to-70b-attention-longbench-v2/v1"
VARIANTS = ("target_native", "attention_bridge")
QUESTION_MARKER = "\n\nQuestion:\n"


@dataclass(frozen=True, slots=True)
class ParsedCase:
    """Canonical document/query split of one frozen LongBench v2 case."""

    case_id: str
    document_text: str
    query_text: str


def parse_case(case: Mapping[str, Any]) -> ParsedCase:
    """Split the frozen prompt before Question while preserving exact text."""

    case_id = str(case.get("id", ""))
    prefix = case.get("prefix")
    probe = case.get("probe")
    if not case_id or not isinstance(prefix, str) or not isinstance(probe, str):
        raise ValueError("case requires non-empty id and string prefix/probe")
    question_marker = str(case.get("question_marker", QUESTION_MARKER))
    if not question_marker:
        raise ValueError(f"{case_id}: canonical Question marker is empty")
    split_at = prefix.rfind(question_marker)
    if split_at <= 0:
        raise ValueError(f"{case_id}: canonical Question marker is missing")
    document_text = prefix[:split_at]
    query_text = prefix[split_at:] + probe
    if not document_text or not query_text:
        raise ValueError(f"{case_id}: document/query split is empty")
    return ParsedCase(case_id, document_text, query_text)


def validate_config(
    *,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
) -> None:
    if block_size <= 0 or selected_token_budget <= 0:
        raise ValueError("block_size and selected_token_budget must be positive")
    if raw_head < 0 or raw_tail < 0:
        raise ValueError("raw_head and raw_tail must be non-negative")
    if raw_head + raw_tail > selected_token_budget:
        raise ValueError("raw_head + raw_tail must not exceed selected_token_budget")
    if attention_layer_count <= 0:
        raise ValueError("attention_layer_count must be positive")


def _retention(candidate: float, baseline: float) -> float | None:
    if baseline == 0.0:
        return 1.0 if candidate == 0.0 else None
    return candidate / baseline


def score_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Score paired constrained-choice predictions without mapped aliases."""

    validate_cases(cases)
    expected = {str(case["id"]): str(case["expected_answer"]) for case in cases}
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row.get("case_id")), str(row.get("variant")))
        if key[0] not in expected or key[1] not in VARIANTS:
            raise ValueError(f"unexpected result row {key[0]}/{key[1]}")
        if key in indexed:
            raise ValueError(f"duplicate result row {key[0]}/{key[1]}")
        indexed[key] = row
    missing = [
        f"{case_id}/{variant}"
        for case_id in expected
        for variant in VARIANTS
        if (case_id, variant) not in indexed
    ]
    if missing:
        raise ValueError(f"missing paired rows: {missing[:5]}")

    variants: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        selected = [indexed[(case_id, variant)] for case_id in expected]
        correct = sum(
            str(row.get("prediction")) == expected[str(row["case_id"])]
            for row in selected
        )
        ttft = [float(row["ttft_ms"]) for row in selected]
        variants[variant] = {
            "total": len(selected),
            "correct": correct,
            "accuracy": correct / len(selected),
            "mean_ttft_ms": sum(ttft) / len(ttft),
        }
    native = variants["target_native"]
    bridge = variants["attention_bridge"]
    native_ttft = float(native["mean_ttft_ms"])
    bridge_ttft = float(bridge["mean_ttft_ms"])
    return {
        "case_count": len(cases),
        "variants": variants,
        "quality_retention": _retention(
            float(bridge["accuracy"]), float(native["accuracy"])
        ),
        "ttft_speedup": native_ttft / bridge_ttft if bridge_ttft > 0.0 else None,
        "category_counts": dict(
            sorted(Counter(str(case["category"]) for case in cases).items())
        ),
    }


def _context_limit(model: Any) -> int:
    limit = getattr(model.config, "max_position_embeddings", None)
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("target model does not declare a usable context limit")
    return limit


def _timed(torch: Any, operation: Any) -> tuple[Any, float]:
    _synchronize(torch)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch)
    return result, (time.perf_counter() - started) * 1000.0


def _make_row(
    *,
    case: Mapping[str, Any],
    variant: str,
    prediction: str,
    choice_logits: Mapping[str, float],
    ttft_ms: float,
    phase_timings_ms: Mapping[str, float],
    document_ids: Sequence[int],
    query_ids: Sequence[int],
    selected_positions: Sequence[int],
    selected_block_starts: Sequence[int],
    selected_block_scores: Sequence[float],
) -> dict[str, Any]:
    selected_ids = [int(document_ids[position]) for position in selected_positions]
    return {
        "case_id": str(case["id"]),
        "category": str(case["category"]),
        "length_bucket": str(case["length_bucket"]),
        "variant": variant,
        "prediction": prediction,
        "expected_answer": str(case["expected_answer"]),
        "correct": prediction == str(case["expected_answer"]),
        "choice_logits": {key: float(value) for key, value in choice_logits.items()},
        "decoding": "constrained_choice_token_logits",
        "ttft_ms": float(ttft_ms),
        "phase_timings_ms": dict(phase_timings_ms),
        "document_token_count": len(document_ids),
        "query_token_count": len(query_ids),
        "target_prefill_token_count": (
            len(document_ids) if variant == "target_native" else len(selected_ids)
        ),
        "document_token_sha256": token_ids_sha256(document_ids),
        "query_token_sha256": token_ids_sha256(query_ids),
        "selected_token_count": len(selected_ids),
        "selected_token_positions": [int(value) for value in selected_positions],
        "selected_position_sha256": token_ids_sha256(selected_positions),
        "selected_token_sha256": token_ids_sha256(selected_ids),
        "selected_block_starts": [int(value) for value in selected_block_starts],
        "selected_block_scores": [float(value) for value in selected_block_scores],
    }


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    attention_scorer: AttentionScorer = score_prefix_with_query_attention,
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Run native and attention-bridge arms through constrained-choice logits."""

    import torch

    validate_cases(cases)
    validate_config(
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
    )
    source_model.eval()
    target_model.eval()
    choice_ids = _choice_token_ids(target_tokenizer)
    context_limit = _context_limit(target_model)
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row)
        for row in completed_rows
    }

    for case in cases:
        parsed = parse_case(case)
        source_document, source_query = _encode_boundary(
            source_tokenizer, parsed.document_text, parsed.query_text
        )
        target_document, target_query = _encode_boundary(
            target_tokenizer, parsed.document_text, parsed.query_text
        )
        if source_document != target_document or source_query != target_query:
            raise ValueError(f"{parsed.case_id}: source and target tokenizers differ")
        full_count = len(target_document) + len(target_query)
        if full_count != int(case["target_token_count"]):
            raise ValueError(
                f"{parsed.case_id}: frozen target token count changed "
                f"({full_count} != {case['target_token_count']})"
            )
        if len(source_document) + len(source_query) != int(case["source_token_count"]):
            raise ValueError(f"{parsed.case_id}: frozen source token count changed")
        if full_count > context_limit:
            raise ValueError(
                f"{parsed.case_id}: {full_count} tokens exceed target context "
                f"limit {context_limit}; truncation is forbidden"
            )
        query_tensor = torch.tensor([target_query], dtype=torch.long)

        if (parsed.case_id, "target_native") not in indexed:
            _synchronize(torch)
            started = time.perf_counter()
            native_prefix, prefix_ms = _timed(
                torch,
                lambda: _prefill_cache(
                    target_model,
                    torch.tensor([target_document], dtype=torch.long),
                    None,
                    position=0,
                ),
            )
            native_state, query_ms = _timed(
                torch,
                lambda query_tensor=query_tensor: _state_with_first_token(
                    target_model,
                    query_tensor,
                    native_prefix.past_key_values,
                    position=len(target_document),
                ),
            )
            _synchronize(torch)
            ttft_ms = (time.perf_counter() - started) * 1000.0
            native_logits, native_cache, _ = native_state
            prediction, scores = _argmax_choice(native_logits, choice_ids)
            indexed[(parsed.case_id, "target_native")] = _make_row(
                case=case,
                variant="target_native",
                prediction=prediction,
                choice_logits=scores,
                ttft_ms=ttft_ms,
                phase_timings_ms={
                    "target_full_document_prefill": prefix_ms,
                    "target_identical_query_and_choice_logits": query_ms,
                },
                document_ids=target_document,
                query_ids=target_query,
                selected_positions=(),
                selected_block_starts=(),
                selected_block_scores=(),
            )
            del native_prefix, native_state, native_logits, native_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (parsed.case_id, "attention_bridge") not in indexed:
            phase: dict[str, float] = {}
            _synchronize(torch)
            started = time.perf_counter()
            source_prefix, phase["source_full_document_prefill"] = _timed(
                torch,
                lambda: _prefill_cache(
                    source_model,
                    torch.tensor([source_document], dtype=torch.long),
                    None,
                    position=0,
                ),
            )
            token_scores, phase["source_query_attention_scoring"] = _timed(
                torch,
                lambda: attention_scorer(
                    source_model,
                    torch.tensor([source_query], dtype=torch.long),
                    source_prefix.past_key_values,
                    len(source_document),
                    attention_layer_count,
                ),
            )
            if len(token_scores) != len(source_document):
                raise ValueError(
                    f"{parsed.case_id}: attention scorer returned "
                    f"{len(token_scores)} scores for {len(source_document)} tokens"
                )
            selection_started = time.perf_counter()
            selection = select_attention_blocks(
                token_scores,
                block_size=block_size,
                token_budget=selected_token_budget,
                raw_head=raw_head,
                raw_tail=raw_tail,
            )
            selected_ids = [target_document[position] for position in selection.positions]
            if len(selected_ids) + len(target_query) > context_limit:
                raise ValueError(
                    f"{parsed.case_id}: bridge input exceeds target context limit; "
                    "truncation is forbidden"
                )
            selected_tensor = torch.tensor([selected_ids], dtype=torch.long)
            phase["block_selection_and_materialization"] = (
                time.perf_counter() - selection_started
            ) * 1000.0
            del source_prefix
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            selected_prefix, phase["target_selected_document_prefill"] = _timed(
                torch,
                lambda: _prefill_cache(target_model, selected_tensor, None, position=0),
            )
            bridge_state, phase["target_identical_query_and_choice_logits"] = _timed(
                torch,
                lambda query_tensor=query_tensor: _state_with_first_token(
                    target_model,
                    query_tensor,
                    selected_prefix.past_key_values,
                    position=len(selected_ids),
                ),
            )
            _synchronize(torch)
            ttft_ms = (time.perf_counter() - started) * 1000.0
            bridge_logits, bridge_cache, _ = bridge_state
            prediction, scores = _argmax_choice(bridge_logits, choice_ids)
            indexed[(parsed.case_id, "attention_bridge")] = _make_row(
                case=case,
                variant="attention_bridge",
                prediction=prediction,
                choice_logits=scores,
                ttft_ms=ttft_ms,
                phase_timings_ms=phase,
                document_ids=target_document,
                query_ids=target_query,
                selected_positions=selection.positions,
                selected_block_starts=selection.block_starts,
                selected_block_scores=selection.block_scores,
            )
            del selected_prefix, bridge_state, bridge_logits, bridge_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        del query_tensor
        gc.collect()

    return [
        indexed[(str(case["id"]), variant)] for case in cases for variant in VARIANTS
    ]


def run_benchmark(
    *,
    cases_path: Path,
    output_path: Path,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
) -> dict[str, Any]:
    """Load pinned models and atomically checkpoint the paired 60-case run."""

    import torch
    from transformers import AutoTokenizer

    validate_config(
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
    )
    cases = read_jsonl(cases_path)
    validate_cases(cases)
    config = {
        "block_size": block_size,
        "selected_token_budget": selected_token_budget,
        "raw_head": raw_head,
        "raw_tail": raw_tail,
        "attention_layer_count": attention_layer_count,
    }
    previous: dict[str, Any] | None = None
    if resume and output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("cannot resume: output artifact is not a JSON object")
        previous = loaded
        if previous.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("cannot resume an incompatible output artifact")
        if previous.get("bridge_config") != config:
            raise ValueError("cannot resume: bridge configuration changed")
        if previous.get("case_ids") != [str(case["id"]) for case in cases]:
            raise ValueError("cannot resume: frozen LongBench cases changed")
    completed = previous.get("rows", []) if previous else []

    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_model(SOURCE_MODEL_ID, SOURCE_REVISION, device_map={"": "cuda:0"})
    target = _load_model(
        TARGET_MODEL_ID,
        TARGET_REVISION,
        device_map="auto",
        load_in_4bit=True,
        max_memory=target_max_memory,
    )
    shards = _target_cuda_shards(target)
    if len(shards) < 2:
        raise RuntimeError(
            f"target must be sharded over at least two CUDA devices; observed {shards}"
        )

    def payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == PILOT_CASE_COUNT * len(VARIANTS)
        return {
            "schema_version": SCHEMA_VERSION,
            "complete": complete,
            "source": {
                "model_id": SOURCE_MODEL_ID,
                "revision": SOURCE_REVISION,
                "dtype": "bfloat16",
                "device": "cuda:0",
            },
            "target": {
                "model_id": TARGET_MODEL_ID,
                "revision": TARGET_REVISION,
                "quantization": "bitsandbytes-nf4-double-quant",
                "cuda_shards": sorted(shards),
                "max_memory": {
                    str(key): value for key, value in target_max_memory.items()
                },
            },
            "bridge_config": config,
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "rows": list(rows),
            "report": score_rows(cases, rows) if complete else None,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, payload(rows))

    rows = run_cases(
        cases=cases,
        source_model=source,
        target_model=target,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    result = payload(rows)
    write_json_atomic(output_path, result)
    del target, source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--selected-token-budget", type=int, default=4096)
    parser.add_argument("--raw-head", type=int, default=128)
    parser.add_argument("--raw-tail", type=int, default=128)
    parser.add_argument("--attention-layer-count", type=int, default=4)
    parser.add_argument(
        "--target-max-memory",
        type=_parse_max_memory,
        default=DEFAULT_TARGET_MAX_MEMORY,
        help='JSON limits, e.g. {"0":"12GiB","1":"72GiB","cpu":"256GiB"}',
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_benchmark(
        cases_path=args.cases,
        output_path=args.output,
        block_size=args.block_size,
        selected_token_budget=args.selected_token_budget,
        raw_head=args.raw_head,
        raw_tail=args.raw_tail,
        attention_layer_count=args.attention_layer_count,
        target_max_memory=args.target_max_memory,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            {
                "complete": result["complete"],
                "case_count": result["case_count"],
                "quality_retention": result["report"]["quality_retention"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
