# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Paired RULER benchmark for trained Llama-3.1-8B -> Llama-3.3-70B KV transfer.

The source remains resident in BF16 on CUDA 0 while the target is loaded in NF4
across multiple GPUs.  The mapped arm runs the source only over the transferable
prefix; the target exactly recomputes the requested repair tail and the complete
RULER query before greedy decoding.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .functional_benchmark_runner import _eos_token_ids, extract_final_response
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _advance,
    _forward,
    _load_model,
    _model_input_device,
    _parse_max_memory,
    _rotary_device,
    _synchronize,
    _validate_mapper,
    target_layer_device,
)
from .mapper import (
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
)
from .modeling import QwenRotaryAdapter
from .ruler_recall import _score as score_response
from .ruler_recall import read_jsonl, validate_cases
from .ruler_recall_runner import (
    canonical_token_ids,
    needle_normalized_positions,
    token_ids_sha256,
)

SCHEMA_VERSION = "llama-8b-to-70b-ruler/v1"
VARIANTS = ("target_native", "mapped")
DEFAULT_TARGET_MAX_MEMORY: dict[Any, Any] = {
    0: "12GiB",
    1: "72GiB",
    "cpu": "256GiB",
}


def parse_csv_ints(value: str) -> tuple[int, ...]:
    """Parse a non-empty comma-separated sequence of positive integers."""

    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return values


def parse_csv_strings(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return values


def filter_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    context_lengths: Sequence[int] | None = None,
    tasks: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Select frozen cases without changing their stable input order."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    lengths = set(context_lengths or ())
    task_names = set(tasks or ())
    selected = [
        dict(case)
        for case in cases
        if (not lengths or int(case["context_length"]) in lengths)
        and (not task_names or str(case["task"]) in task_names)
    ]
    return selected[:limit] if limit is not None else selected


def split_mapped_prefix(
    prefix_ids: Sequence[int], repair_length: int
) -> tuple[list[int], list[int]]:
    """Split the cached document into source-mapped and exact-target portions."""

    if repair_length < 0:
        raise ValueError("repair_length must be non-negative")
    if len(prefix_ids) <= repair_length:
        raise ValueError("repair_length must leave at least one source prefix token")
    split_at = len(prefix_ids) - repair_length
    return list(prefix_ids[:split_at]), list(prefix_ids[split_at:])


def score_paired_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Apply canonical RULER atom scoring and aggregate paired quality retention."""

    by_case = {str(case["id"]): case for case in cases}
    seen: set[tuple[str, str]] = set()
    scored: list[dict[str, Any]] = []
    for row in rows:
        case_id = str(row.get("case_id"))
        variant = str(row.get("variant"))
        key = (case_id, variant)
        if case_id not in by_case or variant not in VARIANTS:
            raise ValueError(f"unexpected result row {case_id}/{variant}")
        if key in seen:
            raise ValueError(f"duplicate result row {case_id}/{variant}")
        seen.add(key)
        response = row.get("response")
        if not isinstance(response, str):
            raise ValueError(f"{case_id}/{variant}: response must be a string")
        case = by_case[case_id]
        scored.append(
            {
                "case_id": case_id,
                "variant": variant,
                "task": case["task"],
                "context_length": case["context_length"],
                **score_response(case["expected_answer_atoms"], response),
            }
        )
    missing = [
        f"{case_id}/{variant}"
        for case_id in by_case
        for variant in VARIANTS
        if (case_id, variant) not in seen
    ]
    if missing:
        raise ValueError(f"missing paired rows: {missing[:5]}")

    aggregates: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        subset = [row for row in scored if row["variant"] == variant]
        source_rows = [row for row in rows if row.get("variant") == variant]
        ttft_values = [
            float(row["ttft_ms"])
            for row in source_rows
            if isinstance(row.get("ttft_ms"), int | float)
        ]
        aggregates[variant] = {
            "count": len(subset),
            "exact_set_match": sum(bool(row["exact_set_match"]) for row in subset)
            / len(subset),
            "f1": sum(float(row["f1"]) for row in subset) / len(subset),
            "official_ruler_containment_score": sum(
                float(row["official_ruler_containment_score"]) for row in subset
            )
            / len(subset),
            "mean_ttft_ms": (
                sum(ttft_values) / len(ttft_values) if ttft_values else None
            ),
        }
    native_f1 = float(aggregates["target_native"]["f1"])
    mapped_f1 = float(aggregates["mapped"]["f1"])
    native_containment = float(
        aggregates["target_native"]["official_ruler_containment_score"]
    )
    mapped_containment = float(
        aggregates["mapped"]["official_ruler_containment_score"]
    )
    native_ttft = aggregates["target_native"]["mean_ttft_ms"]
    mapped_ttft = aggregates["mapped"]["mean_ttft_ms"]
    return {
        "aggregates": aggregates,
        "quality_retention": {
            "f1": _retention(mapped_f1, native_f1),
            "official_ruler_containment": _retention(
                mapped_containment, native_containment
            ),
        },
        "ttft": {
            "target_native_mean_ms": native_ttft,
            "mapped_mean_ms": mapped_ttft,
            "speedup": (
                float(native_ttft) / float(mapped_ttft)
                if native_ttft is not None
                and mapped_ttft is not None
                and float(mapped_ttft) > 0.0
                else None
            ),
        },
        "per_example": scored,
    }


def _retention(mapped: float, native: float) -> float | None:
    if native == 0.0:
        return 1.0 if mapped == 0.0 else None
    return mapped / native


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _timed(torch: Any, operation: Any) -> tuple[Any, float]:
    _synchronize(torch)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch)
    return result, _elapsed_ms(started)


def _content_cache(model: Any, cache: object, token_count: int) -> tuple[Any, ...]:
    """Remove source RoPE without moving the long cache through host memory."""

    import torch

    rotary = QwenRotaryAdapter(model)
    device = _model_input_device(model)
    positions = torch.arange(token_count, dtype=torch.long, device=device)
    return tuple(
        (rotary.strip_keys(key, positions, layer_index), value)
        for layer_index, (key, value) in enumerate(to_legacy_cache(cache))
    )


def _map_and_route(
    source_content_cache: object,
    target_model: Any,
    mapper: TransferMapArtifact,
    *,
    token_count: int,
    dtype: Any,
) -> object:
    """Map one layer at a time and route it directly to its target shard."""

    import torch

    mapping_device = _rotary_device(target_model)
    source = tuple(
        (
            key.to(device=mapping_device, dtype=dtype),
            value.to(device=mapping_device, dtype=dtype),
        )
        for key, value in to_legacy_cache(source_content_cache)
    )
    positions = torch.arange(token_count, dtype=torch.long, device=mapping_device)
    target_rope = QwenRotaryAdapter(target_model)
    routed = []
    for layer_map in sorted(mapper.layer_maps, key=lambda item: item.target_layer):
        single = replace(mapper, layer_maps=(layer_map,))
        mapped = map_source_cache_to_target_cache(
            source,
            single,
            positions=positions,
            source_rope=None,
            target_rope=target_rope,
        )[0]
        device = target_layer_device(target_model, layer_map.target_layer)
        routed.append(
            (
                mapped.keys.to(device=device, dtype=dtype),
                mapped.values.to(device=device, dtype=dtype),
            )
        )
    return create_dynamic_cache(tuple(routed))


def _state_with_first_token(
    model: Any, ids: Any, cache: object | None, *, position: int
) -> tuple[Any, object, int]:
    import torch

    output = _forward(model, ids, cache, position=position)
    logits = output.logits[:, -1, :]
    first_token = int(torch.argmax(logits, dim=-1).item())
    return logits, output.past_key_values, first_token


def _prefill_cache(model: Any, ids: Any, cache: object | None, *, position: int) -> Any:
    """Run the decoder backbone without materializing long-sequence vocabulary logits."""

    import torch

    backbone = getattr(model, "model", None)
    if backbone is None or not callable(backbone):
        raise TypeError("causal LM does not expose a callable decoder backbone")
    device = _model_input_device(model)
    ids = ids.to(device)
    cache_positions = torch.arange(
        position,
        position + int(ids.shape[-1]),
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        return backbone(
            input_ids=ids,
            past_key_values=cache,
            cache_position=cache_positions,
            position_ids=cache_positions.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )


def _greedy_generate(
    model: Any,
    logits: Any,
    cache: object,
    *,
    tokenizer: Any,
    max_new_tokens: int,
    start_position: int,
) -> list[int]:
    import torch

    eos = _eos_token_ids(tokenizer, model)
    generated: list[int] = []
    next_logits = logits
    next_cache = cache
    for offset in range(max_new_tokens):
        token_id = int(torch.argmax(next_logits, dim=-1).item())
        generated.append(token_id)
        if token_id in eos:
            break
        token = torch.tensor([[token_id]], dtype=torch.long)
        next_logits, next_cache = _advance(
            model, token, next_cache, start_position + offset
        )
    return generated


def _target_cuda_shards(model: Any) -> set[int]:
    devices: set[int] = set()
    device_map = getattr(model, "hf_device_map", {})
    for key, value in device_map.items():
        if "layers." not in key:
            continue
        if isinstance(value, int):
            devices.add(value)
        elif isinstance(value, str) and value.startswith("cuda:"):
            devices.add(int(value.split(":", 1)[1]))
    return devices


def _row(
    *,
    case: Mapping[str, Any],
    variant: str,
    response: str,
    generated: Sequence[int],
    eos_ids: set[int],
    max_new_tokens: int,
    prefix_ids: Sequence[int],
    probe_ids: Sequence[int],
    repair_length: int,
    ttft_ms: float,
    phase_timings_ms: Mapping[str, float],
    first_token_id: int,
    tokenizer: Any,
) -> dict[str, Any]:
    return {
        "case_id": str(case["id"]),
        "task": str(case["task"]),
        "context_length": int(case["context_length"]),
        "variant": variant,
        "response": response,
        "continuation_token_ids": [int(token) for token in generated],
        "first_token_id": first_token_id,
        "generation_truncated": bool(
            len(generated) == max_new_tokens
            and (not generated or int(generated[-1]) not in eos_ids)
        ),
        "ttft_ms": ttft_ms,
        "phase_timings_ms": dict(phase_timings_ms),
        "prefix_token_count": len(prefix_ids),
        "probe_token_count": len(probe_ids),
        "mapped_prefix_token_count": len(prefix_ids) - repair_length,
        "exact_target_repair_tokens": repair_length,
        "prefix_token_sha256": token_ids_sha256(prefix_ids),
        "probe_token_sha256": token_ids_sha256(probe_ids),
        "needle_normalized_positions": needle_normalized_positions(
            tokenizer, case
        ),
    }


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    repair_length: int,
    max_new_tokens: int,
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Run paired native/mapped RULER cases with exact repair and query."""

    import torch

    validate_cases(cases)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    _validate_mapper(mapper, target_layers=int(target_model.config.num_hidden_layers))
    source_model.eval()
    target_model.eval()
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row)
        for row in completed_rows
    }

    for case in cases:
        case_id = str(case["id"])
        if all((case_id, variant) in indexed for variant in VARIANTS):
            continue
        source_prefix, source_probe = canonical_token_ids(source_tokenizer, case)
        target_prefix, target_probe = canonical_token_ids(target_tokenizer, case)
        if source_prefix != target_prefix or source_probe != target_probe:
            raise ValueError(f"{case_id}: source and target tokenizers differ")
        mapped_prefix, repair = split_mapped_prefix(target_prefix, repair_length)
        probe_tensor = torch.tensor([target_probe], dtype=torch.long)
        eos_ids = _eos_token_ids(target_tokenizer, target_model)

        if (case_id, "target_native") not in indexed:
            native_prefix = torch.tensor([target_prefix], dtype=torch.long)
            started = time.perf_counter()
            native_prefill, native_prefill_ms = _timed(
                torch,
                lambda: _prefill_cache(target_model, native_prefix, None, position=0),
            )
            native_state, native_probe_ms = _timed(
                torch,
                lambda: _state_with_first_token(
                    target_model,
                    probe_tensor,
                    native_prefill.past_key_values,
                    position=len(target_prefix),
                ),
            )
            _synchronize(torch)
            native_ttft = _elapsed_ms(started)
            logits, cache, first_token = native_state
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
                start_position=len(target_prefix) + len(target_probe),
            )
            indexed[(case_id, "target_native")] = _row(
                case=case,
                variant="target_native",
                response=extract_final_response(target_tokenizer, generated),
                generated=generated,
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                prefix_ids=target_prefix,
                probe_ids=target_probe,
                repair_length=repair_length,
                ttft_ms=native_ttft,
                phase_timings_ms={
                    "target_prefix_prefill": native_prefill_ms,
                    "target_query_and_first_token": native_probe_ms,
                },
                first_token_id=first_token,
                tokenizer=target_tokenizer,
            )
            del native_prefill, native_state, logits, cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (case_id, "mapped") not in indexed:
            mapped_tensor = torch.tensor([mapped_prefix], dtype=torch.long)
            repair_tensor = torch.tensor([repair], dtype=torch.long)
            phase: dict[str, float] = {}
            _synchronize(torch)
            started = time.perf_counter()
            source_output, phase["source_prefill"] = _timed(
                torch,
                lambda: _prefill_cache(source_model, mapped_tensor, None, position=0),
            )
            content, phase["content_rope_strip"] = _timed(
                torch,
                lambda: _content_cache(
                    source_model, source_output.past_key_values, len(mapped_prefix)
                ),
            )
            mapped_cache, phase["mapping_and_shard_transfer"] = _timed(
                torch,
                lambda: _map_and_route(
                    content,
                    target_model,
                    mapper,
                    token_count=len(mapped_prefix),
                    dtype=torch.bfloat16,
                ),
            )
            cache = mapped_cache
            if repair:
                repaired, phase["exact_target_repair"] = _timed(
                    torch,
                    lambda: _prefill_cache(
                        target_model,
                        repair_tensor,
                        cache,
                        position=len(mapped_prefix),
                    ),
                )
                cache = repaired.past_key_values
            else:
                phase["exact_target_repair"] = 0.0
            mapped_state, phase["target_query_and_first_token"] = _timed(
                torch,
                lambda: _state_with_first_token(
                    target_model,
                    probe_tensor,
                    cache,
                    position=len(target_prefix),
                ),
            )
            _synchronize(torch)
            mapped_ttft = _elapsed_ms(started)
            logits, cache, first_token = mapped_state
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
                start_position=len(target_prefix) + len(target_probe),
            )
            indexed[(case_id, "mapped")] = _row(
                case=case,
                variant="mapped",
                response=extract_final_response(target_tokenizer, generated),
                generated=generated,
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                prefix_ids=target_prefix,
                probe_ids=target_probe,
                repair_length=repair_length,
                ttft_ms=mapped_ttft,
                phase_timings_ms=phase,
                first_token_id=first_token,
                tokenizer=target_tokenizer,
            )
            del source_output, content, mapped_cache, mapped_state, logits, cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

    return [
        indexed[(str(case["id"]), variant)]
        for case in cases
        for variant in VARIANTS
    ]


def run_benchmark(
    *,
    cases_path: Path,
    mapper_path: Path,
    output_path: Path,
    context_lengths: Sequence[int] | None,
    tasks: Sequence[str] | None,
    limit: int | None,
    repair_length: int,
    max_new_tokens: int,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
) -> dict[str, Any]:
    """Load pinned checkpoints, execute paired cases, and publish one JSON report."""

    import torch
    from transformers import AutoTokenizer

    all_cases = read_jsonl(cases_path)
    validate_cases(all_cases)
    cases = filter_cases(
        all_cases,
        context_lengths=context_lengths,
        tasks=tasks,
        limit=limit,
    )
    if not cases:
        raise ValueError("case filters selected no RULER rows")
    previous: dict[str, Any] | None = None
    if resume and output_path.exists():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if previous.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("cannot resume an incompatible output artifact")
    completed = previous.get("rows", []) if previous else []

    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_model(
        SOURCE_MODEL_ID, SOURCE_REVISION, device_map={"": "cuda:0"}
    )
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
    mapper = load_mapper_artifact(
        mapper_path, device=str(_rotary_device(target)), dtype=torch.bfloat16
    )
    _validate_mapper(mapper, target_layers=int(target.config.num_hidden_layers))
    mapper_sha = sha256_file(mapper_path)
    mapper_device = str(_rotary_device(target))

    if previous is not None:
        expected_resume = {
            "repair_length": repair_length,
            "max_new_tokens": max_new_tokens,
        }
        for field, expected in expected_resume.items():
            if previous.get(field) != expected:
                raise ValueError(
                    f"cannot resume: {field} changed from {previous.get(field)!r} "
                    f"to {expected!r}"
                )
        previous_mapper = previous.get("mapper", {})
        if previous_mapper.get("sha256") != mapper_sha:
            raise ValueError("cannot resume: mapper SHA-256 changed")
        if previous.get("case_ids") != [str(case["id"]) for case in cases]:
            raise ValueError("cannot resume: selected RULER cases changed")

    def build_payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == len(cases) * len(VARIANTS)
        report = score_paired_rows(cases, rows) if complete else None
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
                "max_memory": {str(key): value for key, value in target_max_memory.items()},
            },
            "mapper": {
                "path": str(mapper_path.resolve()),
                "sha256": mapper_sha,
                "dtype": "bfloat16",
                "device": mapper_device,
            },
            "repair_length": repair_length,
            "max_new_tokens": max_new_tokens,
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "rows": list(rows),
            "report": report,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, build_payload(rows))

    rows = run_cases(
        cases=cases,
        source_model=source,
        target_model=target,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        mapper=mapper,
        repair_length=repair_length,
        max_new_tokens=max_new_tokens,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    payload = build_payload(rows)
    write_json_atomic(output_path, payload)
    del mapper, target, source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-lengths", type=parse_csv_ints)
    parser.add_argument("--tasks", type=parse_csv_strings)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repair-length", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=128)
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
    if args.repair_length < 0 or args.max_new_tokens <= 0:
        raise SystemExit("repair-length must be non-negative; max-new-tokens must be positive")
    payload = run_benchmark(
        cases_path=args.cases,
        mapper_path=args.mapper,
        output_path=args.output,
        context_lengths=args.context_lengths,
        tasks=args.tasks,
        limit=args.limit,
        repair_length=args.repair_length,
        max_new_tokens=args.max_new_tokens,
        target_max_memory=args.target_max_memory,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            {
                "complete": payload["complete"],
                "case_count": payload["case_count"],
                "quality_retention": payload["report"]["quality_retention"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
