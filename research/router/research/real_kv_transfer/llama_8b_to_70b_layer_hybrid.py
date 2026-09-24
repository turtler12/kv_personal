# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""RULER benchmark for exact early-layer plus mapped later-layer KV transfer.

The hybrid arm maps an 8B prefix into all 70B cache layers, independently runs
the same prefix through only the first ``N`` target decoder layers, replaces the
mapped layers ``[0, N)`` with those exact layers, and then performs exact tail
repair, query processing, and greedy decoding on the target model.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable, Mapping, Sequence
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
    _load_model,
    _parse_max_memory,
    _rotary_device,
    _synchronize,
    _validate_mapper,
)
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _content_cache,
    _greedy_generate,
    _map_and_route,
    _prefill_cache,
    _row,
    _state_with_first_token,
    _target_cuda_shards,
    _timed,
    filter_cases,
    parse_csv_ints,
    parse_csv_strings,
    score_paired_rows,
    split_mapped_prefix,
)
from .mapper import TransferMapArtifact, load_mapper_artifact
from .ruler_recall import read_jsonl, validate_cases
from .ruler_recall_runner import canonical_token_ids

SCHEMA_VERSION = "llama-8b-to-70b-layer-hybrid/v1"
VARIANTS = ("target_native", "layer_hybrid")


class _ExactPrefixStop(BaseException):
    """Private non-error control flow used to stop before decoder layer N."""


def _decoder_layers(model: Any) -> Sequence[Any]:
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if (
        layers is None
        or not hasattr(layers, "__len__")
        or not hasattr(layers, "__getitem__")
    ):
        raise TypeError("target model does not expose model.layers")
    return layers


def prefill_exact_early_layers(
    model: Any,
    ids: Any,
    *,
    exact_prefix_layers: int,
    position: int = 0,
    cache_factory: Callable[[Sequence[tuple[Any, Any]]], object] = create_dynamic_cache,
    prefill: Callable[..., Any] = _prefill_cache,
) -> object:
    """Prefill exactly layers ``[0, exact_prefix_layers)`` and stop before N.

    A pre-forward hook aborts at layer N. This deliberately delegates embeddings,
    causal masks, rotary embeddings, cache mutation, and sharded-device movement
    to the pinned Transformers Llama decoder implementation.
    """

    layers = _decoder_layers(model)
    depth = len(layers)
    if not 0 <= exact_prefix_layers <= depth:
        raise ValueError(f"exact_prefix_layers must be in [0, {depth}]")
    cache = cache_factory(())
    if exact_prefix_layers == 0:
        return cache
    if exact_prefix_layers == depth:
        output = prefill(model, ids, cache, position=position)
        result = output.past_key_values
    else:
        reached_boundary = False

        def stop_before_boundary(_module: Any, _args: Any) -> None:
            nonlocal reached_boundary
            reached_boundary = True
            raise _ExactPrefixStop

        handle = layers[exact_prefix_layers].register_forward_pre_hook(
            stop_before_boundary
        )
        try:
            try:
                prefill(model, ids, cache, position=position)
            except _ExactPrefixStop:
                pass
            if not reached_boundary:
                raise RuntimeError(
                    "target prefill did not reach the early-layer boundary"
                )
        finally:
            handle.remove()
        result = cache
    observed = len(to_legacy_cache(result))
    if observed != exact_prefix_layers:
        raise RuntimeError(
            f"partial target prefill produced {observed} layers; "
            f"expected {exact_prefix_layers}"
        )
    return result


def combine_exact_early_with_mapped_later(
    exact_early_cache: object,
    mapped_cache: object,
    *,
    exact_prefix_layers: int,
    target_layers: int,
    cache_factory: Callable[[Sequence[tuple[Any, Any]]], object] = create_dynamic_cache,
) -> object:
    """Replace mapped layers ``[0, N)`` with exact target KV without copying."""

    if not 0 <= exact_prefix_layers <= target_layers:
        raise ValueError(f"exact_prefix_layers must be in [0, {target_layers}]")
    exact = to_legacy_cache(exact_early_cache)
    mapped = to_legacy_cache(mapped_cache)
    if len(exact) != exact_prefix_layers:
        raise ValueError("exact cache layer count does not match exact_prefix_layers")
    if len(mapped) != target_layers:
        raise ValueError("mapped cache does not cover every target layer")
    return cache_factory(exact + mapped[exact_prefix_layers:])


def _score_hybrid_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Reuse canonical paired scoring while exposing the layer-hybrid name."""

    aliased = [
        {
            **row,
            "variant": "mapped" if row["variant"] == "layer_hybrid" else row["variant"],
        }
        for row in rows
    ]
    report = score_paired_rows(cases, aliased)
    report["aggregates"]["layer_hybrid"] = report["aggregates"].pop("mapped")
    report["ttft"]["layer_hybrid_mean_ms"] = report["ttft"].pop("mapped_mean_ms")
    for item in report["per_example"]:
        if item["variant"] == "mapped":
            item["variant"] = "layer_hybrid"
    return report


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    exact_prefix_layers: int,
    repair_length: int,
    max_new_tokens: int,
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Callable[[Sequence[Mapping[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Execute paired native-target and early-exact/later-mapped RULER cases."""

    import torch

    validate_cases(cases)
    target_layers = int(target_model.config.num_hidden_layers)
    if not 0 <= exact_prefix_layers < target_layers:
        raise ValueError(f"exact_prefix_layers must be in [0, {target_layers - 1}]")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    _validate_mapper(mapper, target_layers=target_layers)
    source_model.eval()
    target_model.eval()
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row) for row in completed_rows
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
            _synchronize(torch)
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
            native_ttft = (time.perf_counter() - started) * 1000.0
            logits, cache, first_token = native_state
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
                start_position=len(target_prefix) + len(target_probe),
            )
            row = _row(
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
            row["exact_prefix_layers"] = target_layers
            indexed[(case_id, "target_native")] = row
            del native_prefill, native_state, logits, cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (case_id, "layer_hybrid") not in indexed:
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
            exact_cache, phase["exact_early_target_prefill"] = _timed(
                torch,
                lambda: prefill_exact_early_layers(
                    target_model,
                    mapped_tensor,
                    exact_prefix_layers=exact_prefix_layers,
                ),
            )
            cache, phase["cache_composition"] = _timed(
                torch,
                lambda: combine_exact_early_with_mapped_later(
                    exact_cache,
                    mapped_cache,
                    exact_prefix_layers=exact_prefix_layers,
                    target_layers=target_layers,
                ),
            )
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
            hybrid_state, phase["target_query_and_first_token"] = _timed(
                torch,
                lambda: _state_with_first_token(
                    target_model,
                    probe_tensor,
                    cache,
                    position=len(target_prefix),
                ),
            )
            _synchronize(torch)
            hybrid_ttft = (time.perf_counter() - started) * 1000.0
            logits, cache, first_token = hybrid_state
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
                start_position=len(target_prefix) + len(target_probe),
            )
            row = _row(
                case=case,
                variant="layer_hybrid",
                response=extract_final_response(target_tokenizer, generated),
                generated=generated,
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                prefix_ids=target_prefix,
                probe_ids=target_probe,
                repair_length=repair_length,
                ttft_ms=hybrid_ttft,
                phase_timings_ms=phase,
                first_token_id=first_token,
                tokenizer=target_tokenizer,
            )
            row["exact_prefix_layers"] = exact_prefix_layers
            indexed[(case_id, "layer_hybrid")] = row
            del (
                source_output,
                content,
                mapped_cache,
                exact_cache,
                hybrid_state,
                logits,
                cache,
            )
            if repair:
                del repaired
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

    return [
        indexed[(str(case["id"]), variant)] for case in cases for variant in VARIANTS
    ]


def run_benchmark(
    *,
    cases_path: Path,
    mapper_path: Path,
    output_path: Path,
    context_lengths: Sequence[int] | None,
    tasks: Sequence[str] | None,
    limit: int | None,
    exact_prefix_layers: int,
    repair_length: int,
    max_new_tokens: int,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
) -> dict[str, Any]:
    """Load pinned models, run the paired benchmark, and atomically checkpoint."""

    import torch
    from transformers import AutoTokenizer

    all_cases = read_jsonl(cases_path)
    validate_cases(all_cases)
    cases = filter_cases(
        all_cases, context_lengths=context_lengths, tasks=tasks, limit=limit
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
    source = _load_model(SOURCE_MODEL_ID, SOURCE_REVISION, device_map={"": "cuda:0"})
    target = _load_model(
        TARGET_MODEL_ID,
        TARGET_REVISION,
        device_map="auto",
        load_in_4bit=True,
        max_memory=target_max_memory,
    )
    target_layers = int(target.config.num_hidden_layers)
    if not 0 <= exact_prefix_layers < target_layers:
        raise ValueError(f"exact_prefix_layers must be in [0, {target_layers - 1}]")
    shards = _target_cuda_shards(target)
    if len(shards) < 2:
        raise RuntimeError(
            f"target must be sharded over at least two CUDA devices; observed {shards}"
        )
    mapper = load_mapper_artifact(
        mapper_path, device=str(_rotary_device(target)), dtype=torch.bfloat16
    )
    _validate_mapper(mapper, target_layers=target_layers)
    mapper_sha = sha256_file(mapper_path)
    mapper_device = str(_rotary_device(target))

    if previous is not None:
        expected = {
            "exact_prefix_layers": exact_prefix_layers,
            "repair_length": repair_length,
            "max_new_tokens": max_new_tokens,
            "case_ids": [str(case["id"]) for case in cases],
        }
        for field, value in expected.items():
            if previous.get(field) != value:
                raise ValueError(f"cannot resume: {field} changed")
        if previous.get("mapper", {}).get("sha256") != mapper_sha:
            raise ValueError("cannot resume: mapper SHA-256 changed")

    def build_payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == len(cases) * len(VARIANTS)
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
            "mapper": {
                "path": str(mapper_path.resolve()),
                "sha256": mapper_sha,
                "dtype": "bfloat16",
                "device": mapper_device,
            },
            "exact_prefix_layers": exact_prefix_layers,
            "repair_length": repair_length,
            "max_new_tokens": max_new_tokens,
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "rows": list(rows),
            "report": _score_hybrid_rows(cases, rows) if complete else None,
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
        exact_prefix_layers=exact_prefix_layers,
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
    parser.add_argument("--exact-prefix-layers", type=int, required=True)
    parser.add_argument("--repair-length", type=int, default=64)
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
    if args.exact_prefix_layers < 0 or args.exact_prefix_layers > 79:
        raise SystemExit("exact-prefix-layers must be in [0, 79]")
    if args.repair_length < 0 or args.max_new_tokens <= 0:
        raise SystemExit(
            "repair-length must be non-negative; max-new-tokens must be positive"
        )
    payload = run_benchmark(
        cases_path=args.cases,
        mapper_path=args.mapper,
        output_path=args.output,
        context_lengths=args.context_lengths,
        tasks=args.tasks,
        limit=args.limit,
        exact_prefix_layers=args.exact_prefix_layers,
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
