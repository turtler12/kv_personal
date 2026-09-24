# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Four-arm validity controls for saliency-selected 8B -> 70B cache reuse."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
import sys
import time
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json_atomic
from .functional_benchmark_runner import _eos_token_ids, extract_final_response
from .llama_8b_to_70b_attention_bridge import validate_bridge_config
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _load_model,
    _parse_max_memory,
    _rotary_device,
    _validate_mapper,
)
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _content_cache,
    _greedy_generate,
    _map_and_route,
    _prefill_cache,
    _state_with_first_token,
    _target_cuda_shards,
    filter_cases,
    parse_csv_ints,
    parse_csv_strings,
    score_paired_rows,
)
from .llama_8b_to_70b_saliency_repair import (
    CACHE_MODES,
    SELECTION_MODES,
    _load_source_model,
    _make_row,
    _sparse_greedy_generate,
    _sparse_state_with_first_token,
    _synchronize,
    _timed,
    expand_selected_positions,
    prefill_selected_at_original_positions,
    scatter_replace_cache_positions,
    score_prefix_with_query_attention,
    score_prefix_with_query_attention_coverage,
    select_attention_blocks,
    select_query_coverage_blocks,
    validate_sparse_exact_selection,
)
from .mapper import load_mapper_artifact
from .ruler_recall import read_jsonl, validate_cases
from .ruler_recall_runner import canonical_token_ids

SCHEMA_VERSION = "llama-8b-to-70b-saliency-controls/v4"
VARIANTS = (
    "target_native",
    "saliency_repaired_kv",
    "no_context_target",
    "shuffled_repair",
)


def runtime_hardware_identity(
    torch_module: Any, *, transformers_version: str
) -> dict[str, Any]:
    """Capture runtime and physical CUDA identity used by resumable measurements."""

    cuda = torch_module.cuda
    cuda_available = bool(cuda.is_available())
    devices: list[dict[str, Any]] = []
    if cuda_available:
        for index in range(int(cuda.device_count())):
            properties = cuda.get_device_properties(index)
            device_name = getattr(properties, "name", None)
            if device_name is None:
                device_name = cuda.get_device_name(index)
            devices.append(
                {
                    "index": index,
                    "name": str(device_name),
                    "total_memory": int(getattr(properties, "total_memory", 0)),
                    "major": int(getattr(properties, "major", 0)),
                    "minor": int(getattr(properties, "minor", 0)),
                    "multi_processor_count": int(
                        getattr(properties, "multi_processor_count", 0)
                    ),
                }
            )
    cudnn = getattr(getattr(torch_module, "backends", None), "cudnn", None)
    cudnn_version = cudnn.version() if cudnn is not None else None
    driver_version: Any = getattr(cuda, "driver_version", None)
    if callable(driver_version):
        driver_version = driver_version()

    def installed_version(distribution: str) -> str | None:
        try:
            return package_version(distribution)
        except PackageNotFoundError:
            return None

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "executable": sys.executable,
        "torch_version": str(torch_module.__version__),
        "transformers_version": str(transformers_version),
        "bitsandbytes_version": installed_version("bitsandbytes"),
        "accelerate_version": installed_version("accelerate"),
        "cuda_runtime_version": str(getattr(torch_module.version, "cuda", None)),
        "cuda_driver_version": (
            str(driver_version) if driver_version is not None else None
        ),
        "cudnn_version": int(cudnn_version) if cudnn_version is not None else None,
        "cuda_available": cuda_available,
        "cuda_device_count": len(devices),
        "cuda_devices": devices,
    }


def build_resume_identity(
    *,
    cases_path: Path,
    ordered_case_ids: Sequence[str],
    control_config: Mapping[str, Any],
    mapper_sha256: str | None,
    runtime_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the exact immutable identity required to reuse partial rows."""

    return {
        "cases_sha256": sha256_file(cases_path),
        "ordered_case_ids": [str(case_id) for case_id in ordered_case_ids],
        "source": {
            "model_id": SOURCE_MODEL_ID,
            "revision": SOURCE_REVISION,
            "dtype": "bfloat16",
            "quantization": control_config["source_quantization"],
        },
        "target": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "dtype": "bfloat16-compute",
            "quantization": "bitsandbytes-nf4-double-quant",
        },
        "mapper_sha256": mapper_sha256,
        "control_config": dict(control_config),
        "runtime_hardware": dict(runtime_identity),
    }


def validate_resume_identity(
    previous: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    """Fail closed before any completed row can be reused."""

    if previous.get("resume_identity") != expected:
        raise ValueError("cannot resume: execution identity changed")


def shuffled_assignment(order: Sequence[int], *, seed: int) -> tuple[int, ...]:
    values = tuple(int(item) for item in order)
    if len(values) < 2:
        raise ValueError("shuffled repair requires at least two selected positions")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("selected positions must be strictly increasing")
    permutation = list(range(len(values)))
    random.Random(int(seed)).shuffle(permutation)
    if permutation == list(range(len(values))):
        permutation[0], permutation[1] = permutation[1], permutation[0]
    return tuple(permutation)


def permute_compact_cache_values(cache: object, permutation: Sequence[int]) -> object:
    """Keep exact keys fixed while mismatching their value assignments."""
    import torch
    from .cache_adapter import create_dynamic_cache, to_legacy_cache

    indices = tuple(int(i) for i in permutation)
    if sorted(indices) != list(range(len(indices))):
        raise ValueError("permutation must contain every compact cache index once")
    output = []
    for layer, (key, value) in enumerate(to_legacy_cache(cache)):
        if int(key.shape[-2]) != len(indices) or int(value.shape[-2]) != len(indices):
            raise ValueError(f"layer {layer}: permutation/cache lengths differ")
        index = torch.tensor(indices, dtype=torch.long, device=key.device)
        output.append((key.clone(), value.index_select(-2, index)))
    if not output:
        raise ValueError("cache must contain at least one layer")
    return create_dynamic_cache(tuple(output))


def build_shuffled_repair_cache(
    mapped_cache: object,
    exact_cache: object,
    positions: Sequence[int],
    *,
    seed: int,
    background_value_scale: float = 1.0,
) -> object:
    shuffled = permute_compact_cache_values(
        exact_cache, shuffled_assignment(positions, seed=seed)
    )
    return scatter_replace_cache_positions(
        mapped_cache, shuffled, positions, background_value_scale=background_value_scale
    )


def score_control_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    ids = {str(case["id"]) for case in cases}
    expected = {(case_id, variant) for case_id in ids for variant in VARIANTS}
    observed = {(str(row.get("case_id")), str(row.get("variant"))) for row in rows}
    if observed != expected:
        raise ValueError(
            f"invalid paired rows; missing={sorted(expected - observed)[:5]} extra={sorted(observed - expected)[:5]}"
        )
    reports = {}
    for variant in VARIANTS[1:]:
        pair = [
            {
                **row,
                "variant": "target_native"
                if row["variant"] == "target_native"
                else "mapped",
            }
            for row in rows
            if row["variant"] in {"target_native", variant}
        ]
        reports[variant] = score_paired_rows(cases, pair)
    reports["target_native"] = reports["saliency_repaired_kv"]
    return {
        "schema_version": SCHEMA_VERSION,
        "variants": {
            v: reports[v]["aggregates"][
                "target_native" if v == "target_native" else "mapped"
            ]
            for v in VARIANTS
        },
        "pair_reports": reports,
    }


def controls_passed(report: Mapping[str, Any], *, margin: float = 0.0) -> bool:
    if margin < 0:
        raise ValueError("margin must be non-negative")
    variants = report.get("variants")
    if not isinstance(variants, Mapping) or any(v not in variants for v in VARIANTS):
        return False
    candidate = variants["saliency_repaired_kv"]
    if not isinstance(candidate, Mapping):
        return False
    candidate_f1 = float(candidate["f1"])
    return all(
        isinstance(variants[name], Mapping)
        and candidate_f1 > float(variants[name]["f1"]) + margin
        for name in ("no_context_target", "shuffled_repair")
    )


def _row(*, cache_count: int, prefill_count: int, **kwargs: Any) -> dict[str, Any]:
    row = _make_row(**kwargs)
    row.update(
        target_prefill_token_count=prefill_count,
        candidate_cache_token_count_before_query=cache_count,
        exact_target_prefill_tokens=prefill_count,
        exact_target_repair_tokens=prefill_count,
        control_perturbation=(
            "fixed_exact_keys_permuted_values"
            if kwargs.get("variant") == "shuffled_repair"
            else None
        ),
    )
    return row


def run_benchmark(
    *,
    cases_path: Path,
    mapper_path: Path | None,
    output_path: Path,
    context_lengths: Sequence[int] | None,
    tasks: Sequence[str] | None,
    limit: int | None,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    selection_mode: str,
    background_value_scale: float,
    cache_mode: str,
    block_halo: int,
    source_nf4: bool,
    source_max_memory: Mapping[Any, Any] | None,
    shuffle_seed: int,
    max_new_tokens: int,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
    margin: float,
) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoTokenizer

    validate_bridge_config(
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
        max_new_tokens=max_new_tokens,
    )
    if selection_mode not in SELECTION_MODES or cache_mode not in CACHE_MODES:
        raise ValueError("invalid selection/cache mode")
    if (
        block_halo < 0
        or not math.isfinite(background_value_scale)
        or not 0 <= background_value_scale <= 1
    ):
        raise ValueError("invalid halo/background scale")
    if cache_mode == "mapped_repair" and (
        mapper_path is None or not mapper_path.exists()
    ):
        raise ValueError("--mapper is required for mapped_repair")
    cases = filter_cases(
        read_jsonl(cases_path),
        context_lengths=context_lengths,
        tasks=tasks,
        limit=limit,
    )
    validate_cases(cases)
    if not cases:
        raise ValueError("case filters selected no RULER rows")
    config = {
        "block_size": block_size,
        "selected_token_budget": selected_token_budget,
        "raw_head": raw_head,
        "raw_tail": raw_tail,
        "attention_layer_count": attention_layer_count,
        "selection_mode": selection_mode,
        "background_value_scale": background_value_scale,
        "cache_mode": cache_mode,
        "block_halo": block_halo,
        "source_nf4": source_nf4,
        "source_quantization": "bitsandbytes-nf4-double-quant"
        if source_nf4
        else "none",
        "source_max_memory": {str(k): v for k, v in source_max_memory.items()}
        if source_max_memory
        else None,
        "target_max_memory": {str(k): v for k, v in target_max_memory.items()},
        "shuffle_seed": shuffle_seed,
        "shuffled_control": "fixed_exact_keys_permuted_values",
        "max_new_tokens": max_new_tokens,
        "margin": margin,
    }
    mapper_sha = (
        sha256_file(mapper_path)
        if cache_mode == "mapped_repair" and mapper_path is not None
        else None
    )
    resume_identity = build_resume_identity(
        cases_path=cases_path,
        ordered_case_ids=[str(case["id"]) for case in cases],
        control_config=config,
        mapper_sha256=mapper_sha,
        runtime_identity=runtime_hardware_identity(
            torch, transformers_version=str(transformers.__version__)
        ),
    )
    previous = None
    if resume and output_path.exists():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            previous.get("schema_version") != SCHEMA_VERSION
            or previous.get("control_config") != config
        ):
            raise ValueError("cannot resume: schema/configuration changed")
        if previous.get("case_ids") != [str(c["id"]) for c in cases]:
            raise ValueError("cannot resume: selected RULER cases changed")
        validate_resume_identity(previous, resume_identity)

    source_tok = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tok = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_source_model(
        source_nf4=source_nf4, source_max_memory=source_max_memory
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
        raise RuntimeError("target must be sharded across at least two CUDA devices")
    mapper = None
    if cache_mode == "mapped_repair":
        assert mapper_path is not None
        mapper = load_mapper_artifact(
            mapper_path, device=str(_rotary_device(target)), dtype=torch.bfloat16
        )
        _validate_mapper(mapper, target_layers=int(target.config.num_hidden_layers))
    indexed = {
        (str(r["case_id"]), str(r["variant"])): dict(r)
        for r in (previous or {}).get("rows", [])
    }

    def checkpoint() -> None:
        rows = [
            indexed[(str(c["id"]), v)]
            for c in cases
            for v in VARIANTS
            if (str(c["id"]), v) in indexed
        ]
        complete = len(rows) == len(cases) * len(VARIANTS)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "complete": complete,
            "control_config": config,
            "resume_identity": resume_identity,
            "case_ids": [str(c["id"]) for c in cases],
            "cases_sha256": sha256_file(cases_path),
            "source": {
                "model_id": SOURCE_MODEL_ID,
                "revision": SOURCE_REVISION,
                "dtype": "bfloat16",
                "quantization": config["source_quantization"],
                "max_memory": config["source_max_memory"],
            },
            "target": {
                "model_id": TARGET_MODEL_ID,
                "revision": TARGET_REVISION,
                "quantization": "bitsandbytes-nf4-double-quant",
                "cuda_shards": sorted(shards),
                "max_memory": {str(k): v for k, v in target_max_memory.items()},
            },
            "mapper": {
                "path": str(mapper_path.resolve()) if mapper_path else None,
                "sha256": mapper_sha,
                "used": cache_mode == "mapped_repair",
            },
            "rows": rows,
            "report": score_control_rows(cases, rows) if complete else None,
        }
        if complete:
            payload["controls_passed"] = controls_passed(
                payload["report"], margin=margin
            )
        write_json_atomic(output_path, payload)

    def make(
        case: Mapping[str, Any],
        variant: str,
        generated: Sequence[int],
        first: int,
        ttft: float,
        phase: Mapping[str, float],
        prefix_ids: Sequence[int],
        query_ids: Sequence[int],
        positions: Sequence[int],
        starts: Sequence[int],
        scores: Sequence[float],
        selector_count: int,
        cache_count: int,
        prefill_count: int,
        eos: set[int],
    ) -> dict[str, Any]:
        return _row(
            cache_count=cache_count,
            prefill_count=prefill_count,
            case=case,
            variant=variant,
            response=extract_final_response(target_tok, generated),
            generated=generated,
            first_token_id=first,
            ttft_ms=ttft,
            phase_timings_ms=phase,
            prefix_ids=prefix_ids,
            query_ids=query_ids,
            selected_positions=positions,
            selected_block_starts=starts,
            selected_block_scores=scores,
            selection_mode=selection_mode,
            background_value_scale=background_value_scale,
            cache_mode=cache_mode,
            block_halo=block_halo,
            selector_selected_token_count=selector_count,
            max_new_tokens=max_new_tokens,
            eos_ids=eos,
            tokenizer=target_tok,
        )

    for case in cases:
        cid = str(case["id"])
        if all((cid, v) in indexed for v in VARIANTS):
            continue
        sp, sq = canonical_token_ids(source_tok, case)
        tp, tq = canonical_token_ids(target_tok, case)
        if sp != tp or sq != tq:
            raise ValueError(f"{cid}: source and target tokenizers differ")
        prefix, query = torch.tensor([tp]), torch.tensor([tq])
        eos = _eos_token_ids(target_tok, target)
        if (cid, "target_native") not in indexed:
            _synchronize(torch)
            started = time.perf_counter()
            native, pms = _timed(
                torch, lambda: _prefill_cache(target, prefix, None, position=0)
            )
            state, qms = _timed(
                torch,
                lambda: _state_with_first_token(
                    target, query, native.past_key_values, position=len(tp)
                ),
            )
            _synchronize(torch)
            native_ttft_ms = (time.perf_counter() - started) * 1000
            logits, cache, first = state
            generated, generation_ms = _timed(
                torch,
                lambda: _greedy_generate(
                    target,
                    logits,
                    cache,
                    tokenizer=target_tok,
                    max_new_tokens=max_new_tokens,
                    start_position=len(tp) + len(tq),
                ),
            )
            indexed[(cid, "target_native")] = make(
                case,
                "target_native",
                generated,
                first,
                native_ttft_ms,
                {
                    "target_prefix_prefill": pms,
                    "target_query_and_first_token": qms,
                    "target_generation": generation_ms,
                },
                tp,
                tq,
                (),
                (),
                (),
                0,
                len(tp),
                len(tp),
                eos,
            )
            checkpoint()
        if (cid, "no_context_target") not in indexed:
            state, qms = _timed(
                torch, lambda: _state_with_first_token(target, query, None, position=0)
            )
            logits, cache, first = state
            generated, generation_ms = _timed(
                torch,
                lambda: _greedy_generate(
                    target,
                    logits,
                    cache,
                    tokenizer=target_tok,
                    max_new_tokens=max_new_tokens,
                    start_position=len(tq),
                ),
            )
            indexed[(cid, "no_context_target")] = make(
                case,
                "no_context_target",
                generated,
                first,
                qms,
                {
                    "target_query_and_first_token": qms,
                    "target_generation": generation_ms,
                },
                tp,
                tq,
                (),
                (),
                (),
                0,
                0,
                0,
                eos,
            )
            checkpoint()
        if all((cid, v) in indexed for v in VARIANTS[1:]):
            continue
        phase: dict[str, float] = {}
        _synchronize(torch)
        candidate_started = time.perf_counter()
        source_out, phase["source_full_prefix_prefill"] = _timed(
            torch, lambda: _prefill_cache(source, prefix, None, position=0)
        )
        content = None
        if cache_mode == "mapped_repair":
            content, phase["content_rope_strip"] = _timed(
                torch,
                lambda: _content_cache(source, source_out.past_key_values, len(sp)),
            )
        if selection_mode == "query_coverage":
            token_scores, phase["source_query_attention_scoring"] = _timed(
                torch,
                lambda: score_prefix_with_query_attention_coverage(
                    source,
                    query,
                    source_out.past_key_values,
                    len(sp),
                    attention_layer_count,
                ),
            )
            selection = select_query_coverage_blocks(
                token_scores,
                block_size=block_size,
                token_budget=selected_token_budget,
                raw_head=raw_head,
                raw_tail=raw_tail,
            )
        else:
            token_scores, phase["source_query_attention_scoring"] = _timed(
                torch,
                lambda: score_prefix_with_query_attention(
                    source,
                    query,
                    source_out.past_key_values,
                    len(sp),
                    attention_layer_count,
                ),
            )
            selection = select_attention_blocks(
                token_scores,
                block_size=block_size,
                token_budget=selected_token_budget,
                raw_head=raw_head,
                raw_tail=raw_tail,
            )
        selection_started = time.perf_counter()
        positions = expand_selected_positions(
            selection.positions, token_count=len(tp), block_halo=block_halo
        )
        if cache_mode == "sparse_exact":
            validate_sparse_exact_selection(
                selected_token_count=len(positions), prefix_token_count=len(tp)
            )
        selected = torch.tensor([[tp[p] for p in positions]])
        phase["saliency_selection_and_materialization"] = (
            time.perf_counter() - selection_started
        ) * 1000
        exact, phase["selected_target_native_prefill"] = _timed(
            torch,
            lambda: prefill_selected_at_original_positions(
                target, selected, torch.tensor(positions)
            ),
        )
        if cache_mode == "mapped_repair":
            if mapper is None or content is None:
                raise RuntimeError("mapped_repair requires mapper and content cache")
            mapped, phase["mapping_and_shard_transfer"] = _timed(
                torch,
                lambda: _map_and_route(
                    content, target, mapper, token_count=len(sp), dtype=torch.bfloat16
                ),
            )
            repaired, phase["scatter_exact_kv"] = _timed(
                torch,
                lambda: scatter_replace_cache_positions(
                    mapped,
                    exact.past_key_values,
                    positions,
                    background_value_scale=background_value_scale,
                ),
            )
            cache_count = len(tp)
        else:
            repaired = exact.past_key_values
            cache_count = len(positions)

        if (cid, "saliency_repaired_kv") not in indexed:
            if cache_mode == "sparse_exact":
                state, qms = _timed(
                    torch,
                    lambda: _sparse_state_with_first_token(
                        target,
                        query,
                        repaired,
                        cache_start=len(positions),
                        rope_start=len(tp),
                    ),
                )
            else:
                state, qms = _timed(
                    torch,
                    lambda: _state_with_first_token(
                        target, query, repaired, position=len(tp)
                    ),
                )
            _synchronize(torch)
            candidate_ttft_ms = (time.perf_counter() - candidate_started) * 1000
            logits, decode_cache, first = state
            if cache_mode == "sparse_exact":
                generated, generation_ms = _timed(
                    torch,
                    lambda: _sparse_greedy_generate(
                        target,
                        logits,
                        decode_cache,
                        tokenizer=target_tok,
                        max_new_tokens=max_new_tokens,
                        cache_start=len(positions) + len(tq),
                        rope_start=len(tp) + len(tq),
                    ),
                )
            else:
                generated, generation_ms = _timed(
                    torch,
                    lambda: _greedy_generate(
                        target,
                        logits,
                        decode_cache,
                        tokenizer=target_tok,
                        max_new_tokens=max_new_tokens,
                        start_position=len(tp) + len(tq),
                    ),
                )
            candidate_phase = {
                **phase,
                "target_query_and_first_token": qms,
                "target_generation": generation_ms,
            }
            indexed[(cid, "saliency_repaired_kv")] = make(
                case,
                "saliency_repaired_kv",
                generated,
                first,
                candidate_ttft_ms,
                candidate_phase,
                tp,
                tq,
                positions,
                selection.block_starts,
                selection.block_scores,
                len(selection.positions),
                cache_count,
                len(positions),
                eos,
            )
            checkpoint()

        if (cid, "shuffled_repair") not in indexed:
            _synchronize(torch)
            control_started = time.perf_counter()
            control_phase: dict[str, float] = {}
            if cache_mode == "mapped_repair":
                if mapper is None or content is None:
                    raise RuntimeError(
                        "mapped_repair requires mapper and content cache"
                    )
                mapped_control, control_phase["control_mapping_and_shard_transfer"] = (
                    _timed(
                        torch,
                        lambda: _map_and_route(
                            content,
                            target,
                            mapper,
                            token_count=len(sp),
                            dtype=torch.bfloat16,
                        ),
                    )
                )
                shuffle_started = time.perf_counter()
                shuffled = build_shuffled_repair_cache(
                    mapped_control,
                    exact.past_key_values,
                    positions,
                    seed=shuffle_seed,
                    background_value_scale=background_value_scale,
                )
            else:
                control_exact, control_phase["control_selected_target_prefill"] = (
                    _timed(
                        torch,
                        lambda: prefill_selected_at_original_positions(
                            target, selected, torch.tensor(positions)
                        ),
                    )
                )
                shuffle_started = time.perf_counter()
                shuffled = permute_compact_cache_values(
                    control_exact.past_key_values,
                    shuffled_assignment(positions, seed=shuffle_seed),
                )
            control_phase["control_value_permutation"] = (
                time.perf_counter() - shuffle_started
            ) * 1000
            if cache_mode == "sparse_exact":
                state, qms = _timed(
                    torch,
                    lambda: _sparse_state_with_first_token(
                        target,
                        query,
                        shuffled,
                        cache_start=len(positions),
                        rope_start=len(tp),
                    ),
                )
            else:
                state, qms = _timed(
                    torch,
                    lambda: _state_with_first_token(
                        target, query, shuffled, position=len(tp)
                    ),
                )
            _synchronize(torch)
            control_ttft_ms = (time.perf_counter() - control_started) * 1000
            logits, decode_cache, first = state
            if cache_mode == "sparse_exact":
                generated, generation_ms = _timed(
                    torch,
                    lambda: _sparse_greedy_generate(
                        target,
                        logits,
                        decode_cache,
                        tokenizer=target_tok,
                        max_new_tokens=max_new_tokens,
                        cache_start=len(positions) + len(tq),
                        rope_start=len(tp) + len(tq),
                    ),
                )
            else:
                generated, generation_ms = _timed(
                    torch,
                    lambda: _greedy_generate(
                        target,
                        logits,
                        decode_cache,
                        tokenizer=target_tok,
                        max_new_tokens=max_new_tokens,
                        start_position=len(tp) + len(tq),
                    ),
                )
            control_phase.update(
                target_query_and_first_token=qms,
                target_generation=generation_ms,
            )
            indexed[(cid, "shuffled_repair")] = make(
                case,
                "shuffled_repair",
                generated,
                first,
                control_ttft_ms,
                control_phase,
                tp,
                tq,
                positions,
                selection.block_starts,
                selection.block_scores,
                len(selection.positions),
                cache_count,
                len(positions),
                eos,
            )
            checkpoint()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    checkpoint()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--rows", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--mapper", type=Path)
    p.add_argument("--source-nf4", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--source-max-memory", type=_parse_max_memory)
    p.add_argument("--context-lengths", type=parse_csv_ints)
    p.add_argument("--tasks", type=parse_csv_strings)
    p.add_argument("--limit", type=int)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--selected-token-budget", type=int, default=2048)
    p.add_argument("--raw-head", type=int, default=128)
    p.add_argument("--raw-tail", type=int, default=128)
    p.add_argument("--attention-layer-count", type=int, default=4)
    p.add_argument("--selection-mode", choices=SELECTION_MODES, default="mean")
    p.add_argument("--cache-mode", choices=CACHE_MODES, default="mapped_repair")
    p.add_argument("--block-halo", type=int, default=0)
    p.add_argument("--background-value-scale", type=float, default=1.0)
    p.add_argument("--shuffle-seed", type=int, default=20260923)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument(
        "--target-max-memory", type=_parse_max_memory, default=DEFAULT_TARGET_MAX_MEMORY
    )
    p.add_argument("--no-resume", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mapper is not None or args.cache_mode == "sparse_exact":
        payload = run_benchmark(
            cases_path=args.cases,
            mapper_path=args.mapper,
            output_path=args.output,
            context_lengths=args.context_lengths,
            tasks=args.tasks,
            limit=args.limit,
            block_size=args.block_size,
            selected_token_budget=args.selected_token_budget,
            raw_head=args.raw_head,
            raw_tail=args.raw_tail,
            attention_layer_count=args.attention_layer_count,
            selection_mode=args.selection_mode,
            background_value_scale=args.background_value_scale,
            cache_mode=args.cache_mode,
            block_halo=args.block_halo,
            source_nf4=args.source_nf4,
            source_max_memory=args.source_max_memory,
            shuffle_seed=args.shuffle_seed,
            max_new_tokens=args.max_new_tokens,
            target_max_memory=args.target_max_memory,
            resume=not args.no_resume,
            margin=args.margin,
        )
        print(
            json.dumps(
                {
                    "complete": payload["complete"],
                    "controls_passed": payload.get("controls_passed", False),
                    "output": str(args.output),
                }
            )
        )
        return 0 if payload.get("controls_passed", False) else 2
    if args.rows is None:
        raise SystemExit("--rows is required without --mapper in mapped_repair mode")
    cases = read_jsonl(args.cases)
    validate_cases(cases)
    payload = json.loads(args.rows.read_text(encoding="utf-8"))
    rows = payload["rows"] if isinstance(payload, Mapping) else payload
    if not isinstance(rows, list):
        raise SystemExit("rows artifact must contain a JSON list or {rows: [...]}")
    report = score_control_rows(cases, rows)
    report["controls_passed"] = controls_passed(report, margin=args.margin)
    report["declared_margin"] = args.margin
    write_json_atomic(args.output, report)
    print(
        json.dumps(
            {"controls_passed": report["controls_passed"], "output": str(args.output)}
        )
    )
    return 0 if report["controls_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
