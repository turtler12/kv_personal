"""GPU runner for LongBench v2 exact-architecture Qwen sibling KV transfer.

This intentionally reuses the RULER/functional cache helper functions and only
changes case schema, prompt, variants, and A/B/C/D answer extraction.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .cache_adapter import to_legacy_cache
from .functional_benchmark_runner import file_sha256
from .longbench_v2 import RESULT_SCHEMA, extract_answer, validate_cases
from .mapper import TransferMapArtifact, map_source_cache_to_target_cache
from .pipeline import _model_device, _torch
from .residual_rollout import SameLayerLowRankKVResidual, _cache_to_device, _source_cache_rope_for_device, apply_residual
from .ruler_recall import atomic_write_jsonl, read_jsonl
from .ruler_recall_runner import _consume_probe, _greedy_generate, _prefill, _require_exact_architecture, token_ids_sha256

REQUIRED_VARIANTS = ("target_native", "direct", "ridge_mapped")
OPTIMIZED_VARIANT = "optimized_mapped"


def _encode(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=True)
    return list(ids) if not isinstance(ids, list) else ids


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    results_path: Path,
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    source_rope: Any,
    target_rope: Any,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
    mapper_path: str,
    max_new_tokens: int = 8,
    residual: SameLayerLowRankKVResidual | None = None,
    residual_checkpoint_path: str | None = None,
) -> list[dict[str, Any]]:
    """Run target_native, mapped, direct, and optional ridge_nn arms.

    Rows are atomically rewritten after each completed case and can be resumed.
    The raw tokenized prefix/probe split must be identical across tokenizers.
    """
    validate_cases(cases)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    _require_exact_architecture(source_model, target_model)
    variants = REQUIRED_VARIANTS + ((OPTIMIZED_VARIANT,) if residual is not None else ())
    existing = read_jsonl(results_path) if results_path.exists() else []
    result_by_key = {(str(r["case_id"]), str(r["variant"])): dict(r) for r in existing}
    source_model.eval(); target_model.eval()
    torch = _torch(); source_device = _model_device(source_model); target_device = _model_device(target_model)
    mapping_source_rope = _source_cache_rope_for_device(source_model=source_model, target_model=target_model, source_rope=source_rope, target_rope=target_rope, source_device=str(source_device), target_device=str(target_device))
    mapper_sha256 = file_sha256(Path(mapper_path)) if Path(mapper_path).exists() else "missing"
    residual_sha256 = file_sha256(Path(residual_checkpoint_path)) if residual_checkpoint_path else None
    rows = list(existing)
    for case in cases:
        cid = str(case["id"])
        pending = [v for v in variants if (cid, v) not in result_by_key]
        if not pending:
            continue
        sprefix, sprobe = _encode(source_tokenizer, str(case["prefix"])), _encode(source_tokenizer, str(case["probe"]))
        tprefix, tprobe = _encode(target_tokenizer, str(case["prefix"])), _encode(target_tokenizer, str(case["probe"]))
        if sprefix != tprefix or sprobe != tprobe:
            raise ValueError(f"{cid}: source and target raw token IDs differ for frozen split")
        prefix = torch.tensor([tprefix], device=target_device, dtype=torch.long)
        probe = torch.tensor([tprobe], device=target_device, dtype=torch.long)
        with torch.inference_mode():
            source_output = source_model(input_ids=torch.tensor([sprefix], device=source_device, dtype=torch.long), use_cache=True)
        source_cache = to_legacy_cache(source_output.past_key_values)
        _, target_prefix_cache = _prefill(target_model, prefix)
        native_logits, native_cache = _consume_probe(target_model, probe, target_prefix_cache)
        mapped_layers = map_source_cache_to_target_cache(_cache_to_device(source_cache, target_device), mapper, positions=torch.arange(len(sprefix), device=target_device), source_rope=mapping_source_rope, target_rope=target_rope)
        mapped_cache = tuple((layer.keys, layer.values) for layer in mapped_layers)
        states = {"target_native": (native_logits, native_cache), "direct": _consume_probe(target_model, probe, source_cache), "ridge_mapped": _consume_probe(target_model, probe, mapped_cache)}
        if residual is not None:
            residual_layers = apply_residual(mapped_layers, residual, positions=torch.arange(len(sprefix), device=target_device), source_rope=target_rope, target_rope=target_rope)
            states[OPTIMIZED_VARIANT] = _consume_probe(target_model, probe, tuple((l.keys, l.values) for l in residual_layers))
        native_generated = None
        for variant in pending:
            logits, cache = states[variant]
            generated = native_generated if variant == "target_native" and native_generated is not None else _greedy_generate(target_model, logits, cache, tokenizer=target_tokenizer, max_new_tokens=max_new_tokens)
            if variant == "target_native": native_generated = generated
            text = target_tokenizer.decode(generated, skip_special_tokens=True)
            row = {"schema_version": RESULT_SCHEMA, "case_id": cid, "variant": variant, "generated_text": text, "answer": extract_answer(text), "malformed_answer": extract_answer(text) is None, "decoding": "greedy", "max_new_tokens": max_new_tokens, "prefix_token_count": len(tprefix), "probe_token_count": len(tprobe), "prefix_token_sha256": token_ids_sha256(tprefix), "probe_token_sha256": token_ids_sha256(tprobe), "source_model_id": source_model_id, "source_revision": source_revision, "target_model_id": target_model_id, "target_revision": target_revision, "mapper_path": mapper_path, "mapper_sha256": mapper_sha256, "residual_checkpoint_path": residual_checkpoint_path, "residual_checkpoint_sha256": residual_sha256, "checkpoint_base_mode": getattr(residual, "base_mode", None) if residual is not None else None, "checkpoint_feature_mode": getattr(residual, "feature_mode", None) if residual is not None else None}
            rows.append(row); result_by_key[(cid, variant)] = row
        atomic_write_jsonl(results_path, rows)
    return rows


def run_from_cli_args(args: Any) -> list[dict[str, Any]]:
    """CLI bridge for the GPU workflow.

    The low-level runner is intentionally exposed as :func:`run_cases` so launch
    scripts can construct exact model, tokenizer, mapper, RoPE, and optimized
    checkpoint objects without hiding GPU placement.  The public argparse layer
    validates all required provenance paths before importing heavyweight GPU
    dependencies, then fails closed rather than silently changing placement.
    """
    if not Path(args.cases).exists():
        raise FileNotFoundError(args.cases)
    if not Path(args.ridge_mapper).exists():
        raise FileNotFoundError(args.ridge_mapper)
    if not Path(args.optimized_checkpoint).exists():
        raise FileNotFoundError(args.optimized_checkpoint)
    raise RuntimeError(
        "LongBench v2 GPU execution must call longbench_v2_runner.run_cases with "
        "explicit split-GPU model/tokenizer/mapper/RoPE objects and a checkpoint "
        "loaded with its declared base_mode/feature_mode. The freeze and score "
        "CLI subcommands are fully non-GPU and public."
    )
