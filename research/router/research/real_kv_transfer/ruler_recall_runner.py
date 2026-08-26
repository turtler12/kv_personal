"""GPU RULER recall runner for real KV-transfer artifacts.

This module consumes imported RULER recall cases plus a completed real-transfer
pipeline run directory, executes target-native/direct/mapped/no-context/shuffled
cache controls, and writes rows accepted by :mod:`ruler_recall`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .functional_benchmark_runner import (
    _eos_token_ids,
    extract_final_response,
    file_sha256,
)
from .mapper import (
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
    normalise_cache_layers,
)
from .modeling import (
    PinnedCheckpoint,
    QwenRotaryAdapter,
    infer_model_shape,
    load_pinned_checkpoint,
)
from .pipeline import (
    PipelineError,
    RealKvTransferPipeline,
    _model_device,
    _runtime_dtype,
    _torch,
)
from .residual_rollout import (
    SameLayerLowRankKVResidual,
    _apply_residual_to_base,
    _base_cache,
    _cache_to_device,
    _residual_input_dim,
    _source_cache_rope_for_device,
    load_residual_for_inference,
)
from .ruler_recall import (
    REQUIRED_VARIANTS,
    RESULT_SCHEMA,
    atomic_write_json,
    evaluate,
    import_ruler_rows,
    read_jsonl,
    validate_cases,
    validate_results,
)

OPTIMIZED_MAPPED_VARIANT = "optimized_mapped"
ORACLE_KL_TOKENS = 32
RULER_TOKENS_TO_GENERATE = 128
DEFAULT_MAX_NEW_TOKENS = RULER_TOKENS_TO_GENERATE


def canonical_token_ids(
    tokenizer: Any, case: Mapping[str, Any]
) -> tuple[list[int], list[int]]:
    """Return a split that exactly reconstructs the canonical full token sequence."""

    full_text = str(case["input"]) + str(case["answer_prefix"])
    boundary = len(str(case["prefix"]))
    tokenize = getattr(tokenizer, "__call__", None)
    if callable(tokenize):
        try:
            encoded = tokenize(
                full_text,
                add_special_tokens=True,
                return_offsets_mapping=True,
            )
            full = [int(token) for token in encoded["input_ids"]]
            offsets = [tuple(int(value) for value in pair) for pair in encoded["offset_mapping"]]
        except (KeyError, TypeError, ValueError, NotImplementedError):
            full, offsets = [], []
        if full and len(full) == len(offsets):
            split_at = next(
                (
                    index
                    for index, (start, end) in enumerate(offsets)
                    if end > boundary or start >= boundary > 0
                ),
                None,
            )
            if split_at is not None and split_at > 0 and split_at < len(full):
                # A BPE token may straddle the textual prefix/probe boundary.  Put
                # that whole token in the probe so concatenation remains exactly
                # the one-shot canonical tokenization while no query token enters
                # the cached prefix.
                return full[:split_at], full[split_at:]

    prefix = _encode(tokenizer, str(case["prefix"]), add_special_tokens=True)
    probe = _encode(tokenizer, str(case["probe"]), add_special_tokens=False)
    if not prefix:
        raise ValueError(f"{case['id']}: tokenizer produced an empty prefix")
    if not probe:
        raise ValueError(f"{case['id']}: tokenizer produced an empty probe")
    full = _encode(
        tokenizer,
        full_text,
        add_special_tokens=True,
    )
    if prefix + probe != full:
        raise ValueError(
            f"{case['id']}: separately tokenized prefix and probe do not reconstruct "
            "the canonical full token sequence"
        )
    return prefix, probe


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    payload = ",".join(str(int(token)) for token in token_ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def needle_normalized_positions(tokenizer: Any, case: Mapping[str, Any]) -> list[float]:
    input_text = str(case["input"])
    total = max(1, len(_encode(tokenizer, input_text, add_special_tokens=True)))
    positions = []
    for item in case["atom_character_offsets"]:
        start = int(item["start"])
        before = _encode(tokenizer, input_text[:start], add_special_tokens=True)
        positions.append(min(1.0, max(0.0, len(before) / total)))
    return positions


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
    mapper_sha256: str,
    runtime_dtype: str = "unknown",
    attention_implementation: str = "unknown",
    torch_version: str = "unknown",
    transformers_version: str = "unknown",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    residual: SameLayerLowRankKVResidual | None = None,
    residual_checkpoint_path: str | None = None,
    residual_checkpoint_sha256: str | None = None,
    residual_checkpoint_step: int | None = None,
    residual_scale: float | None = None,
    residual_base_mode: Literal["direct", "ridge"] | None = None,
    residual_feature_mode: str | None = None,
    shuffle_seed: int = 0,
) -> list[dict[str, Any]]:
    """Run RULER recall cases against the real KV-transfer arms."""

    validate_cases(cases)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    _require_tokenizer_identity(source_tokenizer, target_tokenizer)
    source_shape, target_shape = _require_evaluation_compatibility(
        source_model,
        target_model,
        mapper=mapper,
        residual=residual,
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        residual_base_mode=residual_base_mode,
        residual_feature_mode=residual_feature_mode,
    )
    variants = REQUIRED_VARIANTS + (
        (OPTIMIZED_MAPPED_VARIANT,) if residual is not None else ()
    )

    existing = read_jsonl(results_path) if results_path.exists() else []
    _validate_resume_rows(existing, cases, variants=variants)
    _validate_resume_provenance(
        existing,
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        mapper_path=mapper_path,
        mapper_sha256=mapper_sha256,
        runtime_dtype=runtime_dtype,
        attention_implementation=attention_implementation,
        torch_version=torch_version,
        transformers_version=transformers_version,
        max_new_tokens=max_new_tokens,
        decoding="greedy",
        residual_checkpoint_path=residual_checkpoint_path,
        residual_checkpoint_sha256=residual_checkpoint_sha256,
        residual_checkpoint_step=residual_checkpoint_step,
        residual_scale=residual_scale,
        residual_base_mode=residual_base_mode,
        residual_feature_mode=residual_feature_mode,
        shuffle_seed=shuffle_seed,
    )
    result_by_key = {
        (str(row["case_id"]), str(row["variant"])): dict(row) for row in existing
    }

    source_model.eval()
    target_model.eval()
    source_device = _model_device(source_model)
    target_device = _model_device(target_model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=source_model,
        target_model=target_model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=str(source_device),
        target_device=str(target_device),
    )
    torch = _torch()

    for case in cases:
        case_id = str(case["id"])
        source_prefix, source_probe = canonical_token_ids(source_tokenizer, case)
        target_prefix, target_probe = canonical_token_ids(target_tokenizer, case)
        if source_prefix != target_prefix or source_probe != target_probe:
            raise ValueError(f"{case_id}: source and target raw token IDs differ")
        prefix_hash = token_ids_sha256(target_prefix)
        probe_hash = token_ids_sha256(target_probe)
        positions = needle_normalized_positions(target_tokenizer, case)
        _validate_resume_canonical(
            result_by_key, case_id, variants, prefix_hash, probe_hash, positions
        )
        pending = {
            variant for variant in variants if (case_id, variant) not in result_by_key
        }
        if not pending:
            continue

        prefix = torch.tensor([target_prefix], device=target_device, dtype=torch.long)
        probe = torch.tensor([target_probe], device=target_device, dtype=torch.long)
        no_context_ids = _encode(
            target_tokenizer, str(case["probe"]), add_special_tokens=True
        )
        no_context = torch.tensor(
            [no_context_ids], device=target_device, dtype=torch.long
        )

        source_cache = None
        target_source_cache = None
        mapped_layers = None
        mapped_cache = None
        source_output = None
        source_prefix_tensor = None
        pos = None
        shuffled = None
        residual_base = None
        residual_layers = None
        if pending.intersection({"direct", "mapped", OPTIMIZED_MAPPED_VARIANT}):
            source_prefix_tensor = torch.tensor(
                [source_prefix], device=source_device, dtype=torch.long
            )
            with torch.inference_mode():
                source_output = source_model(
                    input_ids=source_prefix_tensor, use_cache=True
                )
            source_cache = to_legacy_cache(source_output.past_key_values)
            # Cache injection runs in the target model.  This copy is a no-op for
            # colocated models, but is required when the documented split-GPU
            # interface places source and target on different devices.
            target_source_cache = _cache_to_device(source_cache, target_device)
            _require_cache_geometry(
                target_source_cache, expected=source_shape, label="source"
            )
        if pending.intersection({"mapped", OPTIMIZED_MAPPED_VARIANT}):
            pos = torch.arange(
                len(source_prefix), device=target_device, dtype=torch.long
            )
            mapped_layers = map_source_cache_to_target_cache(
                target_source_cache,
                mapper,
                positions=pos,
                source_rope=mapping_source_rope,
                target_rope=target_rope,
            )
            _require_cache_geometry(
                mapped_layers, expected=target_shape, label="mapped target"
            )
            mapped_cache = tuple((layer.keys, layer.values) for layer in mapped_layers)

        states: dict[str, tuple[Any, Any]] = {}
        _, target_prefix_cache = _prefill(target_model, prefix)
        native_state = _consume_probe(target_model, probe, target_prefix_cache)
        if "target_native" in pending:
            states["target_native"] = native_state
        if "direct" in pending:
            direct_layers = nearest_layer_copy(
                target_source_cache, target_shape.layers
            )
            states["direct"] = _consume_probe(
                target_model,
                probe,
                tuple((layer.keys, layer.values) for layer in direct_layers),
            )
        if "mapped" in pending:
            states["mapped"] = _consume_probe(target_model, probe, mapped_cache)
        if "shuffled_cache" in pending:
            shuffled = _shuffle_cache(
                target_prefix_cache,
                seed=_stable_seed(case_id, shuffle_seed),
                device=target_device,
            )
            states["shuffled_cache"] = _consume_probe(target_model, probe, shuffled)
        if "no_context" in pending:
            states["no_context"] = _prefill(target_model, no_context)
        if OPTIMIZED_MAPPED_VARIANT in pending:
            if residual is None:
                raise RuntimeError(
                    "optimized_mapped requires a loaded residual checkpoint"
                )
            base_mode = residual_base_mode or "direct"
            feature_mode = residual_feature_mode or "base"
            pos = torch.arange(
                len(source_prefix), device=target_device, dtype=torch.long
            )
            residual_base = _base_cache(
                target_source_cache,
                mapper,
                positions=pos,
                source_rope=mapping_source_rope,
                target_rope=target_rope,
                base_mode=base_mode,
            )
            residual_layers = _apply_residual_to_base(
                residual_base,
                residual,
                positions=pos,
                base_mode=base_mode,
                source_rope=mapping_source_rope,
                target_rope=target_rope,
                source_cache=target_source_cache,
                target_cache=target_prefix_cache,
                feature_mode=feature_mode,
                artifact=mapper,
            )
            states[OPTIMIZED_MAPPED_VARIANT] = _consume_probe(
                target_model,
                probe,
                tuple((layer.keys, layer.values) for layer in residual_layers),
            )

        native_logits = native_state[0]
        native_generated = _greedy_generate(
            target_model,
            native_logits,
            native_state[1],
            tokenizer=target_tokenizer,
            max_new_tokens=max_new_tokens,
        )
        for variant in variants:
            if variant not in pending:
                continue
            logits, cache = states[variant]
            generated = (
                native_generated
                if variant == "target_native"
                else _greedy_generate(
                    target_model,
                    logits,
                    cache,
                    tokenizer=target_tokenizer,
                    max_new_tokens=max_new_tokens,
                )
            )
            row = _result_row(
                case_id=case_id,
                variant=variant,
                tokenizer=target_tokenizer,
                model=target_model,
                generated=generated,
                native_generated=native_generated,
                native_logits=native_logits,
                candidate_logits=logits,
                native_cache=native_state[1],
                candidate_cache=cache,
                max_new_tokens=max_new_tokens,
                prefix_count=len(target_prefix),
                probe_count=len(target_probe),
                prefix_hash=prefix_hash,
                probe_hash=probe_hash,
                positions=positions,
                provenance={
                    "source_model_id": source_model_id,
                    "source_revision": source_revision,
                    "target_model_id": target_model_id,
                    "target_revision": target_revision,
                    "mapper_path": mapper_path,
                    "mapper_sha256": mapper_sha256,
                    "runtime_dtype": runtime_dtype,
                    "attention_implementation": attention_implementation,
                    "torch_version": torch_version,
                    "transformers_version": transformers_version,
                    "max_new_tokens": max_new_tokens,
                    "decoding": "greedy",
                    "residual_checkpoint_path": residual_checkpoint_path,
                    "residual_checkpoint_sha256": residual_checkpoint_sha256,
                    "residual_checkpoint_step": residual_checkpoint_step,
                    "residual_scale": residual_scale,
                    "residual_base_mode": residual_base_mode,
                    "residual_feature_mode": residual_feature_mode,
                    "shuffle_seed": shuffle_seed,
                },
            )
            result_by_key[(case_id, variant)] = row
        _write_results_atomic(results_path, cases, result_by_key, variants=variants)

        # The next case may be longer than the current one.  Explicitly release
        # all per-case caches before allocating its source/native/mapped arms.
        # Relying on reassignment keeps the previous six variant caches live
        # during the next prefill and can exhaust an 80 GB H100 at 16K.
        states.clear()
        source_output = None
        source_prefix_tensor = None
        source_cache = None
        target_source_cache = None
        mapped_layers = None
        mapped_cache = None
        target_prefix_cache = None
        native_state = None
        native_logits = None
        native_generated = None
        shuffled = None
        residual_base = None
        residual_layers = None
        prefix = None
        probe = None
        no_context = None
        logits = None
        cache = None
        generated = None
        row = None
        pos = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ordered = _ordered_results(cases, result_by_key, variants=variants)
    validate_results(ordered, cases)
    return ordered


def _result_row(**kwargs: Any) -> dict[str, Any]:
    torch = _torch()
    native_logits = kwargs["native_logits"]
    candidate_logits = kwargs["candidate_logits"]
    native_generated = kwargs["native_generated"]
    generated = kwargs["generated"]
    kl32 = _oracle_forced_kl32(
        kwargs["model"],
        native_logits,
        candidate_logits,
        kwargs["native_cache"],
        kwargs["candidate_cache"],
        native_generated,
    )
    first_kl = _kl_divergence(native_logits, candidate_logits)
    native_top = int(torch.argmax(native_logits, dim=-1).item())
    cand_top = int(torch.argmax(candidate_logits, dim=-1).item())
    compare = max(1, len(native_generated))
    agreement = (
        sum(a == b for a, b in zip(native_generated, generated, strict=False)) / compare
    )
    max_new_tokens = int(kwargs["max_new_tokens"])
    return {
        "schema_version": RESULT_SCHEMA,
        "case_id": kwargs["case_id"],
        "variant": kwargs["variant"],
        "response": extract_final_response(kwargs["tokenizer"], generated),
        "first_token_id": generated[0] if generated else None,
        "continuation_token_ids": generated,
        "generation_truncated": bool(
            len(generated) == max_new_tokens
            and (
                not generated
                or generated[-1]
                not in _eos_token_ids(kwargs["tokenizer"], kwargs["model"])
            )
        ),
        "prefix_token_count": kwargs["prefix_count"],
        "probe_token_count": kwargs["probe_count"],
        "prefix_token_sha256": kwargs["prefix_hash"],
        "probe_token_sha256": kwargs["probe_hash"],
        "needle_normalized_positions": kwargs["positions"],
        "first_token_kl": first_kl,
        "kl32": kl32,
        "first_token_top1_agreement": 1.0 if native_top == cand_top else 0.0,
        "continuation_token_agreement": agreement,
        **kwargs["provenance"],
    }


def _prefill(model: Any, input_ids: Any) -> tuple[Any, Any]:
    torch = _torch()
    with torch.inference_mode():
        output = model(input_ids=input_ids, use_cache=True)
    return output.logits[:, -1, :].detach(), to_legacy_cache(output.past_key_values)


def _consume_probe(model: Any, probe: Any, legacy_cache: Any) -> tuple[Any, Any]:
    torch = _torch()
    legacy = to_legacy_cache(legacy_cache)
    prefix_length = int(legacy[0][0].shape[2])
    moved = tuple(
        (key.to(device=probe.device), value.to(device=probe.device))
        for key, value in legacy
    )
    dynamic = create_dynamic_cache(moved)
    positions = torch.arange(
        prefix_length,
        prefix_length + int(probe.shape[1]),
        device=probe.device,
        dtype=torch.long,
    )
    with torch.inference_mode():
        output = model(
            input_ids=probe,
            past_key_values=dynamic,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
        )
    return output.logits[:, -1, :].detach(), to_legacy_cache(output.past_key_values)


def _greedy_generate(
    model: Any, logits: Any, legacy_cache: Any, *, tokenizer: Any, max_new_tokens: int
) -> list[int]:
    torch = _torch()
    legacy = to_legacy_cache(legacy_cache)
    device = logits.device
    dynamic = create_dynamic_cache(
        tuple((k.to(device=device), v.to(device=device)) for k, v in legacy)
    )
    position = int(legacy[0][0].shape[2])
    eos_ids = _eos_token_ids(tokenizer, model)
    next_logits = logits
    generated: list[int] = []
    for offset in range(max_new_tokens):
        token = torch.argmax(next_logits, dim=-1, keepdim=True)
        token_id = int(token.item())
        generated.append(token_id)
        if token_id in eos_ids:
            break
        cache_position = torch.tensor(
            [position + offset], device=device, dtype=torch.long
        )
        with torch.inference_mode():
            output = model(
                input_ids=token,
                past_key_values=dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        dynamic = output.past_key_values
        next_logits = output.logits[:, -1, :]
    return generated


def _oracle_forced_kl32(
    model: Any,
    native_logits: Any,
    candidate_logits: Any,
    native_cache: Any,
    candidate_cache: Any,
    continuation: Sequence[int],
) -> float | None:
    if not continuation:
        return None
    torch = _torch()
    device = native_cache[0][0].device
    native_dynamic = create_dynamic_cache(to_legacy_cache(native_cache))
    cand_dynamic = create_dynamic_cache(
        tuple(
            (k.to(device=device), v.to(device=device))
            for k, v in to_legacy_cache(candidate_cache)
        )
    )
    limit = min(ORACLE_KL_TOKENS, len(continuation))
    losses = [_kl_divergence(native_logits, candidate_logits)]
    native_position = int(native_cache[0][0].shape[2])
    candidate_position = int(candidate_cache[0][0].shape[2])
    for offset, token_id in enumerate(continuation[: limit - 1]):
        token = torch.tensor([[int(token_id)]], device=device, dtype=torch.long)
        native_cache_position = torch.tensor(
            [native_position + offset], device=device, dtype=torch.long
        )
        candidate_cache_position = torch.tensor(
            [candidate_position + offset], device=device, dtype=torch.long
        )
        with torch.inference_mode():
            native_out = model(
                input_ids=token,
                past_key_values=native_dynamic,
                cache_position=native_cache_position,
                position_ids=native_cache_position.unsqueeze(0),
                use_cache=True,
            )
            cand_out = model(
                input_ids=token,
                past_key_values=cand_dynamic,
                cache_position=candidate_cache_position,
                position_ids=candidate_cache_position.unsqueeze(0),
                use_cache=True,
            )
        losses.append(
            _kl_divergence(native_out.logits[:, -1, :], cand_out.logits[:, -1, :])
        )
        native_dynamic = native_out.past_key_values
        cand_dynamic = cand_out.past_key_values
    return sum(losses) / len(losses) if losses else None


def _kl_divergence(native_logits: Any, candidate_logits: Any) -> float:
    torch = _torch()
    native_logp = torch.nn.functional.log_softmax(native_logits.float(), dim=-1)
    cand_logp = torch.nn.functional.log_softmax(candidate_logits.float(), dim=-1)
    native_p = native_logp.exp()
    return float(
        (native_p * (native_logp - cand_logp)).sum(dim=-1).mean().detach().cpu().item()
    )


def _shuffle_cache(
    cache: Any, *, seed: int, device: Any
) -> tuple[tuple[Any, Any], ...]:
    """Break key/value binding while preserving each cache marginal.

    Permuting keys and values together is not a negative control: attention over
    a fully visible prefix is invariant to a joint sequence permutation.  Keep
    the position-encoded keys fixed and independently permute values instead.
    This preserves tensor shapes and the key/value marginals but destroys which
    cached content is retrieved by each attention score.
    """
    torch = _torch()
    result = []
    for layer_index, (key, value) in enumerate(to_legacy_cache(cache)):
        length = int(key.shape[2])
        generator = torch.Generator(device="cpu").manual_seed(seed + layer_index)
        perm = torch.randperm(length, generator=generator, device="cpu").to(
            device=value.device
        )
        result.append(
            (
                key.to(device=device),
                value.index_select(2, perm).to(device=device),
            )
        )
    return tuple(result)


def _stable_seed(case_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _require_tokenizer_identity(source_tokenizer: Any, target_tokenizer: Any) -> None:
    """Fail early when loaded tokenizers expose different global identities.

    The per-case token ID check remains authoritative for the exact frozen input.
    Hugging Face tokenizers additionally expose their full vocabulary and special
    token configuration, which lets public runs reject a mismatch before a prefill.
    """

    source_get_vocab = getattr(source_tokenizer, "get_vocab", None)
    target_get_vocab = getattr(target_tokenizer, "get_vocab", None)
    if callable(source_get_vocab) != callable(target_get_vocab):
        raise ValueError("source and target tokenizer identity cannot be compared")
    if callable(source_get_vocab) and source_get_vocab() != target_get_vocab():
        raise ValueError("source and target tokenizer vocabularies differ")
    for field in ("special_tokens_map", "chat_template"):
        source_value = getattr(source_tokenizer, field, None)
        target_value = getattr(target_tokenizer, field, None)
        if source_value != target_value:
            raise ValueError(f"source and target tokenizer {field} differ")


def _require_evaluation_compatibility(
    source_model: Any,
    target_model: Any,
    *,
    mapper: TransferMapArtifact,
    residual: SameLayerLowRankKVResidual | None,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
    residual_base_mode: str | None,
    residual_feature_mode: str | None,
) -> tuple[Any, Any]:
    """Allow unequal decoder depths only for a validated mapper/residual pair."""

    source = infer_model_shape(source_model.config)
    target = infer_model_shape(target_model.config)
    if (source.kv_heads, source.head_dim) != (target.kv_heads, target.head_dim):
        raise ValueError(
            "evaluation requires identical source/target KV heads and head_dim"
        )
    if source.layers == target.layers:
        return source, target
    if residual is not None and residual_base_mode != "ridge":
        raise ValueError(
            "differing source/target layer counts require a ridge-based residual checkpoint"
        )

    expected_pins = (
        ("source_model_id", source_model_id),
        ("source_revision", source_revision),
        ("target_model_id", target_model_id),
        ("target_revision", target_revision),
    )
    for field, expected in expected_pins:
        if getattr(mapper, field, None) != expected:
            raise ValueError(
                f"mapper {field}={getattr(mapper, field, None)!r} does not match {expected!r}"
            )
    if mapper.source_kv_heads != source.kv_heads:
        raise ValueError(
            f"mapper source KV heads {mapper.source_kv_heads} do not match source {source.kv_heads}"
        )
    if mapper.head_dim != source.head_dim:
        raise ValueError(
            f"mapper head_dim {mapper.head_dim} does not match source {source.head_dim}"
        )

    layer_maps = tuple(mapper.layer_maps)
    target_indices = [layer.target_layer for layer in layer_maps]
    if target_indices != list(range(target.layers)):
        raise ValueError(
            "mapper must produce exactly one ordered cache for every target layer"
        )
    for layer_map in layer_maps:
        if not layer_map.source_layers or any(
            index < 0 or index >= source.layers for index in layer_map.source_layers
        ):
            raise ValueError(
                f"mapper target layer {layer_map.target_layer} has invalid source layers"
            )
        expected_input_dim = (
            len(layer_map.source_layers) * source.kv_heads * source.head_dim
        )
        for kind, head_maps in (
            ("key", layer_map.key_maps),
            ("value", layer_map.value_maps),
        ):
            if [head.target_head for head in head_maps] != list(
                range(target.kv_heads)
            ):
                raise ValueError(
                    f"mapper target layer {layer_map.target_layer} {kind} heads do not cover target KV heads"
                )
            for head_map in head_maps:
                if (
                    head_map.target_layer != layer_map.target_layer
                    or head_map.source_layers != layer_map.source_layers
                    or head_map.kind != kind
                ):
                    raise ValueError("mapper head metadata is inconsistent")
                if tuple(head_map.weights.shape) != (
                    expected_input_dim,
                    target.head_dim,
                ):
                    raise ValueError("mapper weights have incompatible KV dimensions")
                if tuple(head_map.x_mean.shape) != (expected_input_dim,):
                    raise ValueError("mapper x_mean has incompatible KV dimensions")
                if tuple(head_map.y_mean.shape) != (target.head_dim,):
                    raise ValueError("mapper y_mean has incompatible KV dimensions")

    if residual is None:
        return source, target

    feature_mode = residual_feature_mode or "base"
    expected_input_dim = _residual_input_dim(mapper, feature_mode)  # type: ignore[arg-type]
    expected_residual = {
        "layers": target.layers,
        "heads": target.kv_heads,
        "head_dim": target.head_dim,
        "input_dim": expected_input_dim,
    }
    for field, expected in expected_residual.items():
        if int(getattr(residual, field, -1)) != expected:
            raise ValueError(
                f"residual {field}={getattr(residual, field, None)!r} does not match target {expected}"
            )
    return source, target


def _require_cache_geometry(cache: Any, *, expected: Any, label: str) -> None:
    layers = normalise_cache_layers(cache)
    if len(layers) != expected.layers:
        raise ValueError(
            f"{label} cache has {len(layers)} layers, expected {expected.layers}"
        )
    for index, layer in enumerate(layers):
        for kind, tensor in (("key", layer.keys), ("value", layer.values)):
            shape = tuple(int(value) for value in tensor.shape)
            if len(shape) != 4 or shape[1] != expected.kv_heads or shape[-1] != expected.head_dim:
                raise ValueError(
                    f"{label} layer {index} {kind} cache has incompatible KV geometry {shape}"
                )


def _validate_resume_rows(
    rows: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    *,
    variants: Sequence[str],
) -> None:
    if not rows:
        return
    case_ids = {str(case["id"]) for case in cases}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (str(row.get("case_id")), str(row.get("variant")))
        if key in seen:
            raise ValueError(f"cannot resume: duplicate result for {key[0]}/{key[1]}")
        seen.add(key)
        if key[0] not in case_ids or key[1] not in variants:
            raise ValueError(f"cannot resume: unexpected result for {key[0]}/{key[1]}")
        # Validate individual row shape by completing missing required variants with itself later is not possible.
        if row.get("schema_version") != RESULT_SCHEMA:
            raise ValueError("cannot resume: unsupported schema_version")


def _validate_resume_provenance(
    rows: Sequence[Mapping[str, Any]], **expected: Any
) -> None:
    for row in rows:
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(
                    f"cannot resume: {row.get('case_id')}/{row.get('variant')} has {field}={row.get(field)!r}, expected {value!r}"
                )


def _validate_resume_canonical(
    result_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    case_id: str,
    variants: Sequence[str],
    prefix_hash: str,
    probe_hash: str,
    positions: Sequence[float],
) -> None:
    for variant in variants:
        row = result_by_key.get((case_id, variant))
        if row is None:
            continue
        if (
            row.get("prefix_token_sha256") != prefix_hash
            or row.get("probe_token_sha256") != probe_hash
            or [float(x) for x in row.get("needle_normalized_positions", [])]
            != [float(x) for x in positions]
        ):
            raise ValueError(
                f"cannot resume: {case_id}/{variant} token hashes or needle positions changed"
            )


def _ordered_results(
    cases: Sequence[Mapping[str, Any]],
    result_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    variants: Sequence[str],
) -> list[dict[str, Any]]:
    return [
        dict(result_by_key[(str(case["id"]), variant)])
        for case in cases
        for variant in variants
        if (str(case["id"]), variant) in result_by_key
    ]


def _write_results_atomic(
    path: Path,
    cases: Sequence[Mapping[str, Any]],
    result_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    variants: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _ordered_results(cases, result_by_key, variants=variants)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    return [
        int(token)
        for token in tokenizer.encode(text, add_special_tokens=add_special_tokens)
    ]


def run_from_pipeline(
    *,
    config_path: Path,
    run_dir: Path,
    cases_path: Path,
    results_path: Path,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    residual_checkpoint: Path | None = None,
    residual_scale: float | None = None,
    source_device: str | None = None,
    target_device: str | None = None,
    shuffle_seed: int = 0,
) -> list[dict[str, Any]]:
    from .config import load_config

    config = load_config(config_path)
    pipeline = RealKvTransferPipeline(config, run_dir)
    pipeline._require_passed("fit")
    cases = read_jsonl(cases_path)
    validate_cases(cases)
    mapper_path = pipeline.selected_mapper_path()
    if not mapper_path.is_file():
        relocated = pipeline.run_dir / "fit" / mapper_path.name
        if relocated.is_file():
            mapper_path = relocated
        else:
            raise FileNotFoundError(
                f"selected mapper is unavailable at {mapper_path} or {relocated}"
            )
    if source_device is None and target_device is None:
        source_loaded = pipeline.load_model(config.source)
        target_loaded = pipeline.load_model(config.target)
    else:
        if config.runtime is None:
            raise ValueError("explicit model devices require a runtime configuration")
        source_device = source_device or config.runtime.device
        target_device = target_device or config.runtime.device
        common = {
            "cache_dir": os.environ.get("HF_HUB_CACHE"),
            "token": os.environ.get("HF_TOKEN"),
            "torch_dtype": config.runtime.dtype,
            "local_files_only": config.runtime.local_files_only,
            "extra_model_kwargs": {
                "attn_implementation": config.runtime.attention_implementation
            },
        }
        source_loaded = load_pinned_checkpoint(
            PinnedCheckpoint(config.source.model_id, config.source.revision),
            device_map={"": source_device},
            **common,
        )
        target_loaded = load_pinned_checkpoint(
            PinnedCheckpoint(config.target.model_id, config.target.revision),
            device_map={"": target_device},
            **common,
        )
    target_device_obj = _model_device(target_loaded.model)
    mapper = load_mapper_artifact(
        mapper_path, device=str(target_device_obj), dtype=_runtime_dtype(config)
    )
    torch = _torch()
    torch.manual_seed(config.runtime.seed if config.runtime is not None else 0)
    mapper_digest = file_sha256(mapper_path)
    residual = None
    residual_metadata: dict[str, Any] = {}
    if residual_checkpoint is not None:
        residual, residual_metadata = load_residual_for_inference(
            residual_checkpoint,
            torch=torch,
            device=target_device_obj,
            dtype=_runtime_dtype(config),
            mapper_digest=mapper_digest,
            residual_scale=residual_scale,
        )
    return run_cases(
        cases=cases,
        results_path=results_path,
        source_model=source_loaded.model,
        target_model=target_loaded.model,
        source_tokenizer=source_loaded.tokenizer,
        target_tokenizer=target_loaded.tokenizer,
        mapper=mapper,
        source_rope=QwenRotaryAdapter(source_loaded.model),
        target_rope=QwenRotaryAdapter(target_loaded.model),
        source_model_id=config.source.model_id,
        source_revision=config.source.revision,
        target_model_id=config.target.model_id,
        target_revision=config.target.revision,
        mapper_path=str(mapper_path.resolve()),
        mapper_sha256=mapper_digest,
        runtime_dtype=config.runtime.dtype if config.runtime is not None else "unknown",
        attention_implementation=config.runtime.attention_implementation
        if config.runtime is not None
        else "unknown",
        torch_version=str(torch.__version__),
        transformers_version=_package_version("transformers"),
        max_new_tokens=max_new_tokens,
        residual=residual,
        residual_checkpoint_path=str(residual_checkpoint.resolve())
        if residual_checkpoint is not None
        else None,
        residual_checkpoint_sha256=file_sha256(residual_checkpoint)
        if residual_checkpoint is not None
        else None,
        residual_checkpoint_step=residual_metadata.get("step"),
        residual_scale=float(residual.scale) if residual is not None else None,
        residual_base_mode=residual_metadata.get("base_mode"),
        residual_feature_mode=residual_metadata.get("feature_mode"),
        shuffle_seed=shuffle_seed,
    )


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _validate_complete(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> None:
    validate_results(
        [row for row in results if row["variant"] in REQUIRED_VARIANTS], cases
    )


def run_self_check() -> dict[str, Any]:
    """Exercise the real Transformers Qwen cache path without external artifacts.

    This is an installation and integration check, not a benchmark result. The
    tiny model is randomly initialized and the returned payload labels it as such.
    """

    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - handled by the public CLI
        raise RuntimeError("self-check requires transformers") from exc

    from .mapper import LinearHeadMap, TargetLayerMap

    torch = _torch()

    class _SelfCheckTokenizer:
        eos_token_id = 2

        @staticmethod
        def encode(text: str, *, add_special_tokens: bool) -> list[int]:
            tokens = [10 + ord(character) % 50 for character in text]
            return ([1] if add_special_tokens else []) + tokens

        @staticmethod
        def decode(token_ids: Sequence[int], *, skip_special_tokens: bool) -> str:
            del skip_special_tokens
            return ":".join(str(int(token)) for token in token_ids)

        @staticmethod
        def convert_tokens_to_ids(token: str) -> int:
            return {"<think>": 62, "</think>": 63}.get(token, -1)

        @staticmethod
        def convert_ids_to_tokens(token_id: int) -> str:
            return {62: "<think>", 63: "</think>"}.get(token_id, "<unk>")

    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=1024,
        rope_theta=1_000_000.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(7)
    source = transformers.Qwen3ForCausalLM(config).eval()
    target = transformers.Qwen3ForCausalLM(config).eval()
    target.load_state_dict(source.state_dict())

    def head_map(head: int, kind: Literal["key", "value"]) -> LinearHeadMap:
        weights = torch.zeros((16, 8))
        weights[head * 8 : (head + 1) * 8] = torch.eye(8)
        return LinearHeadMap(
            weights=weights,
            x_mean=torch.zeros(16),
            y_mean=torch.zeros(8),
            source_layers=(0,),
            target_layer=0,
            target_head=head,
            kind=kind,
            ridge_lambda=0.0,
        )

    mapper = TransferMapArtifact(
        source_model_id="self-check-source",
        source_revision="a" * 40,
        target_model_id="self-check-target",
        target_revision="b" * 40,
        layer_maps=(
            TargetLayerMap(
                target_layer=0,
                source_layers=(0,),
                key_maps=tuple(head_map(head, "key") for head in range(2)),
                value_maps=tuple(head_map(head, "value") for head in range(2)),
            ),
        ),
        source_kv_heads=2,
        head_dim=8,
    )
    cases = import_ruler_rows(
        [
            {
                "input": "Memorize this number 1234567.\nWhat is the number?",
                "outputs": ["1234567"],
                "answer_prefix": " ",
                "length": 64,
                "token_position_answer": 4,
            }
        ],
        task="niah_single_2",
        context_length=64,
        source="synthetic-public-self-check",
    )
    tokenizer = _SelfCheckTokenizer()
    with tempfile.TemporaryDirectory(prefix="ruler-recall-self-check-") as directory:
        results = run_cases(
            cases=cases,
            results_path=Path(directory) / "results.jsonl",
            source_model=source,
            target_model=target,
            source_tokenizer=tokenizer,
            target_tokenizer=tokenizer,
            mapper=mapper,
            source_rope=QwenRotaryAdapter(source),
            target_rope=QwenRotaryAdapter(target),
            source_model_id="self-check-source",
            source_revision="a" * 40,
            target_model_id="self-check-target",
            target_revision="b" * 40,
            mapper_path="in-memory-identity",
            mapper_sha256=mapper.digest(),
            runtime_dtype="float32",
            attention_implementation="sdpa",
            torch_version=str(torch.__version__),
            transformers_version=str(transformers.__version__),
            max_new_tokens=2,
        )
        report = evaluate(cases, results)
    return {
        "complete": True,
        "self_check": True,
        "synthetic": True,
        "benchmark_claim_eligible": False,
        "model_class": "Qwen3ForCausalLM",
        "case_count": len(cases),
        "result_count": len(results),
        "variants": sorted(str(row["variant"]) for row in results),
        "all_kl32_finite": all(_finite_nonnegative(row.get("kl32")) for row in results),
        "evaluation_schema": report["schema_version"],
    }


def _finite_nonnegative(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number >= 0 and number != float("inf") and number == number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="run a synthetic real-Qwen integration check; never a benchmark claim",
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--residual-checkpoint", type=Path, default=None)
    parser.add_argument("--residual-scale", type=float, default=None)
    parser.add_argument("--source-device", default=None)
    parser.add_argument("--target-device", default=None)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.self_check:
        try:
            payload = run_self_check()
        except (ImportError, RuntimeError, ValueError) as exc:
            parser.exit(2, f"RULER recall self-check error: {exc}\n")
        print(json.dumps(payload, sort_keys=True))
        return 0
    missing = [
        flag
        for flag, value in (
            ("--config", args.config),
            ("--run-dir", args.run_dir),
            ("--cases", args.cases),
            ("--results", args.results),
        )
        if value is None
    ]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    if args.residual_scale is not None and args.residual_checkpoint is None:
        parser.error("--residual-scale requires --residual-checkpoint")
    try:
        results = run_from_pipeline(
            config_path=args.config,
            run_dir=args.run_dir,
            cases_path=args.cases,
            results_path=args.results,
            max_new_tokens=args.max_new_tokens,
            residual_checkpoint=args.residual_checkpoint,
            residual_scale=args.residual_scale,
            source_device=args.source_device,
            target_device=args.target_device,
            shuffle_seed=args.shuffle_seed,
        )
    except (
        FileNotFoundError,
        ImportError,
        PipelineError,
        RuntimeError,
        ValueError,
    ) as exc:
        parser.exit(2, f"RULER recall KV benchmark error: {exc}\n")
    cases = read_jsonl(args.cases)
    _validate_complete(cases, results)
    if args.report is not None:
        atomic_write_json(args.report, evaluate(cases, results))
    print(
        json.dumps(
            {
                "complete": True,
                "case_count": len(cases),
                "result_count": len(results),
                "results": str(args.results),
                "report": str(args.report) if args.report is not None else None,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
