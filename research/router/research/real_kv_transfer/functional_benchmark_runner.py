"""Run the functional benchmark against real source and target checkpoints.

This entrypoint consumes a completed real-transfer run directory, including its
selected mapper, and writes result JSONL accepted by ``functional_benchmark``.
It keeps the cache split at the case's prefix/probe boundary rather than at the
last token, which is essential for testing whether transferred context is usable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .functional_benchmark import (
    REQUIRED_VARIANTS,
    RESULT_SCHEMA,
    evaluate,
    read_jsonl,
    validate_cases,
    validate_results,
)
from .mapper import TransferMapArtifact, load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import (
    PinnedCheckpoint,
    QwenRotaryAdapter,
    infer_model_shape,
    load_pinned_checkpoint,
)
from .pipeline import PipelineError, RealKvTransferPipeline, _model_device, _runtime_dtype, _torch
from .residual_rollout import (
    SameLayerLowRankKVResidual,
    _cache_to_device,
    _source_cache_rope_for_device,
    apply_residual,
    load_residual_for_inference,
)

RIDGE_NN_VARIANT = "ridge_nn"


def canonical_token_ids(tokenizer: Any, case: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """Build the frozen raw-token split documented by the benchmark."""

    prefix = _encode(tokenizer, str(case["prefix"]) + "\n\n", add_special_tokens=True)
    probe = _encode(tokenizer, str(case["probe"]), add_special_tokens=False)
    if not prefix:
        raise ValueError(f"{case['id']}: tokenizer produced an empty prefix")
    if not probe:
        raise ValueError(f"{case['id']}: tokenizer produced an empty probe")
    return prefix, probe


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    payload = ",".join(str(int(token)) for token in token_ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_final_response(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Decode the externally visible answer, excluding a closed Qwen think block."""

    tokens = [int(token) for token in token_ids]
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        opening_id = convert("<think>")
        closing_id = convert("</think>")
        convert_back = getattr(tokenizer, "convert_ids_to_tokens", None)
        valid_opening_id = isinstance(opening_id, int) and opening_id >= 0
        valid_closing_id = isinstance(closing_id, int) and closing_id >= 0
        is_opening_token = valid_opening_id and (
            not callable(convert_back) or convert_back(opening_id) == "<think>"
        )
        is_closing_token = valid_closing_id and (
            not callable(convert_back) or convert_back(closing_id) == "</think>"
        )
        if (
            is_closing_token
            and closing_id in tokens
        ):
            last_close = len(tokens) - 1 - tokens[::-1].index(closing_id)
            tokens = tokens[last_close + 1 :]
        elif (
            is_opening_token
            and opening_id in tokens
        ):
            return ""
    return str(tokenizer.decode(tokens, skip_special_tokens=True)).strip()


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
    max_new_tokens: int = 512,
    residual: SameLayerLowRankKVResidual | None = None,
    residual_checkpoint_path: str | None = None,
    residual_checkpoint_sha256: str | None = None,
    residual_checkpoint_step: int | None = None,
    residual_scale: float | None = None,
) -> list[dict[str, Any]]:
    """Run required arms and an optional ridge-plus-residual arm."""

    validate_cases(cases)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    _require_exact_architecture(source_model, target_model)
    if residual is None and any(
        value is not None
        for value in (
            residual_checkpoint_path,
            residual_checkpoint_sha256,
            residual_checkpoint_step,
            residual_scale,
        )
    ):
        raise ValueError("residual checkpoint provenance requires a loaded residual")
    variants = REQUIRED_VARIANTS + ((RIDGE_NN_VARIANT,) if residual is not None else ())

    existing = read_jsonl(results_path) if results_path.exists() else []
    validate_results(existing, cases)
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
    )
    result_by_key = {
        (str(result["case_id"]), str(result["variant"])): dict(result) for result in existing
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
        for variant in variants:
            resumed = result_by_key.get((case_id, variant))
            if resumed is not None and (
                resumed.get("prefix_token_sha256") != prefix_hash
                or resumed.get("probe_token_sha256") != probe_hash
            ):
                raise ValueError(f"cannot resume: {case_id}/{variant} token hashes changed")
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
        if not no_context_ids:
            raise ValueError(f"{case_id}: tokenizer produced an empty no-context prompt")
        no_context = torch.tensor([no_context_ids], device=target_device, dtype=torch.long)

        source_cache = None
        target_source_cache = None
        mapped_cache = None
        mapped_layers = None
        if pending.intersection({"direct", "mapped", RIDGE_NN_VARIANT}):
            source_prefix_tensor = torch.tensor(
                [source_prefix], device=source_device, dtype=torch.long
            )
            with torch.inference_mode():
                source_output = source_model(input_ids=source_prefix_tensor, use_cache=True)
            source_cache = to_legacy_cache(source_output.past_key_values)
            # The target consumes every injected cache.  Move direct reuse as
            # well as mapped input across the device boundary for split-GPU runs.
            target_source_cache = _cache_to_device(source_cache, target_device)
        if pending.intersection({"mapped", RIDGE_NN_VARIANT}):
            positions = torch.arange(len(source_prefix), device=target_device, dtype=torch.long)
            mapped_layers = map_source_cache_to_target_cache(
                target_source_cache,
                mapper,
                positions=positions,
                source_rope=mapping_source_rope,
                target_rope=target_rope,
            )
            mapped_cache = tuple((layer.keys, layer.values) for layer in mapped_layers)

        states: dict[str, tuple[Any, Any]] = {}
        if "target_native" in pending:
            _, target_prefix_cache = _prefill(target_model, prefix)
            states["target_native"] = _consume_probe(
                target_model, probe, target_prefix_cache
            )
        if "direct" in pending:
            states["direct"] = _consume_probe(
                target_model,
                probe,
                tuple(
                    (layer.keys, layer.values) for layer in target_source_cache
                ),
            )
        if "mapped" in pending:
            states["mapped"] = _consume_probe(target_model, probe, mapped_cache)
        if RIDGE_NN_VARIANT in pending:
            if residual is None or mapped_layers is None:
                raise RuntimeError("ridge_nn requires a loaded residual and mapped cache")
            residual_positions = torch.arange(
                len(source_prefix), device=target_device, dtype=torch.long
            )
            residual_layers = apply_residual(
                mapped_layers,
                residual,
                positions=residual_positions,
                source_rope=target_rope,
                target_rope=target_rope,
            )
            residual_cache = tuple((layer.keys, layer.values) for layer in residual_layers)
            states[RIDGE_NN_VARIANT] = _consume_probe(
                target_model, probe, residual_cache
            )
        if "no_context" in pending:
            states["no_context"] = _prefill(target_model, no_context)

        for variant in variants:
            if variant not in pending:
                continue
            logits, cache = states[variant]
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
            )
            row = {
                "schema_version": RESULT_SCHEMA,
                "case_id": case_id,
                "variant": variant,
                "response": extract_final_response(target_tokenizer, generated),
                "first_token_id": generated[0] if generated else None,
                "continuation_token_ids": generated,
                "generation_truncated": bool(
                    len(generated) == max_new_tokens
                    and (
                        not generated
                        or generated[-1]
                        not in _eos_token_ids(target_tokenizer, target_model)
                    )
                ),
                "prefix_token_count": len(target_prefix),
                "probe_token_count": len(target_probe),
                "prefix_token_sha256": prefix_hash,
                "probe_token_sha256": probe_hash,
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
            }
            result_by_key[(case_id, variant)] = row
        _write_results_atomic(results_path, cases, result_by_key)

    ordered = _ordered_results(cases, result_by_key, variants=variants)
    validate_results(ordered, cases)
    return ordered


def run_from_pipeline(
    *,
    config_path: Path,
    run_dir: Path,
    cases_path: Path,
    results_path: Path,
    max_new_tokens: int,
    residual_checkpoint: Path | None = None,
    residual_scale: float | None = None,
    source_device: str | None = None,
    target_device: str | None = None,
) -> list[dict[str, Any]]:
    """Load a fitted real-transfer pipeline and execute the functional suite."""

    from .config import load_config

    config = load_config(config_path)
    pipeline = RealKvTransferPipeline(config, run_dir)
    pipeline._require_passed("fit")
    cases = read_jsonl(cases_path)
    validate_cases(cases)

    mapper_path = pipeline.selected_mapper_path()
    if not mapper_path.is_file():
        relocated_mapper = pipeline.run_dir / "fit" / mapper_path.name
        if relocated_mapper.is_file():
            mapper_path = relocated_mapper
        else:
            raise FileNotFoundError(
                f"selected mapper is unavailable at {mapper_path} or {relocated_mapper}"
            )
    if source_device is None and target_device is None:
        source_loaded = pipeline.load_model(config.source)
        target_loaded = pipeline.load_model(config.target)
    else:
        if config.runtime is None:
            raise ValueError("explicit model devices require a runtime configuration")
        source_device = source_device or config.runtime.device
        target_device = target_device or config.runtime.device
        common_load_kwargs = {
            "cache_dir": os.environ.get("HF_HUB_CACHE"),
            "token": os.environ.get("HF_TOKEN"),
            "torch_dtype": config.runtime.dtype,
            "local_files_only": config.runtime.local_files_only,
            "extra_model_kwargs": {
                "attn_implementation": config.runtime.attention_implementation
            },
        }
        source_loaded = load_pinned_checkpoint(
            PinnedCheckpoint(
                model_id=config.source.model_id,
                revision=config.source.revision,
            ),
            device_map={"": source_device},
            **common_load_kwargs,
        )
        target_loaded = load_pinned_checkpoint(
            PinnedCheckpoint(
                model_id=config.target.model_id,
                revision=config.target.revision,
            ),
            device_map={"": target_device},
            **common_load_kwargs,
        )
    source_model = source_loaded.model
    target_model = target_loaded.model
    target_device = _model_device(target_model)
    mapper = load_mapper_artifact(
        mapper_path,
        device=str(target_device),
        dtype=_runtime_dtype(config),
    )
    torch = _torch()
    torch.manual_seed(config.runtime.seed if config.runtime is not None else 0)
    mapper_sha256 = file_sha256(mapper_path)
    residual = None
    residual_metadata: dict[str, Any] = {}
    if residual_checkpoint is not None:
        if not residual_checkpoint.is_file():
            raise FileNotFoundError(
                f"residual checkpoint is unavailable at {residual_checkpoint}"
            )
        residual, residual_metadata = load_residual_for_inference(
            residual_checkpoint,
            torch=torch,
            device=target_device,
            dtype=_runtime_dtype(config),
            base_mode="ridge",
            feature_mode="base",
            mapper_digest=mapper_sha256,
            residual_scale=residual_scale,
        )
    return run_cases(
        cases=cases,
        results_path=results_path,
        source_model=source_model,
        target_model=target_model,
        source_tokenizer=source_loaded.tokenizer,
        target_tokenizer=target_loaded.tokenizer,
        mapper=mapper,
        source_rope=QwenRotaryAdapter(source_model),
        target_rope=QwenRotaryAdapter(target_model),
        source_model_id=config.source.model_id,
        source_revision=config.source.revision,
        target_model_id=config.target.model_id,
        target_revision=config.target.revision,
        mapper_path=str(mapper_path.resolve()),
        mapper_sha256=mapper_sha256,
        runtime_dtype=config.runtime.dtype if config.runtime is not None else "unknown",
        attention_implementation=(
            config.runtime.attention_implementation
            if config.runtime is not None
            else "unknown"
        ),
        torch_version=str(torch.__version__),
        transformers_version=_package_version("transformers"),
        max_new_tokens=max_new_tokens,
        residual=residual,
        residual_checkpoint_path=(
            str(residual_checkpoint.resolve()) if residual_checkpoint is not None else None
        ),
        residual_checkpoint_sha256=(
            file_sha256(residual_checkpoint) if residual_checkpoint is not None else None
        ),
        residual_checkpoint_step=residual_metadata.get("step"),
        residual_scale=float(residual.scale) if residual is not None else None,
    )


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
        (key.to(device=probe.device), value.to(device=probe.device)) for key, value in legacy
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
    model: Any,
    logits: Any,
    legacy_cache: Any,
    *,
    tokenizer: Any,
    max_new_tokens: int,
) -> list[int]:
    torch = _torch()
    legacy = to_legacy_cache(legacy_cache)
    device = logits.device
    moved = tuple((key.to(device=device), value.to(device=device)) for key, value in legacy)
    dynamic = create_dynamic_cache(moved)
    position = int(moved[0][0].shape[2])
    eos_ids = _eos_token_ids(tokenizer, model)
    next_logits = logits
    generated: list[int] = []
    for offset in range(max_new_tokens):
        token = torch.argmax(next_logits, dim=-1, keepdim=True)
        token_id = int(token.item())
        generated.append(token_id)
        if token_id in eos_ids:
            break
        cache_position = torch.tensor([position + offset], device=device, dtype=torch.long)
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


def _require_exact_architecture(source_model: Any, target_model: Any) -> None:
    source = infer_model_shape(source_model.config)
    target = infer_model_shape(target_model.config)
    source_geometry = (source.layers, source.kv_heads, source.head_dim)
    target_geometry = (target.layers, target.kv_heads, target.head_dim)
    if source_geometry != target_geometry:
        raise ValueError(
            "functional direct-cache benchmark requires identical layer/KV geometry; "
            f"source={source_geometry}, target={target_geometry}"
        )


def _validate_resume_provenance(
    rows: Sequence[Mapping[str, Any]],
    **expected: Any,
) -> None:
    for row in rows:
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(
                    f"cannot resume: {row.get('case_id')}/{row.get('variant')} has "
                    f"{field}={row.get(field)!r}, expected {value!r}"
                )


def _ordered_results(
    cases: Sequence[Mapping[str, Any]],
    result_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    variants: Sequence[str] = REQUIRED_VARIANTS,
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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    variants = REQUIRED_VARIANTS + (
        (RIDGE_NN_VARIANT,)
        if any(key[1] == RIDGE_NN_VARIANT for key in result_by_key)
        else ()
    )
    rows = _ordered_results(cases, result_by_key, variants=variants)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def _validate_complete(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> None:
    observed = {(str(row["case_id"]), str(row["variant"])) for row in results}
    missing = [
        f"{case['id']}/{variant}"
        for case in cases
        for variant in REQUIRED_VARIANTS
        if (str(case["id"]), variant) not in observed
    ]
    if missing:
        raise RuntimeError(f"functional benchmark incomplete: {len(missing)} missing rows")


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return [int(token) for token in encoded]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _eos_token_ids(tokenizer: Any, model: Any) -> set[int]:
    values: list[Any] = [getattr(tokenizer, "eos_token_id", None)]
    generation_config = getattr(model, "generation_config", None)
    values.append(getattr(generation_config, "eos_token_id", None))
    result: set[int] = set()
    for value in values:
        if isinstance(value, int):
            result.add(value)
        elif isinstance(value, (list, tuple, set)):
            result.update(int(item) for item in value)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--residual-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=None,
        help="Override the checkpoint residual scale (requires --residual-checkpoint)",
    )
    parser.add_argument("--source-device", default=None)
    parser.add_argument("--target-device", default=None)
    args = parser.parse_args(argv)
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
        )
    except (FileNotFoundError, ImportError, PipelineError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Functional KV benchmark error: {exc}\n")
    cases = read_jsonl(args.cases)
    _validate_complete(cases, results)
    if args.report is not None:
        report = evaluate(cases, results)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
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
