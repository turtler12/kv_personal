"""GPU runner for safe same-geometry or mapper-backed Qwen KV transfer."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .cache_adapter import to_legacy_cache
from .functional_benchmark_runner import file_sha256
from .longbench_v2 import RESULT_SCHEMA, VARIANTS, validate_cases
from .mapper import (
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
)
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .pipeline import RealKvTransferPipeline, _model_device, _runtime_dtype, _torch
from .residual_rollout import SameLayerLowRankKVResidual, _apply_residual_to_base, _base_cache, _cache_to_device, _source_cache_rope_for_device, load_residual_for_inference
from .ruler_recall import atomic_write_jsonl, read_jsonl
from .ruler_recall_runner import (
    _consume_probe,
    _prefill,
    _require_cache_geometry,
    _require_evaluation_compatibility,
    _require_tokenizer_identity,
    token_ids_sha256,
)


def _encode_boundary(
    tokenizer: Any,
    prefix_text: str,
    probe_text: str,
    *,
    add_special_tokens: bool = True,
) -> tuple[list[int], list[int]]:
    """Split one-shot tokenization without putting a straddling token in cache."""
    full_text = prefix_text + probe_text
    boundary = len(prefix_text)
    try:
        encoded = tokenizer(
            full_text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
        full_ids = [int(token) for token in encoded["input_ids"]]
        offsets = [tuple(int(value) for value in pair) for pair in encoded["offset_mapping"]]
    except (KeyError, TypeError, ValueError, NotImplementedError):
        full_ids, offsets = [], []
    if full_ids and len(full_ids) == len(offsets):
        split_at = next(
            (
                index
                for index, (start, end) in enumerate(offsets)
                if end > boundary or start >= boundary > 0
            ),
            None,
        )
        if split_at is not None and 0 < split_at < len(full_ids):
            return full_ids[:split_at], full_ids[split_at:]
    full = tokenizer.encode(full_text, add_special_tokens=add_special_tokens)
    prefix = tokenizer.encode(prefix_text, add_special_tokens=add_special_tokens)
    full_ids = list(full) if not isinstance(full, list) else full
    prefix_ids = list(prefix) if not isinstance(prefix, list) else prefix
    if full_ids[: len(prefix_ids)] != prefix_ids or len(prefix_ids) == len(full_ids):
        raise ValueError("tokenizer boundary cannot reconstruct canonical LongBench tokens")
    return prefix_ids, full_ids[len(prefix_ids) :]


def _choice_token_ids(tokenizer: Any) -> dict[str, int]:
    ids: dict[str, int] = {}
    for choice in "ABCD":
        # The frozen probe is one literal space, so logits predict the bare
        # A/B/C/D token after that already-consumed whitespace.
        encoded = tokenizer.encode(choice, add_special_tokens=False)
        encoded = list(encoded) if not isinstance(encoded, list) else encoded
        if len(encoded) != 1:
            raise ValueError(f"choice {choice} is not a single tokenizer token")
        ids[choice] = int(encoded[0])
    return ids


def _argmax_choice(logits: Any, choice_ids: Mapping[str, int]) -> tuple[str, dict[str, float]]:
    scores = {c: float(logits[0, tid].detach().float().cpu()) for c, tid in choice_ids.items()}
    return max(scores, key=scores.__getitem__), scores


def _legacy_tuple(layers: Sequence[Any]) -> tuple[Any, ...]:
    return tuple((layer.keys, layer.values) for layer in layers)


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
    mapper_sha256: str | None = None,
    runtime_dtype: str = "unknown",
    attention_implementation: str = "unknown",
    torch_version: str = "unknown",
    transformers_version: str = "unknown",
    residual: SameLayerLowRankKVResidual | None = None,
    residual_checkpoint_path: str | None = None,
    residual_checkpoint_sha256: str | None = None,
    residual_checkpoint_step: int | None = None,
    residual_scale: float | None = None,
    residual_base_mode: str | None = None,
    residual_feature_mode: str | None = None,
    max_new_tokens: int = 1,
) -> list[dict[str, Any]]:
    validate_cases(cases)
    if max_new_tokens != 1:
        raise ValueError("LongBench v2 constrained-choice decoding requires max_new_tokens=1")
    _require_tokenizer_identity(source_tokenizer, target_tokenizer)
    effective_base_mode = residual_base_mode or (
        getattr(residual, "base_mode", None) if residual is not None else None
    )
    effective_feature_mode = residual_feature_mode or (
        getattr(residual, "feature_mode", "base") if residual is not None else "base"
    )
    source_shape, target_shape = _require_evaluation_compatibility(
        source_model,
        target_model,
        mapper=mapper,
        residual=residual,
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        residual_base_mode=effective_base_mode,
        residual_feature_mode=effective_feature_mode,
    )
    variants = VARIANTS if residual is not None else tuple(v for v in VARIANTS if v != "optimized_mapped")
    existing = read_jsonl(results_path) if results_path.exists() else []
    result_by_key = {(str(r["case_id"]), str(r["variant"])): dict(r) for r in existing}
    rows = list(existing)
    source_model.eval()
    target_model.eval()
    torch = _torch()
    source_device = _model_device(source_model)
    target_device = _model_device(target_model)
    choice_ids = _choice_token_ids(target_tokenizer)
    mapping_source_rope = _source_cache_rope_for_device(source_model=source_model, target_model=target_model, source_rope=source_rope, target_rope=target_rope, source_device=str(source_device), target_device=str(target_device))
    mapper_sha256 = mapper_sha256 or (file_sha256(Path(mapper_path)) if Path(mapper_path).exists() else "missing")
    for case in cases:
        cid = str(case["id"])
        pending = [v for v in variants if (cid, v) not in result_by_key]
        if not pending:
            continue
        sprefix, sprobe = _encode_boundary(source_tokenizer, str(case["prefix"]), str(case["probe"]))
        tprefix, tprobe = _encode_boundary(target_tokenizer, str(case["prefix"]), str(case["probe"]))
        if sprefix != tprefix or sprobe != tprobe:
            raise ValueError(f"{cid}: source and target raw token IDs differ for frozen split")
        prefix = torch.tensor([tprefix], device=target_device, dtype=torch.long)
        probe = torch.tensor([tprobe], device=target_device, dtype=torch.long)
        positions = torch.arange(len(sprefix), device=target_device, dtype=torch.long)
        with torch.inference_mode():
            source_output = source_model(input_ids=torch.tensor([sprefix], device=source_device, dtype=torch.long), use_cache=True)
        source_cache = to_legacy_cache(source_output.past_key_values)
        source_cache_on_target = _cache_to_device(source_cache, target_device)
        _require_cache_geometry(
            source_cache_on_target, expected=source_shape, label="source"
        )
        _, target_prefix_cache = _prefill(target_model, prefix)
        native_logits, native_cache = _consume_probe(target_model, probe, target_prefix_cache)
        del native_cache
        residual_feature_mode = effective_feature_mode
        # Only the deliberately non-deployable oracle feature consumes the
        # native target prefix.  Release it before materializing transferred
        # caches for every deployable candidate.
        if residual_feature_mode != "oracle_residual":
            target_prefix_cache = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        mapped_layers = map_source_cache_to_target_cache(source_cache_on_target, mapper, positions=positions, source_rope=mapping_source_rope, target_rope=target_rope)
        _require_cache_geometry(
            mapped_layers, expected=target_shape, label="mapped target"
        )
        mapped_cache = _legacy_tuple(mapped_layers)
        # ``_cache_to_device`` intentionally returns mapper-native CacheLayer
        # objects.  The target model adapter consumes a legacy KV tuple, just
        # like the mapped and optimized arms below.
        direct_logits, direct_probe_cache = _consume_probe(
            target_model,
            probe,
            _legacy_tuple(nearest_layer_copy(source_cache_on_target, target_shape.layers)),
        )
        del direct_probe_cache
        mapped_logits, mapped_probe_cache = _consume_probe(target_model, probe, mapped_cache)
        del mapped_probe_cache
        # Only the one-token logits are scored. Retaining each returned
        # prefix-plus-probe cache would add several GiB per arm at 64K.
        states = {
            "target_native": native_logits,
            "direct": direct_logits,
            "mapped": mapped_logits,
        }
        base = None
        opt_layers = None
        optimized_logits = None
        if residual is not None:
            base_mode = residual_base_mode or getattr(residual, "base_mode", "ridge")
            feature_mode = residual_feature_mode
            # The selected residual is ridge-based, so reuse the already
            # materialized mapped layers rather than allocating a duplicate.
            base = mapped_layers if base_mode == "ridge" else _base_cache(source_cache_on_target, mapper, positions=positions, source_rope=mapping_source_rope, target_rope=target_rope, base_mode=base_mode)  # type: ignore[arg-type]
            residual_source_cache = source_cache_on_target
            if feature_mode == "base":
                # Base features do not consume source tensors.  Release the
                # moved source cache before constructing optimized outputs.
                residual_source_cache = None
                source_cache_on_target = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            opt_layers = _apply_residual_to_base(base, residual, positions=positions, base_mode=base_mode, source_rope=mapping_source_rope, target_rope=target_rope, source_cache=residual_source_cache, target_cache=target_prefix_cache, feature_mode=feature_mode, artifact=mapper)  # type: ignore[arg-type]
            residual_source_cache = None
            # ``opt_layers`` no longer aliases its inputs.  Drop all full-size
            # input caches before DynamicCache conversion temporarily creates
            # another optimized-cache copy.  This keeps 64K execution below an
            # 80GB H100's usable capacity.
            base = None
            mapped_cache = None
            mapped_layers = None
            source_cache_on_target = None
            target_prefix_cache = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            optimized_logits, optimized_probe_cache = _consume_probe(target_model, probe, _legacy_tuple(opt_layers))
            del optimized_probe_cache
            states["optimized_mapped"] = optimized_logits
        logits = None
        for variant in pending:
            logits = states[variant]
            answer, scores = _argmax_choice(logits, choice_ids)
            row = {"schema_version": RESULT_SCHEMA, "case_id": cid, "variant": variant, "generated_text": answer, "answer": answer, "choice_logits": scores, "truncated": False, "malformed_answer": False, "malformed": 0, "decoding": "constrained_choice_token_logits", "max_new_tokens": 1, "prefix_token_count": len(tprefix), "probe_token_count": len(tprobe), "prefix_token_sha256": token_ids_sha256(tprefix), "probe_token_sha256": token_ids_sha256(tprobe), "source_model_id": source_model_id, "source_revision": source_revision, "target_model_id": target_model_id, "target_revision": target_revision, "mapper_path": mapper_path, "mapper_sha256": mapper_sha256, "runtime_dtype": runtime_dtype, "attention_implementation": attention_implementation, "torch_version": torch_version, "transformers_version": transformers_version, "residual_checkpoint_path": residual_checkpoint_path, "residual_checkpoint_sha256": residual_checkpoint_sha256, "residual_checkpoint_step": residual_checkpoint_step, "residual_scale": residual_scale, "checkpoint_base_mode": residual_base_mode, "checkpoint_feature_mode": residual_feature_mode}
            rows.append(row)
            result_by_key[(cid, variant)] = row
        atomic_write_jsonl(results_path, rows)
        # Do not retain a previous long-context case while allocating the next
        # one. At 64K, every legacy KV cache is several GiB, and Python loop
        # locals otherwise keep the last case's states alive into the next
        # prefill even though the result rows contain scalars only.
        logits = None
        states.clear()
        del states, mapped_cache, mapped_layers
        del native_logits, direct_logits, mapped_logits, target_prefix_cache
        del source_cache_on_target, source_cache, source_output
        del prefix, probe, positions
        del base, opt_layers, optimized_logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def run_from_pipeline(*, config_path: Path, run_dir: Path, cases_path: Path, results_path: Path, residual_checkpoint: Path | None = None, residual_scale: float | None = None, source_device: str | None = None, target_device: str | None = None, max_new_tokens: int = 1) -> list[dict[str, Any]]:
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
            raise ValueError("explicit model devices require runtime configuration")
        common = {"cache_dir": os.environ.get("HF_HUB_CACHE"), "token": os.environ.get("HF_TOKEN"), "torch_dtype": config.runtime.dtype, "local_files_only": config.runtime.local_files_only, "extra_model_kwargs": {"attn_implementation": config.runtime.attention_implementation}}
        source_loaded = load_pinned_checkpoint(PinnedCheckpoint(config.source.model_id, config.source.revision), device_map={"": source_device or config.runtime.device}, **common)
        target_loaded = load_pinned_checkpoint(PinnedCheckpoint(config.target.model_id, config.target.revision), device_map={"": target_device or config.runtime.device}, **common)
    target_device_obj = _model_device(target_loaded.model)
    torch = _torch()
    torch.manual_seed(config.runtime.seed if config.runtime is not None else 0)
    mapper = load_mapper_artifact(mapper_path, device=str(target_device_obj), dtype=_runtime_dtype(config))
    mapper_digest = file_sha256(mapper_path)
    residual = None
    residual_metadata: dict[str, Any] = {}
    if residual_checkpoint is not None:
        residual, residual_metadata = load_residual_for_inference(residual_checkpoint, torch=torch, device=target_device_obj, dtype=_runtime_dtype(config), mapper_digest=mapper_digest, residual_scale=residual_scale)
    return run_cases(cases=cases, results_path=results_path, source_model=source_loaded.model, target_model=target_loaded.model, source_tokenizer=source_loaded.tokenizer, target_tokenizer=target_loaded.tokenizer, mapper=mapper, source_rope=QwenRotaryAdapter(source_loaded.model), target_rope=QwenRotaryAdapter(target_loaded.model), source_model_id=config.source.model_id, source_revision=config.source.revision, target_model_id=config.target.model_id, target_revision=config.target.revision, mapper_path=str(mapper_path.resolve()), mapper_sha256=mapper_digest, runtime_dtype=config.runtime.dtype if config.runtime is not None else "unknown", attention_implementation=config.runtime.attention_implementation if config.runtime is not None else "unknown", torch_version=str(torch.__version__), transformers_version=_package_version("transformers"), residual=residual, residual_checkpoint_path=str(residual_checkpoint.resolve()) if residual_checkpoint else None, residual_checkpoint_sha256=file_sha256(residual_checkpoint) if residual_checkpoint else None, residual_checkpoint_step=residual_metadata.get("step"), residual_scale=float(residual.scale) if residual is not None else None, residual_base_mode=residual_metadata.get("base_mode"), residual_feature_mode=residual_metadata.get("feature_mode"), max_new_tokens=max_new_tokens)


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    from .longbench_v2 import build_parser
    args = build_parser().parse_args(argv)
    if args.cmd != "run":
        raise SystemExit("longbench_v2_runner only supports run")
    results = run_from_pipeline(config_path=args.config, run_dir=args.run_dir, cases_path=args.cases, results_path=args.results, source_device=args.source_device, target_device=args.target_device, residual_checkpoint=args.residual_checkpoint, residual_scale=args.residual_scale, max_new_tokens=args.max_new_tokens)
    print(json.dumps({"complete": True, "result_count": len(results), "results": str(args.results)}, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
