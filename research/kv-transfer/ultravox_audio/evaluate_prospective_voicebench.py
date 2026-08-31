# pyright: reportMissingImports=false
"""One-shot prospective VoiceBench runner for the locked Ultravox campaigns.

``audit`` reads the frozen JSON manifest, file hashes, Parquet footers, and Arrow
schemas only. ``run`` is deliberately hard to invoke: it requires pinned
manifest/candidate hashes, creates a non-overwritable output directory, then
opens each selected row once and evaluates native 70B, native 8B, and the
promoted transfer candidate on the same real audio.

The runner must not be imported or invoked by candidate-selection code.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from router.research.real_kv_transfer.cache_adapter import (
    create_dynamic_cache,
    to_legacy_cache,
)
from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.prospective_voicebench import (
    DATASET_ID,
    DATASET_REVISION,
    SUBSETS,
    FrozenRow,
    audit_dataset_metadata,
    load_frozen_sample,
    diagnostic_score,
    read_selected_row,
    sha256_file,
)
from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
    DecodeState,
    HfGreedyBackend,
    run_native_greedy,
)
from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
    SOURCE_BACKBONE,
    SOURCE_BACKBONE_REVISION,
    SOURCE_MODEL,
    SOURCE_REVISION,
    TARGET_BACKBONE,
    TARGET_BACKBONE_REVISION,
    TARGET_MODEL,
    TARGET_REVISION,
    ModelSpec,
    RotaryModuleAdapter,
    _load_wrapper,
    _source_prefix,
    selected_cache_to_device,
    validate_mapper,
)
from router.research.real_kv_transfer.ultravox_transfer import (
    assert_tokenizer_identity,
)

SCHEMA_VERSION = "ultravox-voicebench-prospective-run/v1"
PROSPECTIVE_RESIDUAL_PROFILE_SCHEMA = "ultravox-prospective-residual-profiles/v1"
EXECUTION_CONFIRMATION = "OPEN_FROZEN_VOICEBENCH_ROWS_ONCE"
MAX_NEW_TOKENS = {"mmsu": 16, "bbh": 128, "ifeval": 512}
PROMOTION_SCHEMA = "ultravox-voicebench-candidate-promotion/v1"
CAMPAIGNS = {
    "70b-to-8b": {
        "source": (SOURCE_MODEL, SOURCE_REVISION, SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION),
        "target": (TARGET_MODEL, TARGET_REVISION, TARGET_BACKBONE, TARGET_BACKBONE_REVISION),
        "arms": ("native70", "native8", "transfer70to8"),
        "native_target_arm": "native8",
        "transfer_arm": "transfer70to8",
        "residual_geometry": (32, 8, 128),
    },
    "8b-to-1b": {
        "source": (TARGET_MODEL, TARGET_REVISION, TARGET_BACKBONE, TARGET_BACKBONE_REVISION),
        "target": (
            "fixie-ai/ultravox-v0_5-llama-3_2-1b",
            "b95bec8ab291eeb04b5cd600dd473377f6b79026",
            "unsloth/Llama-3.2-1B-Instruct",
            "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
        ),
        "arms": ("native8", "native1", "transferred8to1"),
        "native_target_arm": "native1",
        "transfer_arm": "transferred8to1",
        "mapper_sha256": "a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa",
        "residual_geometry": (16, 8, 64),
    },
}


def install_awq_transformers_compatibility() -> None:
    """Install narrowly scoped compatibility for the pinned quantized runtime."""
    from transformers import activations
    from transformers import modeling_utils

    if not hasattr(activations, "PytorchGELUTanh"):
        replacement = getattr(activations, "GELUTanh", None)
        if replacement is None:
            raise RuntimeError("Transformers lacks the GELU-tanh activation required by AutoAWQ")
        activations.PytorchGELUTanh = replacement

    warmup = modeling_utils.caching_allocator_warmup
    if getattr(warmup, "_ultravox_absmax_compat", False):
        return

    def compatible_caching_allocator_warmup(*args: Any, **kwargs: Any) -> Any:
        """Ignore only the known bitsandbytes auxiliary-key accounting mismatch.

        Transformers 4.57 includes ``*.weight.absmax`` checkpoint entries in its
        expanded device map, but the loaded bitsandbytes module stores that value
        outside the model parameter tree. The allocator warmup is an optional
        loading-speed optimization, so skipping the remainder of warmup is safe;
        all other missing-parameter errors must remain fail-closed.
        """
        try:
            return warmup(*args, **kwargs)
        except AttributeError as exc:
            message = str(exc)
            if ".weight.absmax not found in model" not in message:
                raise
            return None

    compatible_caching_allocator_warmup._ultravox_absmax_compat = True  # type: ignore[attr-defined]
    modeling_utils.caching_allocator_warmup = compatible_caching_allocator_warmup


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(CAMPAIGNS), default="70b-to-8b")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="metadata-only validation")
    audit.add_argument(
        "--skip-file-hashes",
        action="store_true",
        help="development convenience; row content is still never read",
    )

    run = subparsers.add_parser("run", help="irreversibly open and evaluate final rows")
    run.add_argument("--execute-final", required=True)
    run.add_argument("--manifest-sha256", required=True)
    run.add_argument("--mapper", type=Path, required=True)
    run.add_argument("--mapper-sha256", required=True)
    run.add_argument("--promotion-record", type=Path)
    run.add_argument("--promotion-record-sha256")
    run.add_argument("--residual", type=Path)
    run.add_argument("--residual-sha256")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--source-device", default="cuda:0")
    run.add_argument("--target-device", default="cuda:1")
    run.add_argument("--source-quantization", choices=("nf4", "int8", "bfloat16"))
    run.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa")
    run.add_argument("--local-files-only", action="store_true")
    run.add_argument("--forced-throughput-tokens", type=int, default=128)
    run.add_argument(
        "--resume-partial",
        action="store_true",
        help="resume an exact manifest-prefix after validating every persisted row",
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        if args.execute_final != EXECUTION_CONFIRMATION:
            parser.error(f"--execute-final must equal {EXECUTION_CONFIRMATION!r}")
        if (args.residual is None) != (args.residual_sha256 is None):
            parser.error("--residual and --residual-sha256 must be supplied together")
        if (args.promotion_record is None) != (args.promotion_record_sha256 is None):
            parser.error("promotion record and hash must be supplied together")
        if args.profile == "8b-to-1b" and args.promotion_record is None:
            parser.error("8b-to-1b final evaluation requires a hash-pinned promotion record")
        expected_mapper = CAMPAIGNS[args.profile].get("mapper_sha256")
        if expected_mapper is not None and args.mapper_sha256 != expected_mapper:
            parser.error("8b-to-1b mapper hash does not match the frozen candidate")
        if args.profile == "70b-to-8b" and args.promotion_record is not None:
            parser.error("70b-to-8b retains its frozen direct candidate contract")
        expected_quantization = "nf4" if args.profile == "70b-to-8b" else "bfloat16"
        args.source_quantization = args.source_quantization or expected_quantization
        if args.source_quantization != expected_quantization:
            parser.error(f"{args.profile} requires source quantization {expected_quantization}")
        if (args.source_device, args.target_device) != ("cuda:0", "cuda:1"):
            parser.error("the registered run requires source cuda:0 and target cuda:1")
        if args.forced_throughput_tokens < 0:
            parser.error("--forced-throughput-tokens must be non-negative")
    return args


def _load_promotion(args: argparse.Namespace, campaign: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if args.promotion_record is None:
        return None
    path = args.promotion_record.expanduser().resolve()
    digest = _require_sha256(path, args.promotion_record_sha256, "promotion record")
    record = json.loads(path.read_text())
    expected_models = {
        role: {"model": values[0], "revision": values[1]}
        for role, values in (("source", campaign["source"]), ("target", campaign["target"]))
    }
    if (
        record.get("schema_version") != PROMOTION_SCHEMA
        or record.get("status") != "promoted"
        or record.get("profile") != args.profile
        or record.get("arms") != list(campaign["arms"])
        or record.get("models") != expected_models
        or record.get("mapper_sha256") != args.mapper_sha256
        or record.get("residual_sha256") != args.residual_sha256
    ):
        raise ValueError("promotion record does not exactly authorize this candidate contract")
    return {"path": str(path), "sha256": digest, **record}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    with path.open("a") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def _require_sha256(path: Path, expected: str, label: str) -> str:
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError(f"{label} SHA-256 must be 64 lowercase hexadecimal characters")
    observed = sha256_file(path.expanduser().resolve())
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {observed}")
    return observed


def task_prompt(tokenizer: Any, subset: str) -> str:
    systems = {
        "mmsu": "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D.",
        "bbh": "Solve the spoken reasoning problem. Return only the concise final answer, without explanation.",
        "ifeval": "Follow every instruction in the spoken request exactly.",
    }
    if subset not in systems:
        raise ValueError(f"unsupported subset: {subset}")
    turns = [
        {"role": "system", "content": systems[subset]},
        {"role": "user", "content": "<|audio|>"},
    ]
    return tokenizer.apply_chat_template(
        turns, add_generation_prompt=True, tokenize=False
    )


def _decode_audio(record: Mapping[str, Any]) -> tuple[Any, int, str]:
    import numpy as np
    import soundfile as sf

    audio_field = record.get("audio")
    if not isinstance(audio_field, dict) or not isinstance(audio_field.get("bytes"), bytes):
        raise ValueError("selected row has no embedded audio bytes")
    audio_bytes = audio_field["bytes"]
    audio, sampling_rate = sf.read(
        io.BytesIO(audio_bytes), dtype="float32", always_2d=False
    )
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    return audio, int(sampling_rate), hashlib.sha256(audio_bytes).hexdigest()


def _processor_sampling_rate(processor: Any) -> int:
    audio_processor = getattr(processor, "audio_processor", None)
    feature_extractor = getattr(audio_processor, "feature_extractor", audio_processor)
    sampling_rate = getattr(feature_extractor, "sampling_rate", None)
    if not isinstance(sampling_rate, int) or sampling_rate <= 0:
        raise ValueError("Ultravox processor has no valid audio sampling rate")
    return sampling_rate


def _resample_audio(audio: Any, *, source_rate: int, target_rate: int) -> Any:
    if source_rate == target_rate:
        return audio
    import librosa
    import numpy as np

    resampled = librosa.resample(
        np.asarray(audio, dtype=np.float32),
        orig_sr=source_rate,
        target_sr=target_rate,
        res_type="soxr_hq",
    )
    if resampled.ndim != 1 or not np.isfinite(resampled).all():
        raise ValueError("audio resampling produced an invalid waveform")
    return np.asarray(resampled, dtype=np.float32)


def _clone_cache(cache: Any) -> Any:
    return create_dynamic_cache(
        tuple((key.clone(), value.clone()) for key, value in to_legacy_cache(cache))
    )


def _generate(
    backend: HfGreedyBackend,
    *,
    cache: Any,
    boundary: int,
    length: int,
    max_new_tokens: int,
    eos_token_id: int | None,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    state = backend.advance(DecodeState(cache, boundary, length), boundary)
    ttft_ms = (time.perf_counter() - started) * 1000.0
    generation = run_native_greedy(
        target=backend,
        state=state,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    return {
        "token_ids": list(generation.token_ids),
        "output": tokenizer.decode(
            generation.token_ids, skip_special_tokens=True
        ).strip(),
        "token_count": len(generation.token_ids),
        "boundary_decode_ms": ttft_ms,
        "decode_ms": generation.total_latency_ms,
        "decode_tokens_per_second": generation.committed_tokens_per_second,
    }


def _record_metadata(subset: str, record: Mapping[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {"prompt": str(record["prompt"])}
    if subset == "mmsu":
        metadata.update(
            {
                "reference": str(record["reference"]),
                "question_id": int(record["question_id"]),
            }
        )
    elif subset == "bbh":
        metadata.update({"reference": str(record["reference"]), "id": str(record["id"])})
    else:
        metadata.update(
            {
                "key": int(record["key"]),
                "instruction_id_list": record["instruction_id_list"],
                "kwargs": record["kwargs"],
            }
        )
    return metadata


def _load_residual(
    path: Path | None,
    *,
    torch: Any,
    device: str,
    mapper_digest: str,
    campaign: Mapping[str, Any],
) -> tuple[Any | None, dict[str, Any] | None]:
    if path is None:
        return None, None
    from router.research.real_kv_transfer.residual_rollout import (
        load_residual_for_inference,
    )

    residual, metadata = load_residual_for_inference(
        path,
        torch=torch,
        device=device,
        dtype=torch.bfloat16,
        base_mode="ridge",
        mapper_digest=mapper_digest,
    )
    if metadata["mapper_digest"] != mapper_digest:
        raise ValueError("residual checkpoint must pin the exact mapper digest")
    expected_source_pin = f"{campaign['source'][0]}@{campaign['source'][1]}"
    expected_target_pin = f"{campaign['target'][0]}@{campaign['target'][1]}"
    if metadata["source_teacher_pin"] != expected_source_pin:
        raise ValueError("residual checkpoint source teacher pin does not match")
    if metadata["target_decoder_pin"] != expected_target_pin:
        raise ValueError("residual checkpoint target decoder pin does not match")
    if metadata["feature_mode"] not in {"base", "mapper_source_base"}:
        raise ValueError(
            "prospective runtime supports only deployable residual feature modes "
            "'base' and 'mapper_source_base'; "
            f"checkpoint requires {metadata['feature_mode']!r}"
        )
    architecture = metadata["architecture"]
    observed_geometry = tuple(
        int(architecture[field]) for field in ("layers", "heads", "head_dim")
    )
    if observed_geometry != campaign["residual_geometry"]:
        raise ValueError("residual architecture does not match the registered target geometry")
    return residual, metadata


def _apply_residual(
    mapped: tuple[CacheLayer, ...],
    residual: Any | None,
    *,
    feature_mode: str | None,
    transferred_source: tuple[CacheLayer, ...],
    mapper: Any,
    positions: Any,
    source_rope: Any,
    target_rope: Any,
) -> tuple[CacheLayer, ...]:
    if residual is None:
        return mapped
    from router.research.real_kv_transfer.residual_rollout import (
        _residual_feature_cache,
        apply_residual,
    )

    feature_cache = None
    if feature_mode == "mapper_source_base":
        feature_cache = _residual_feature_cache(
            mapped,
            source_cache=transferred_source,
            target_cache=None,
            positions=positions,
            base_mode="ridge",
            feature_mode="mapper_source_base",
            source_rope=source_rope,
            target_rope=target_rope,
            artifact=mapper,
        )
    elif feature_mode != "base":
        raise ValueError(f"unsupported residual feature mode: {feature_mode!r}")

    return apply_residual(
        mapped,
        residual,
        positions=positions,
        source_rope=target_rope,
        target_rope=target_rope,
        feature_cache=feature_cache,
    )


def _arm_result(
    backend: HfGreedyBackend,
    *,
    cache: Any,
    boundary: int,
    length: int,
    quality_tokens: int,
    throughput_tokens: int,
    eos_token_id: int | None,
    tokenizer: Any,
) -> dict[str, Any]:
    throughput_cache = _clone_cache(cache) if throughput_tokens else None
    quality = _generate(
        backend,
        cache=cache,
        boundary=boundary,
        length=length,
        max_new_tokens=quality_tokens,
        eos_token_id=eos_token_id,
        tokenizer=tokenizer,
    )
    throughput = None
    if throughput_cache is not None:
        throughput = _generate(
            backend,
            cache=throughput_cache,
            boundary=boundary,
            length=length,
            max_new_tokens=throughput_tokens,
            eos_token_id=None,
            tokenizer=tokenizer,
        )
    return {"quality": quality, "forced_throughput": throughput}


def _score_arms(subset: str, record: Mapping[str, Any], arms: dict[str, Any]) -> None:
    for arm in arms.values():
        arm["score"] = diagnostic_score(
            subset, arm["quality"]["output"], record
        )


def _run_one(
    row: FrozenRow,
    record: Mapping[str, Any],
    *,
    source: Any,
    target: Any,
    packed_mapper: Any,
    mapper: Any,
    selected_layers: Sequence[int],
    residual: Any | None,
    residual_feature_mode: str | None,
    source_rope: Any,
    target_rope: Any,
    source_backend: HfGreedyBackend,
    target_backend: HfGreedyBackend,
    torch: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    audio, sampling_rate, audio_sha256 = _decode_audio(record)
    source_sampling_rate = _processor_sampling_rate(source.processor)
    target_sampling_rate = _processor_sampling_rate(target.processor)
    if source_sampling_rate != target_sampling_rate:
        raise ValueError("source and target processors require different sampling rates")
    input_sampling_rate = sampling_rate
    audio = _resample_audio(
        audio,
        source_rate=input_sampling_rate,
        target_rate=source_sampling_rate,
    )
    sampling_rate = source_sampling_rate
    source_text = task_prompt(source.processor.tokenizer, row.subset)
    target_text = task_prompt(target.processor.tokenizer, row.subset)
    if source_text != target_text:
        raise ValueError("source and target chat templates produced different prompts")

    source_prefix, source_boundary, source_prompt_ids, source_phases = _source_prefix(
        source.model,
        source.processor,
        audio=audio,
        sampling_rate=sampling_rate,
        text=source_text,
        torch=torch,
        device=args.source_device,
    )
    target_prefix, target_boundary, target_prompt_ids, target_phases = _source_prefix(
        target.model,
        target.processor,
        audio=audio,
        sampling_rate=sampling_rate,
        text=target_text,
        torch=torch,
        device=args.target_device,
    )
    if source_prompt_ids != target_prompt_ids or source_boundary != target_boundary:
        raise ValueError("source and target processor token IDs differ on selected audio")
    if source_prefix.length != target_prefix.length:
        raise ValueError("source and target audio prefix lengths differ")

    transfer_started = time.perf_counter()
    transferred = selected_cache_to_device(
        source_prefix.cache,
        selected_layers,
        device=args.target_device,
        dtype=torch.bfloat16,
    )
    torch.cuda.synchronize(args.target_device)
    transfer_ms = (time.perf_counter() - transfer_started) * 1000.0
    positions = torch.arange(
        source_prefix.length, device=args.target_device, dtype=torch.long
    )
    mapping_started = time.perf_counter()
    mapped = packed_mapper.map(
        transferred,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
    )
    mapped = _apply_residual(
        mapped,
        residual,
        feature_mode=residual_feature_mode,
        transferred_source=transferred,
        mapper=mapper,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
    )
    torch.cuda.synchronize(args.target_device)
    mapping_ms = (time.perf_counter() - mapping_started) * 1000.0
    if not all(
        bool(torch.isfinite(layer.keys).all() and torch.isfinite(layer.values).all())
        for layer in mapped
    ):
        raise FloatingPointError(f"non-finite mapped cache for {row.identity}")

    transfer_cache = create_dynamic_cache(
        tuple((layer.keys.clone(), layer.values.clone()) for layer in mapped)
    )
    eos = target.processor.tokenizer.eos_token_id
    campaign = CAMPAIGNS[args.profile]
    source_arm, target_arm, transfer_arm = campaign["arms"]
    arms = {
        source_arm: _arm_result(
            source_backend,
            cache=source_prefix.cache,
            boundary=source_boundary,
            length=source_prefix.length,
            quality_tokens=MAX_NEW_TOKENS[row.subset],
            throughput_tokens=0,
            eos_token_id=eos,
            tokenizer=source.processor.tokenizer,
        ),
        target_arm: _arm_result(
            target_backend,
            cache=target_prefix.cache,
            boundary=target_boundary,
            length=target_prefix.length,
            quality_tokens=MAX_NEW_TOKENS[row.subset],
            throughput_tokens=args.forced_throughput_tokens,
            eos_token_id=eos,
            tokenizer=target.processor.tokenizer,
        ),
        transfer_arm: _arm_result(
            target_backend,
            cache=transfer_cache,
            boundary=target_boundary,
            length=target_prefix.length,
            quality_tokens=MAX_NEW_TOKENS[row.subset],
            throughput_tokens=args.forced_throughput_tokens,
            eos_token_id=eos,
            tokenizer=target.processor.tokenizer,
        ),
    }
    _score_arms(row.subset, record, arms)
    return {
        "identity": row.identity,
        "selection_sha256": row.selection_sha256,
        "subset": row.subset,
        "audio_sha256": audio_sha256,
        "input_sampling_rate": input_sampling_rate,
        "sampling_rate": sampling_rate,
        "row": _record_metadata(row.subset, record),
        "prompt_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
        "prompt_token_ids_sha256": hashlib.sha256(
            json.dumps(source_prompt_ids).encode()
        ).hexdigest(),
        "prefix_tokens": source_prefix.length,
        "timing_ms": {
            "source": source_phases,
            "target": target_phases,
            "selected_cache_transfer": transfer_ms,
            "mapping_and_optional_residual": mapping_ms,
        },
        "arms": arms,
    }


def _summarize(rows: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "row_count": len(rows),
        "acceptance_metric_available": False,
        "limitation": (
            "Generation cannot emit an acceptance macro. Run the separate hash-pinned "
            "official VoiceBench post-run scorer after this run completes."
        ),
        "subsets": {},
    }
    for subset in SUBSETS:
        selected = [row for row in rows if row["subset"] == subset]
        subset_result: dict[str, Any] = {"row_count": len(selected), "arms": {}}
        for arm_name in arms:
            scores = [row["arms"][arm_name]["score"] for row in selected]
            successes = [score["success"] for score in scores if score["success"] is not None]
            subset_result["arms"][arm_name] = {
                "scored_rows": len(successes),
                "diagnostic_success_rate": (
                    sum(bool(value) for value in successes) / len(successes)
                    if successes
                    else None
                ),
            }
        result["subsets"][subset] = subset_result
    return result


def _load_partial_prefix(
    output_dir: Path,
    *,
    sample: Any,
    expected_metadata: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not output_dir.is_dir() or (output_dir / "RESULT.json").exists():
        raise ValueError("partial resume requires an incomplete existing output directory")
    persisted_metadata = json.loads((output_dir / "RUN.json").read_text())
    keys = (
        ("schema_version",),
        ("manifest", "sha256"),
        ("candidate", "mapper_sha256"),
        ("candidate", "residual_sha256"),
        ("contract", "profile"),
        ("contract", "source_quantization"),
        ("contract", "forced_throughput_tokens"),
        ("models",),
    )

    def nested(value: Mapping[str, Any], path: Sequence[str]) -> Any:
        current: Any = value
        for part in path:
            current = current.get(part) if isinstance(current, Mapping) else None
        return current

    if any(nested(persisted_metadata, path) != nested(expected_metadata, path) for path in keys):
        raise ValueError("partial run metadata does not match the exact fixed evaluation")
    rows_path = output_dir / "rows.jsonl"
    if not rows_path.is_file():
        raise ValueError("partial resume has no rows.jsonl")
    completed: list[dict[str, Any]] = []
    for line_number, line in enumerate(rows_path.read_text().splitlines(), start=1):
        try:
            completed.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid persisted row {line_number}") from exc
    if not completed or len(completed) >= len(sample.rows):
        raise ValueError("partial resume must contain a nonempty proper manifest prefix")
    for ordinal, (record, frozen) in enumerate(zip(completed, sample.rows, strict=False), start=1):
        if (
            record.get("identity") != frozen.identity
            or record.get("selection_sha256") != frozen.selection_sha256
        ):
            raise ValueError(f"persisted row {ordinal} is not the exact manifest prefix")
    return persisted_metadata, completed


def run_final(args: argparse.Namespace, sample: Any, audit: Mapping[str, Any]) -> None:
    campaign = CAMPAIGNS[args.profile]
    promotion = _load_promotion(args, campaign)
    install_awq_transformers_compatibility()
    import bitsandbytes
    import torch
    from router.research.real_kv_transfer.mapper import (
        load_mapper_artifact,
        pack_linear_mapper,
    )
    from router.research.real_kv_transfer.modeling import QwenRotaryAdapter

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs are required")
    mapper_path = args.mapper.expanduser().resolve()
    mapper_sha256 = _require_sha256(mapper_path, args.mapper_sha256, "mapper")
    residual_path = args.residual.expanduser().resolve() if args.residual else None
    residual_sha256 = (
        _require_sha256(residual_path, args.residual_sha256, "residual")
        if residual_path is not None
        else None
    )
    mapper = load_mapper_artifact(mapper_path, device="cpu")
    if (
        mapper.source_model_id != campaign["source"][0]
        or mapper.target_model_id != campaign["target"][0]
    ):
        raise ValueError("mapper model IDs do not match the registered Ultravox pair")
    selected_layers = validate_mapper(
        mapper,
        SimpleNamespace(
            source_revision=campaign["source"][1],
            target_revision=campaign["target"][1],
        ),
    )
    packed_mapper = pack_linear_mapper(
        mapper, device=args.target_device, dtype=torch.bfloat16
    )
    residual, residual_metadata = _load_residual(
        residual_path,
        torch=torch,
        device=args.target_device,
        mapper_digest=mapper.digest(),
        campaign=campaign,
    )

    source_spec = ModelSpec(*campaign["source"], args.source_device)
    target_spec = ModelSpec(*campaign["target"], args.target_device)
    source = _load_wrapper(
        source_spec,
        torch=torch,
        source_quantization=(None if args.source_quantization == "bfloat16" else args.source_quantization),
        args=args,
    )
    target = _load_wrapper(
        target_spec, torch=torch, source_quantization=None, args=args
    )
    assert_tokenizer_identity(source.processor.tokenizer, target.processor.tokenizer)
    source_backend = HfGreedyBackend(
        source.model.language_model, torch=torch, device=args.source_device
    )
    target_backend = HfGreedyBackend(
        target.model.language_model, torch=torch, device=args.target_device
    )
    source_rope = RotaryModuleAdapter(
        source.model.language_model.model.rotary_emb,
        torch=torch,
        device=args.target_device,
    )
    target_rope = QwenRotaryAdapter(target.model.language_model)

    output_dir = args.output_dir.expanduser().resolve()
    rows_path = output_dir / "rows.jsonl"
    run_metadata = {
        "schema_version": SCHEMA_VERSION,
        "status": "started_irreversible_open_once_run",
        "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION},
        "manifest": {
            "path": str(sample.manifest_path),
            "sha256": sample.manifest_sha256,
            "materialized_at_utc": sample.materialized_at_utc,
        },
        "audit": audit,
        "candidate": {
            "mapper_path": str(mapper_path),
            "mapper_sha256": mapper_sha256,
            "mapper_digest": mapper.digest(),
            "residual_path": str(residual_path) if residual_path else None,
            "residual_sha256": residual_sha256,
            "residual_metadata": residual_metadata,
            "promotion": promotion,
        },
        "models": {"source": asdict(source_spec), "target": asdict(target_spec)},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "bitsandbytes": bitsandbytes.__version__,
            "gpus": [torch.cuda.get_device_name(index) for index in (0, 1)],
        },
        "contract": {
            "selected_identities_only": True,
            "profile": args.profile,
            "arms": list(campaign["arms"]),
            "source_quantization": args.source_quantization,
            "target_precision": "bfloat16",
            "forced_throughput_tokens": args.forced_throughput_tokens,
            "cross_task_scoring_complete": False,
        },
    }
    completed: list[dict[str, Any]] = []
    if args.resume_partial:
        run_metadata, completed = _load_partial_prefix(
            output_dir, sample=sample, expected_metadata=run_metadata
        )
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(output_dir / "RUN.json", run_metadata)

    start = len(completed)
    for ordinal, row in enumerate(sample.rows[start:], start=start + 1):
        record = read_selected_row(args.data_root, row)
        result = _run_one(
            row,
            record,
            source=source,
            target=target,
            packed_mapper=packed_mapper,
            mapper=mapper,
            selected_layers=selected_layers,
            residual=residual,
            residual_feature_mode=(
                residual_metadata["feature_mode"] if residual_metadata else None
            ),
            source_rope=source_rope,
            target_rope=target_rope,
            source_backend=source_backend,
            target_backend=target_backend,
            torch=torch,
            args=args,
        )
        _append_jsonl(rows_path, result)
        completed.append(result)
        print(
            "JCODE_PROGRESS "
            + json.dumps(
                {
                    "percent": int(100 * ordinal / len(sample.rows)),
                    "message": f"completed {ordinal}/{len(sample.rows)} selected rows",
                    "identity": row.identity,
                }
            ),
            flush=True,
        )

    final = {
        **run_metadata,
        "status": "completed",
        "partial_resume": {
            "used": bool(args.resume_partial),
            "persisted_prefix_rows": start,
            "reason": (
                "fixed-candidate runtime recovery after 48 kHz audio reached a 16 kHz processor"
                if args.resume_partial
                else None
            ),
        },
        "rows_jsonl": str(rows_path),
        "rows_jsonl_sha256": sha256_file(rows_path),
        "summary": _summarize(completed, campaign["arms"]),
    }
    _write_json(output_dir / "RESULT.json", final)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sample = load_frozen_sample(args.manifest)
    if args.command == "run" and sample.manifest_sha256 != args.manifest_sha256:
        raise ValueError(
            "frozen manifest SHA-256 does not match the explicitly promoted input"
        )
    audit = audit_dataset_metadata(
        sample,
        args.data_root,
        verify_file_hashes=not getattr(args, "skip_file_hashes", False),
    )
    if args.command == "audit":
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    run_final(args, sample, audit)


if __name__ == "__main__":
    main()
