# pyright: reportMissingImports=false
"""Exact Ultravox/Llama 70B greedy speculation with a resident 8B draft.

The 70B model is always authoritative and always starts from its native audio
prefill.  The two speculative arms differ only in how the 8B draft is
initialized: its native audio prefill, or the pinned 70B-to-8B mapped cache
with an optional pinned residual.  Consequently, mapped state is never
installed in the target and every committed token is a native 70B decision.

Heavy ML and audio dependencies are imported only by :func:`run` and its GPU
helpers.  Argument, schedule, exactness, pin, and reporting helpers are safe to
exercise on CPU-only hosts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

SCHEMA_VERSION = "ultravox-70b-target-authoritative-speculative/v1"
FINAL_SPLIT = range(384, 455)
SOURCE_MODEL = "fixie-ai/ultravox-v0_5-llama-3_3-70b"
SOURCE_REVISION = "adbc4202680235e7d9b7666a5a6de3e666c36eec"
SOURCE_BACKBONE = "mlx-community/Llama-3.3-70B-Instruct-bf16"
SOURCE_BACKBONE_REVISION = "7ced2d99aa416177f4a9b582bb1d7f6f45457e44"
DRAFT_MODEL = "fixie-ai/ultravox-v0_5-llama-3_1-8b"
DRAFT_REVISION = "94aa77f70ca548e669ea61f737e159b2fddbb7f7"
DRAFT_BACKBONE = "NousResearch/Meta-Llama-3.1-8B-Instruct"
DRAFT_BACKBONE_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"


@dataclass(frozen=True, slots=True)
class ArmRecord:
    repetition: int
    arm: str
    draft_initialization: str | None
    token_ids: tuple[int, ...]
    token_ids_sha256: str
    output: str
    exact_native_70b_match: bool
    generated_tokens: int
    phases_ms: dict[str, float]
    ttft_ms: float
    decode_ms: float
    total_latency_ms: float
    decode_tokens_per_second: float
    draft_proposed: int
    draft_accepted: int
    draft_acceptance_rate: float | None
    target_forward_calls: int
    authoritative_target_calls: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pinned_file(path: Path, expected: str, label: str) -> str:
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected.lower()):
        raise ValueError(f"{label} SHA-256 must be 64 hexadecimal characters")
    actual = sha256_file(path)
    if actual != expected.lower():
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected.lower()}, got {actual}")
    return actual


def validate_development_index(index: int, *, allow_final_split: bool = False) -> None:
    if index < 0:
        raise ValueError("dataset index must be non-negative")
    if index in FINAL_SPLIT and not allow_final_split:
        raise ValueError("dataset indices 384-454 are reserved for final evaluation")


def assert_exact_native_70b(native: Sequence[int], candidate: Sequence[int]) -> None:
    expected = tuple(int(x) for x in native)
    actual = tuple(int(x) for x in candidate)
    if actual != expected:
        mismatch = next(
            (i for i, pair in enumerate(zip(expected, actual, strict=False)) if pair[0] != pair[1]),
            min(len(expected), len(actual)),
        )
        raise AssertionError(
            f"speculative output diverged from native 70B at token {mismatch}: "
            f"native_length={len(expected)}, candidate_length={len(actual)}"
        )


def tokens_sha256(tokens: Sequence[int]) -> str:
    encoded = json.dumps([int(x) for x in tokens], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def summarize(records: Sequence[ArmRecord]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot summarize zero records")
    grouped: dict[str, list[ArmRecord]] = {}
    for record in records:
        grouped.setdefault(record.arm, []).append(record)
    result: dict[str, Any] = {}
    for arm, values in sorted(grouped.items()):
        rates = [x.draft_acceptance_rate for x in values if x.draft_acceptance_rate is not None]
        result[arm] = {
            "runs": len(values),
            "all_exact_native_70b_match": all(x.exact_native_70b_match for x in values),
            "median_ttft_ms": statistics.median(x.ttft_ms for x in values),
            "median_decode_ms": statistics.median(x.decode_ms for x in values),
            "median_total_latency_ms": statistics.median(x.total_latency_ms for x in values),
            "median_decode_tokens_per_second": statistics.median(
                x.decode_tokens_per_second for x in values
            ),
            "median_draft_acceptance_rate": statistics.median(rates) if rates else None,
            "median_target_forward_calls": statistics.median(x.target_forward_calls for x in values),
            "median_authoritative_target_calls": statistics.median(
                x.authoritative_target_calls for x in values
            ),
        }
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio-file", type=Path)
    source.add_argument("--dataset-parquet", type=Path)
    parser.add_argument("--dataset-index", type=int)
    parser.add_argument("--allow-final-split", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--mapper-sha256", required=True)
    parser.add_argument("--residual", type=Path)
    parser.add_argument("--residual-sha256")
    parser.add_argument("--target-model", default=SOURCE_MODEL)
    parser.add_argument("--target-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-backbone", default=SOURCE_BACKBONE)
    parser.add_argument("--target-backbone-revision", default=SOURCE_BACKBONE_REVISION)
    parser.add_argument("--draft-model", default=DRAFT_MODEL)
    parser.add_argument("--draft-revision", default=DRAFT_REVISION)
    parser.add_argument("--draft-backbone", default=DRAFT_BACKBONE)
    parser.add_argument("--draft-backbone-revision", default=DRAFT_BACKBONE_REVISION)
    parser.add_argument("--target-device", default="cuda:0")
    parser.add_argument("--draft-device", default="cuda:1")
    parser.add_argument(
        "--allow-shared-device",
        action="store_true",
        help="Explicitly allow target and draft to share one CUDA device.",
    )
    parser.add_argument("--target-quantization", choices=("nf4", "int8"), default="nf4")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--proposal-length", type=int, default=4)
    parser.add_argument(
        "--proposal-schedule", choices=("constant", "adaptive", "backoff"), default="constant"
    )
    parser.add_argument("--minimum-proposal-length", type=int, default=1)
    parser.add_argument("--proposal-growth-full-streak", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.dataset_parquet is not None and args.dataset_index is None:
        parser.error("--dataset-parquet requires --dataset-index")
    if args.audio_file is not None and args.dataset_index is not None:
        parser.error("--dataset-index is only valid with --dataset-parquet")
    if args.dataset_index is not None:
        try:
            validate_development_index(args.dataset_index, allow_final_split=args.allow_final_split)
        except ValueError as exc:
            parser.error(str(exc))
    devices = (args.target_device, args.draft_device)
    if devices != ("cuda:0", "cuda:1") and not (
        args.allow_shared_device and args.target_device == args.draft_device
    ):
        parser.error(
            "resident benchmark requires target cuda:0 and draft cuda:1; "
            "use --allow-shared-device only for explicit single-device fallback"
        )
    if args.allow_shared_device and args.target_device != args.draft_device:
        parser.error("--allow-shared-device requires identical target and draft devices")
    if args.max_new_tokens <= 0 or args.proposal_length <= 0:
        parser.error("token counts must be positive")
    if not 0 < args.minimum_proposal_length <= args.proposal_length:
        parser.error("minimum proposal length must be in [1, proposal length]")
    if args.proposal_growth_full_streak <= 0:
        parser.error("proposal growth full streak must be positive")
    if args.warmups < 0 or args.repetitions <= 0:
        parser.error("warmups must be non-negative and repetitions positive")
    if (args.residual is None) != (args.residual_sha256 is None):
        parser.error("--residual and --residual-sha256 must be supplied together")
    return args


def _timed(torch: Any, devices: Sequence[str], fn: Callable[[], Any]) -> tuple[Any, float]:
    from .ultravox_speculative_greedy_benchmark import _sync

    _sync(torch, *devices)
    started = time.perf_counter()
    value = fn()
    _sync(torch, *devices)
    return value, (time.perf_counter() - started) * 1000.0


def install_awq_transformers_compatibility(
    activations: Any | None = None, modeling_utils: Any | None = None
) -> None:
    """Install the two narrow compatibility fixes required by the pinned runtime."""
    if activations is None:
        import transformers.activations as activations
    if modeling_utils is None:
        import transformers.modeling_utils as modeling_utils
    if not hasattr(activations, "PytorchGELUTanh"):
        activations.PytorchGELUTanh = activations.GELUTanh

    warmup = modeling_utils.caching_allocator_warmup
    if getattr(warmup, "_ultravox_absmax_compat", False):
        return

    def compatible_warmup(*args: Any, **kwargs: Any) -> Any:
        try:
            return warmup(*args, **kwargs)
        except AttributeError as exc:
            if ".weight.absmax not found in model" not in str(exc):
                raise
            return None

    compatible_warmup._ultravox_absmax_compat = True  # type: ignore[attr-defined]
    modeling_utils.caching_allocator_warmup = compatible_warmup


def _record(
    *, repetition: int, arm: str, initialization: str | None, setup_ms: float,
    phases: dict[str, float], generation: Any, tokenizer: Any, native: Sequence[int],
) -> ArmRecord:
    ids = tuple(int(x) for x in generation.token_ids)
    exact = ids == tuple(native)
    return ArmRecord(
        repetition, arm, initialization, ids, tokens_sha256(ids),
        tokenizer.decode(ids, skip_special_tokens=True), exact, len(ids), dict(phases),
        setup_ms + generation.ttft_ms, generation.total_latency_ms,
        setup_ms + generation.total_latency_ms, generation.committed_tokens_per_second,
        generation.draft_proposed, generation.draft_accepted,
        generation.draft_acceptance_rate, generation.verifier_forward_calls,
        generation.authoritative_verifier_calls,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run all three arms. This is the only entry point that imports GPU packages."""
    import bitsandbytes
    import torch
    install_awq_transformers_compatibility()
    from .artifacts import write_artifact_json
    from .cache_adapter import create_dynamic_cache, slice_cache
    from .mapper import load_mapper_artifact, pack_linear_mapper
    from .modeling import QwenRotaryAdapter
    from .qwen3_speculative_greedy_benchmark import DecodeState, HfGreedyBackend, run_native_greedy, run_speculative_greedy
    from .ultravox_70b_to_8b_benchmark import (
        ModelSpec, RotaryModuleAdapter, _load_wrapper, _source_prefix,
        selected_cache_to_device, validate_mapper,
    )
    from .ultravox_speculative_greedy_benchmark import _default_prompt, _load_audio, _validate_decoder_geometry

    required_devices = 1 if args.target_device == args.draft_device else 2
    if not torch.cuda.is_available() or torch.cuda.device_count() < required_devices:
        raise RuntimeError(f"{required_devices} visible CUDA GPU(s) are required")
    mapper_sha = validate_pinned_file(args.mapper, args.mapper_sha256, "mapper")
    residual_sha = (
        validate_pinned_file(args.residual, args.residual_sha256, "residual")
        if args.residual is not None else None
    )
    audio, sampling_rate, reference, sample = _load_audio(args)
    target_spec = ModelSpec(args.target_model, args.target_revision, args.target_backbone,
                            args.target_backbone_revision, args.target_device)
    draft_spec = ModelSpec(args.draft_model, args.draft_revision, args.draft_backbone,
                           args.draft_backbone_revision, args.draft_device)
    mapper = load_mapper_artifact(args.mapper, device="cpu")
    selected = validate_mapper(mapper, argparse.Namespace(
        source_revision=args.target_revision, target_revision=args.draft_revision
    ))
    packed = pack_linear_mapper(mapper, device=args.draft_device, dtype=torch.bfloat16)
    load_args = argparse.Namespace(local_files_only=args.local_files_only,
                                   attn_implementation=args.attn_implementation)
    target = _load_wrapper(target_spec, torch=torch, source_quantization=args.target_quantization,
                           args=load_args)
    draft = _load_wrapper(draft_spec, torch=torch, source_quantization=None, args=load_args)
    _validate_decoder_geometry(target, layers=80, expected_head_dim=128, label="target")
    _validate_decoder_geometry(draft, layers=32, expected_head_dim=128, label="draft")
    target_backend = HfGreedyBackend(target.model.language_model, torch=torch, device=args.target_device)
    draft_backend = HfGreedyBackend(draft.model.language_model, torch=torch, device=args.draft_device)
    source_rope = RotaryModuleAdapter(target.model.language_model.model.rotary_emb,
                                      torch=torch, device=args.draft_device)
    draft_rope = QwenRotaryAdapter(draft.model.language_model)
    residual = residual_metadata = None
    if args.residual is not None:
        from evaluate_prospective_voicebench import _load_residual
        residual, residual_metadata = _load_residual(
            args.residual, torch=torch, device=args.draft_device, mapper_digest=mapper.digest(),
            campaign={"source": (args.target_model, args.target_revision),
                      "target": (args.draft_model, args.draft_revision),
                      "residual_geometry": (32, 8, 128)},
        )
    text = args.text or _default_prompt(target.processor.tokenizer)

    def target_setup() -> tuple[Any, int, tuple[int, ...], dict[str, float], float]:
        wall = time.perf_counter()
        prefix, boundary, prompt_ids, phases = _source_prefix(
            target.model, target.processor, audio=audio, sampling_rate=sampling_rate,
            text=text, torch=torch, device=args.target_device)
        state, phases["target_boundary_decode"] = _timed(
            torch, (args.target_device,),
            lambda: target_backend.advance(DecodeState(prefix.cache, boundary, prefix.length), boundary))
        return state, boundary, prompt_ids, phases, (time.perf_counter() - wall) * 1000.0

    def native_draft_setup() -> tuple[Any, dict[str, float], float]:
        wall = time.perf_counter()
        prefix, boundary, _, phases = _source_prefix(
            draft.model, draft.processor, audio=audio, sampling_rate=sampling_rate,
            text=text, torch=torch, device=args.draft_device)
        state, phases["draft_boundary_decode"] = _timed(
            torch, (args.draft_device,),
            lambda: draft_backend.advance(DecodeState(prefix.cache, boundary, prefix.length), boundary))
        return state, phases, (time.perf_counter() - wall) * 1000.0

    def mapped_draft_setup(target_state: Any, boundary: int) -> tuple[Any, dict[str, float], float]:
        wall = time.perf_counter()
        phases: dict[str, float] = {}
        target_prefix = slice_cache(target_state.cache, end=-1, preserve_type=False)
        transferred, phases["selected_cache_transfer"] = _timed(
            torch, (args.target_device, args.draft_device),
            lambda: selected_cache_to_device(target_prefix, selected, device=args.draft_device,
                                              dtype=torch.bfloat16))
        positions = torch.arange(target_state.length - 1, device=args.draft_device, dtype=torch.long)
        mapped, phases["packed_centered_mapping"] = _timed(
            torch, (args.draft_device,),
            lambda: packed.map(transferred, positions=positions, source_rope=source_rope,
                               target_rope=draft_rope))
        if residual is not None:
            from evaluate_prospective_voicebench import _apply_residual

            mapped, phases["residual"] = _timed(
                torch, (args.draft_device,),
                lambda: _apply_residual(mapped, residual,
                    feature_mode=residual_metadata["feature_mode"], transferred_source=transferred,
                    mapper=mapper, positions=positions, source_rope=source_rope,
                    target_rope=draft_rope))
        cache, phases["draft_cache_materialization"] = _timed(
            torch, (args.draft_device,),
            lambda: create_dynamic_cache(tuple((x.keys, x.values) for x in mapped)))
        prefix_length = target_state.length - 1
        state, phases["draft_boundary_decode"] = _timed(
            torch, (args.draft_device,),
            lambda: draft_backend.advance(DecodeState(cache, boundary, prefix_length), boundary))
        return state, phases, (time.perf_counter() - wall) * 1000.0

    records: list[ArmRecord] = []
    for iteration in range(args.warmups + args.repetitions):
        measured = iteration >= args.warmups
        repetition = iteration - args.warmups
        native_state, _, prompt_ids, native_phases, native_setup_ms = target_setup()
        native_result = run_native_greedy(target=target_backend, state=native_state,
                                          max_new_tokens=args.max_new_tokens)
        native_tokens = native_result.token_ids
        if measured:
            records.append(_record(repetition=repetition, arm="native_70b_greedy",
                initialization=None, setup_ms=native_setup_ms, phases=native_phases,
                generation=native_result, tokenizer=target.processor.tokenizer, native=native_tokens))
        for initialization in ("native_audio_prefill", "mapped_70b_cache"):
            verifier_state, boundary, candidate_prompt_ids, target_phases, target_setup_ms = target_setup()
            if candidate_prompt_ids != prompt_ids:
                raise RuntimeError("target processor produced unstable prompt token IDs")
            if initialization == "native_audio_prefill":
                draft_state, draft_phases, draft_setup_ms = native_draft_setup()
            else:
                draft_state, draft_phases, draft_setup_ms = mapped_draft_setup(verifier_state, boundary)
            # Setups are deliberately serialized to avoid timing hidden overlap.
            setup_ms = target_setup_ms + draft_setup_ms
            generation = run_speculative_greedy(
                draft=draft_backend, draft_state=draft_state, verifier=target_backend,
                verifier_state=verifier_state, max_new_tokens=args.max_new_tokens,
                proposal_length=args.proposal_length, proposal_schedule=args.proposal_schedule,
                minimum_proposal_length=args.minimum_proposal_length,
                proposal_growth_full_streak=args.proposal_growth_full_streak)
            assert_exact_native_70b(native_tokens, generation.token_ids)
            if measured:
                arm = (
                    "speculative_native_8b_audio_prefill"
                    if initialization == "native_audio_prefill"
                    else "speculative_mapped_70b_to_8b"
                )
                records.append(_record(repetition=repetition, arm=arm,
                    initialization=initialization, setup_ms=setup_ms,
                    phases={**target_phases, **draft_phases, **generation.phase_timings_ms},
                    generation=generation, tokenizer=target.processor.tokenizer, native=native_tokens))
    payload = {
        "schema_version": SCHEMA_VERSION, "sample": sample, "reference": reference,
        "contract": {"fixed_token_greedy": True, "decode_tokens": args.max_new_tokens,
            "target_authoritative": True, "mapped_cache_installed_in_target": False,
            "proposal_length": args.proposal_length, "proposal_schedule": args.proposal_schedule,
            "minimum_proposal_length": args.minimum_proposal_length,
            "proposal_growth_full_streak": args.proposal_growth_full_streak,
            "final_split_explicitly_unlocked": bool(args.allow_final_split)},
        "pins": {"target": asdict(target_spec), "draft": asdict(draft_spec),
            "mapper_path": str(args.mapper), "mapper_sha256": mapper_sha,
            "mapper_digest": mapper.digest(), "residual_path": str(args.residual) if args.residual else None,
            "residual_sha256": residual_sha, "residual_metadata": residual_metadata},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "bitsandbytes": bitsandbytes.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(required_devices)],
            "shared_device": args.target_device == args.draft_device},
        "records": [asdict(x) for x in records], "summary": summarize(records),
        "integrity": {"all_speculative_exact_native_70b": all(
            x.exact_native_70b_match for x in records if x.arm != "native_70b_greedy")},
    }
    write_artifact_json(args.output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
