# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
"""Two-GPU manual greedy speculation for Ultravox 1B draft and 8B verifier.

The verifier always starts from its native audio prefill, so every committed token is
an Ultravox 8B greedy decision.  The draft starts either from its own audio prefill or
from the supplied 8B-to-1B mapper.  The latter reuses the verifier's audio prefill,
maps all but the final prompt token, and consumes that boundary token with the 1B
language model.  No approximate cache is ever installed in the verifier.

Model loading is intentionally lazy.  Defaults are immutable public Hub snapshots,
but every wrapper and backbone path/revision can be overridden by CLI or environment.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import platform
import re
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .artifacts import sha256_file, write_artifact_json
from .cache_adapter import create_dynamic_cache, slice_cache, to_legacy_cache
from .mapper import TransferMapArtifact, load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import QwenRotaryAdapter
from .qwen3_speculative_greedy_benchmark import (
    DecodeState,
    GenerationResult,
    HfGreedyBackend,
    run_native_greedy,
    run_speculative_greedy,
)
from .rope import apply_rope, invert_rope
from .ultravox_transfer import assert_tokenizer_identity, materialize_patched_wrapper_config

SCHEMA_VERSION = "ultravox-manual-speculative-greedy/v1"
FINAL_SPLIT = range(384, 455)

DEFAULT_VERIFIER_MODEL = "fixie-ai/ultravox-v0_5-llama-3_1-8b"
DEFAULT_VERIFIER_REVISION = "94aa77f70ca548e669ea61f737e159b2fddbb7f7"
DEFAULT_VERIFIER_BACKBONE = "NousResearch/Meta-Llama-3.1-8B-Instruct"
DEFAULT_VERIFIER_BACKBONE_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
DEFAULT_DRAFT_MODEL = "fixie-ai/ultravox-v0_5-llama-3_2-1b"
DEFAULT_DRAFT_REVISION = "b95bec8ab291eeb04b5cd600dd473377f6b79026"
DEFAULT_DRAFT_BACKBONE = "unsloth/Llama-3.2-1B-Instruct"
DEFAULT_DRAFT_BACKBONE_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
EXPECTED_KV_HEADS = 8
DRAFT_HEAD_DIM = 64
VERIFIER_HEAD_DIM = 128


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model: str
    revision: str
    backbone: str
    backbone_revision: str
    device: str


@dataclass(frozen=True, slots=True)
class LoadedUltravox:
    spec: ModelSpec
    model: Any
    processor: Any
    wrapper_snapshot: Path
    backbone_snapshot: Path
    patched_wrapper: Path


@dataclass(frozen=True, slots=True)
class PrefillMeasurement:
    state: DecodeState
    input_ids: tuple[int, ...]
    processor_ms: float
    host_to_device_ms: float
    audio_prefill_ms: float
    total_ms: float


@dataclass(frozen=True, slots=True)
class SetupMeasurement:
    verifier_state: DecodeState
    draft_state: DecodeState | None
    input_ids: tuple[int, ...]
    wall_ms: float
    phases_ms: dict[str, float]
    source_cache_bytes: int
    mapped_cache_bytes: int | None


@dataclass(frozen=True, slots=True)
class RunRecord:
    repetition: int
    arm: str
    draft_initialization: str | None
    token_ids: tuple[int, ...]
    token_ids_sha256: str
    text: str
    generated_tokens: int
    exact_native_match: bool
    ttft_ms: float
    decode_ms: float
    end_to_end_latency_ms: float
    decode_tokens_per_second: float
    draft_proposed: int
    draft_accepted: int
    draft_acceptance_rate: float | None
    setup_phases_ms: dict[str, float]
    decode_phases_ms: dict[str, float]
    source_cache_bytes: int
    mapped_cache_bytes: int | None
    token_agreement_rate: float | None = None
    common_prefix_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RotaryModuleAdapter:
    """Mapper RoPE adapter backed by a small detached rotary module."""

    def __init__(self, rotary: Any, *, torch: Any, device: str) -> None:
        self.rotary = copy.deepcopy(rotary).to(device)
        self.torch = torch
        self.device = device

    def _cos_sin(self, keys: Any, positions: Any) -> tuple[Any, Any]:
        position_ids = self.torch.as_tensor(positions, device=self.device, dtype=self.torch.long)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.shape[0] == 1 and keys.shape[0] > 1:
            position_ids = position_ids.expand(keys.shape[0], -1)
        if tuple(position_ids.shape) != (int(keys.shape[0]), int(keys.shape[2])):
            raise ValueError("positions do not match cache batch and sequence dimensions")
        reference = self.torch.zeros(
            (keys.shape[0], keys.shape[2], 1), device=self.device, dtype=keys.dtype
        )
        return self.rotary(reference, position_ids)

    def strip_keys(self, keys: Any, positions: Any, layer_index: int | None = None) -> Any:
        del layer_index
        cos, sin = self._cos_sin(keys, positions)
        return invert_rope(keys, cos, sin)

    def apply_keys(self, keys: Any, positions: Any, layer_index: int | None = None) -> Any:
        del layer_index
        cos, sin = self._cos_sin(keys, positions)
        return apply_rope(keys, cos, sin)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio-file", type=Path, help="Audio input; file I/O is excluded from TTFT")
    source.add_argument("--dataset-parquet", type=Path, help="VoiceBench/OpenBookQA parquet file")
    parser.add_argument("--dataset-index", type=int, help="Absolute parquet row index")
    parser.add_argument(
        "--allow-final-split",
        action="store_true",
        help="Explicitly unlock indices 384-454; never use this during development",
    )
    parser.add_argument("--text", help="Rendered Ultravox prompt; default is the audio MCQ template")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, help="Selected 8B-to-1B mapper safetensors")
    parser.add_argument(
        "--draft-init",
        choices=("auto", "native", "mapped"),
        default="auto",
        help="auto uses mapped when --mapper is supplied, otherwise native audio prefill",
    )
    parser.add_argument("--draft-device", default=_env("ULTRAVOX_DRAFT_DEVICE", "cuda:0"))
    parser.add_argument("--verifier-device", default=_env("ULTRAVOX_VERIFIER_DEVICE", "cuda:1"))
    parser.add_argument("--draft-model", default=_env("ULTRAVOX_DRAFT_MODEL", DEFAULT_DRAFT_MODEL))
    parser.add_argument("--draft-revision", default=_env("ULTRAVOX_DRAFT_REVISION", DEFAULT_DRAFT_REVISION))
    parser.add_argument(
        "--draft-backbone", default=_env("ULTRAVOX_DRAFT_BACKBONE", DEFAULT_DRAFT_BACKBONE)
    )
    parser.add_argument(
        "--draft-backbone-revision",
        default=_env("ULTRAVOX_DRAFT_BACKBONE_REVISION", DEFAULT_DRAFT_BACKBONE_REVISION),
    )
    parser.add_argument(
        "--verifier-model", default=_env("ULTRAVOX_VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL)
    )
    parser.add_argument(
        "--verifier-revision",
        default=_env("ULTRAVOX_VERIFIER_REVISION", DEFAULT_VERIFIER_REVISION),
    )
    parser.add_argument(
        "--verifier-backbone",
        default=_env("ULTRAVOX_VERIFIER_BACKBONE", DEFAULT_VERIFIER_BACKBONE),
    )
    parser.add_argument(
        "--verifier-backbone-revision",
        default=_env(
            "ULTRAVOX_VERIFIER_BACKBONE_REVISION", DEFAULT_VERIFIER_BACKBONE_REVISION
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--proposal-length", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--stop-on-eos", action="store_true")
    parser.add_argument(
        "--allow-token-drift-audit",
        action="store_true",
        help=(
            "Do not fail on chunk-verification/tokenwise numerical argmax drift; "
            "record agreement metrics instead. This is an audit mode, not exact decoding."
        ),
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    _validate_args(args, parser.error)
    return args


def _validate_args(args: argparse.Namespace, fail: Callable[[str], Any] | None = None) -> None:
    def reject(message: str) -> None:
        if fail is not None:
            fail(message)
        raise ValueError(message)

    if args.dataset_parquet is not None and args.dataset_index is None:
        reject("--dataset-index is required with --dataset-parquet")
    if args.audio_file is not None and args.dataset_index is not None:
        reject("--dataset-index is only valid with --dataset-parquet")
    if args.dataset_index is not None and args.dataset_index in FINAL_SPLIT and not args.allow_final_split:
        reject("dataset indices 384-454 are untouched final data; pass --allow-final-split only for final evaluation")
    if args.dataset_index is not None and args.dataset_index < 0:
        reject("--dataset-index must be non-negative")
    if args.max_new_tokens <= 0 or args.proposal_length <= 0:
        reject("token counts must be positive")
    if args.warmups < 0 or args.repetitions <= 0:
        reject("warmups must be non-negative and repetitions positive")
    if args.draft_device == args.verifier_device:
        reject("draft and verifier must use distinct devices")
    if any(
        re.fullmatch(r"cuda:\d+", device) is None
        for device in (args.draft_device, args.verifier_device)
    ):
        reject("draft and verifier devices must be explicit CUDA devices such as cuda:0")
    if args.draft_init == "mapped" and args.mapper is None:
        reject("--draft-init mapped requires --mapper")
    if args.draft_init == "native" and args.mapper is not None:
        reject("--mapper conflicts with --draft-init native; use auto or mapped")


def resolve_draft_initialization(requested: str, mapper: Path | None) -> str:
    if requested == "auto":
        return "mapped" if mapper is not None else "native"
    if requested == "mapped" and mapper is None:
        raise ValueError("mapped draft initialization requires a mapper")
    return requested


def validate_development_index(index: int, *, allow_final_split: bool = False) -> None:
    if index < 0:
        raise ValueError("dataset index must be non-negative")
    if index in FINAL_SPLIT and not allow_final_split:
        raise ValueError("dataset indices 384-454 are reserved for final evaluation")


def _snapshot(path_or_id: str, revision: str, *, local_files_only: bool) -> Path:
    candidate = Path(path_or_id).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=path_or_id,
            revision=revision,
            local_files_only=local_files_only,
        )
    ).resolve()


def _load_model(
    spec: ModelSpec,
    *,
    torch: Any,
    dtype: Any,
    attn_implementation: str,
    local_files_only: bool,
) -> LoadedUltravox:
    from transformers import AutoModel, AutoProcessor

    wrapper = _snapshot(spec.model, spec.revision, local_files_only=local_files_only)
    backbone = _snapshot(spec.backbone, spec.backbone_revision, local_files_only=local_files_only)
    patched = materialize_patched_wrapper_config(
        wrapper,
        backbone,
        output_dir=Path(tempfile.mkdtemp(prefix="ultravox-speculative-wrapper-")),
    )
    model = AutoModel.from_pretrained(
        str(patched),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=dtype,
        device_map={"": spec.device},
        attn_implementation=attn_implementation,
    ).eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(
        str(patched), trust_remote_code=True, local_files_only=True
    )
    return LoadedUltravox(spec, model, processor, wrapper, backbone, patched)


def _validate_decoder_geometry(
    loaded: LoadedUltravox,
    *,
    layers: int,
    expected_head_dim: int,
    label: str,
) -> None:
    config = loaded.model.language_model.config
    attention_heads = int(getattr(config, "num_attention_heads", 0))
    hidden_size = int(getattr(config, "hidden_size", 0))
    inferred_head_dim = hidden_size // attention_heads if attention_heads else 0
    head_dim = int(getattr(config, "head_dim", 0) or inferred_head_dim)
    expected = {
        "num_hidden_layers": layers,
        "num_key_value_heads": EXPECTED_KV_HEADS,
        "head_dim": expected_head_dim,
    }
    actual = {
        "num_hidden_layers": int(getattr(config, "num_hidden_layers", 0)),
        "num_key_value_heads": int(getattr(config, "num_key_value_heads", 0)),
        "head_dim": head_dim,
    }
    mismatches = [
        f"{name}={actual[name]} (expected {value})"
        for name, value in expected.items()
        if actual[name] != value
    ]
    if mismatches:
        raise ValueError(f"{label} decoder geometry mismatch: " + ", ".join(mismatches))


def _sync(torch: Any, *devices: str) -> None:
    if not torch.cuda.is_available():
        return
    for device in dict.fromkeys(devices):
        torch.cuda.synchronize(device)


def _move_inputs(encoded: Mapping[str, Any], *, device: str, dtype: Any) -> dict[str, Any]:
    moved = {key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()}
    if "audio_values" in moved:
        moved["audio_values"] = moved["audio_values"].to(dtype=dtype)
    return moved


def _audio_prefill(
    loaded: LoadedUltravox,
    *,
    audio: Any,
    sampling_rate: int,
    text: str,
    torch: Any,
    clock: Callable[[], float] = time.perf_counter,
) -> PrefillMeasurement:
    _sync(torch, loaded.spec.device)
    total_started = clock()
    processor_started = clock()
    encoded = loaded.processor(
        text=text, audio=audio, sampling_rate=sampling_rate, return_tensors="pt"
    )
    processor_ms = (clock() - processor_started) * 1000.0
    move_started = clock()
    inputs = _move_inputs(dict(encoded), device=loaded.spec.device, dtype=loaded.model.dtype)
    _sync(torch, loaded.spec.device)
    move_ms = (clock() - move_started) * 1000.0
    prefill_started = clock()
    with torch.inference_mode():
        output = loaded.model(**inputs, use_cache=True, return_dict=True)
    _sync(torch, loaded.spec.device)
    prefill_ms = (clock() - prefill_started) * 1000.0
    input_ids = tuple(int(token) for token in inputs["input_ids"][0].detach().cpu().tolist())
    if not input_ids:
        raise ValueError("Ultravox processor produced empty input_ids")
    state = DecodeState(
        cache=output.past_key_values,
        next_token=int(output.logits[:, -1, :].argmax(dim=-1).item()),
        length=len(input_ids),
    )
    return PrefillMeasurement(
        state=state,
        input_ids=input_ids,
        processor_ms=processor_ms,
        host_to_device_ms=move_ms,
        audio_prefill_ms=prefill_ms,
        total_ms=(clock() - total_started) * 1000.0,
    )


def _cache_bytes(cache: Any) -> int:
    return sum(
        int(tensor.numel()) * int(tensor.element_size())
        for layer in to_legacy_cache(cache)
        for tensor in layer
    )


def _native_setup(prefill: PrefillMeasurement) -> SetupMeasurement:
    return SetupMeasurement(
        verifier_state=prefill.state,
        draft_state=None,
        input_ids=prefill.input_ids,
        wall_ms=prefill.total_ms,
        phases_ms={
            "verifier_processor": prefill.processor_ms,
            "verifier_host_to_device": prefill.host_to_device_ms,
            "verifier_audio_prefill": prefill.audio_prefill_ms,
        },
        source_cache_bytes=_cache_bytes(prefill.state.cache),
        mapped_cache_bytes=None,
    )


def _parallel_native_draft_setup(
    *,
    verifier: LoadedUltravox,
    draft: LoadedUltravox,
    audio: Any,
    sampling_rate: int,
    text: str,
    torch: Any,
) -> SetupMeasurement:
    _sync(torch, verifier.spec.device, draft.spec.device)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        verifier_future = pool.submit(
            _audio_prefill,
            verifier,
            audio=audio,
            sampling_rate=sampling_rate,
            text=text,
            torch=torch,
        )
        draft_future = pool.submit(
            _audio_prefill,
            draft,
            audio=audio,
            sampling_rate=sampling_rate,
            text=text,
            torch=torch,
        )
        verifier_prefill = verifier_future.result()
        draft_prefill = draft_future.result()
    _sync(torch, verifier.spec.device, draft.spec.device)
    wall_ms = (time.perf_counter() - started) * 1000.0
    if verifier_prefill.input_ids != draft_prefill.input_ids:
        raise ValueError("verifier and draft processors produced different token IDs")
    phases = {
        "parallel_prefill_wall": wall_ms,
        "verifier_processor": verifier_prefill.processor_ms,
        "verifier_host_to_device": verifier_prefill.host_to_device_ms,
        "verifier_audio_prefill": verifier_prefill.audio_prefill_ms,
        "draft_processor": draft_prefill.processor_ms,
        "draft_host_to_device": draft_prefill.host_to_device_ms,
        "draft_audio_prefill": draft_prefill.audio_prefill_ms,
    }
    return SetupMeasurement(
        verifier_state=verifier_prefill.state,
        draft_state=draft_prefill.state,
        input_ids=verifier_prefill.input_ids,
        wall_ms=wall_ms,
        phases_ms=phases,
        source_cache_bytes=_cache_bytes(verifier_prefill.state.cache),
        mapped_cache_bytes=None,
    )


def _mapped_draft_setup(
    *,
    verifier_prefill: PrefillMeasurement,
    draft_backend: HfGreedyBackend,
    mapper: TransferMapArtifact,
    source_rope: Any,
    target_rope: Any,
    draft_device: str,
    draft_dtype: Any,
    torch: Any,
) -> SetupMeasurement:
    phases = {
        "verifier_processor": verifier_prefill.processor_ms,
        "verifier_host_to_device": verifier_prefill.host_to_device_ms,
        "verifier_audio_prefill": verifier_prefill.audio_prefill_ms,
    }
    total_started = time.perf_counter()
    prefix_length = verifier_prefill.state.length - 1
    if prefix_length <= 0:
        raise ValueError("mapped draft initialization requires at least two input tokens")
    source_prefix = slice_cache(verifier_prefill.state.cache, end=-1, preserve_type=False)

    transfer_started = time.perf_counter()
    transferred = tuple(
        (
            key.to(device=draft_device, dtype=draft_dtype),
            value.to(device=draft_device, dtype=draft_dtype),
        )
        for key, value in to_legacy_cache(source_prefix)
    )
    _sync(torch, draft_device)
    phases["verifier_cache_transfer"] = (time.perf_counter() - transfer_started) * 1000.0

    positions = torch.arange(prefix_length, device=draft_device, dtype=torch.long)
    map_started = time.perf_counter()
    mapped_layers = map_source_cache_to_target_cache(
        transferred,
        mapper,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
    )
    mapped_cache = create_dynamic_cache(
        tuple((layer.keys, layer.values) for layer in mapped_layers)
    )
    _sync(torch, draft_device)
    phases["cache_mapping"] = (time.perf_counter() - map_started) * 1000.0

    boundary_started = time.perf_counter()
    boundary = int(verifier_prefill.input_ids[-1])
    draft_state = draft_backend.advance(
        DecodeState(cache=mapped_cache, next_token=0, length=prefix_length), boundary
    )
    phases["draft_boundary_decode"] = (time.perf_counter() - boundary_started) * 1000.0
    mapping_setup_ms = (time.perf_counter() - total_started) * 1000.0
    phases["mapped_draft_setup"] = mapping_setup_ms
    return SetupMeasurement(
        verifier_state=verifier_prefill.state,
        draft_state=draft_state,
        input_ids=verifier_prefill.input_ids,
        wall_ms=verifier_prefill.total_ms + mapping_setup_ms,
        phases_ms=phases,
        source_cache_bytes=_cache_bytes(verifier_prefill.state.cache),
        mapped_cache_bytes=_cache_bytes(draft_state.cache),
    )


def _tokens_sha256(tokens: Sequence[int]) -> str:
    payload = json.dumps([int(token) for token in tokens], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def token_identity_metrics(
    native_tokens: Sequence[int], candidate_tokens: Sequence[int]
) -> tuple[float, int]:
    native = tuple(int(token) for token in native_tokens)
    candidate = tuple(int(token) for token in candidate_tokens)
    denominator = max(len(native), len(candidate), 1)
    agreement = sum(
        int(left == right) for left, right in zip(native, candidate, strict=False)
    ) / denominator
    common_prefix = 0
    for left, right in zip(native, candidate, strict=False):
        if left != right:
            break
        common_prefix += 1
    return agreement, common_prefix


def assert_exact_token_identity(
    native_tokens: Sequence[int], speculative_tokens: Sequence[int]
) -> None:
    native = tuple(int(token) for token in native_tokens)
    speculative = tuple(int(token) for token in speculative_tokens)
    if speculative != native:
        raise AssertionError(
            "manual speculation diverged from native 8B greedy output: "
            f"native={native!r}, speculative={speculative!r}"
        )


def make_run_record(
    *,
    repetition: int,
    arm: str,
    initialization: str | None,
    setup: SetupMeasurement,
    generation: GenerationResult,
    tokenizer: Any,
    native_tokens: Sequence[int],
) -> RunRecord:
    exact = tuple(generation.token_ids) == tuple(int(token) for token in native_tokens)
    agreement, common_prefix = (
        token_identity_metrics(native_tokens, generation.token_ids)
        if native_tokens
        else (None, None)
    )
    return RunRecord(
        repetition=repetition,
        arm=arm,
        draft_initialization=initialization,
        token_ids=generation.token_ids,
        token_ids_sha256=_tokens_sha256(generation.token_ids),
        text=tokenizer.decode(generation.token_ids, skip_special_tokens=True),
        generated_tokens=len(generation.token_ids),
        exact_native_match=exact,
        ttft_ms=setup.wall_ms + generation.ttft_ms,
        decode_ms=generation.total_latency_ms,
        end_to_end_latency_ms=setup.wall_ms + generation.total_latency_ms,
        decode_tokens_per_second=generation.committed_tokens_per_second,
        draft_proposed=generation.draft_proposed,
        draft_accepted=generation.draft_accepted,
        draft_acceptance_rate=generation.draft_acceptance_rate,
        setup_phases_ms=dict(setup.phases_ms),
        decode_phases_ms=dict(generation.phase_timings_ms),
        source_cache_bytes=setup.source_cache_bytes,
        mapped_cache_bytes=setup.mapped_cache_bytes,
        token_agreement_rate=agreement,
        common_prefix_tokens=common_prefix,
    )


def summarize_records(records: Sequence[RunRecord]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot summarize zero runs")
    by_arm: dict[str, list[RunRecord]] = {}
    for record in records:
        by_arm.setdefault(record.arm, []).append(record)
    summary: dict[str, Any] = {}
    for arm, arm_records in sorted(by_arm.items()):
        rates = [record.draft_acceptance_rate for record in arm_records if record.draft_acceptance_rate is not None]
        summary[arm] = {
            "runs": len(arm_records),
            "all_exact_native_match": all(record.exact_native_match for record in arm_records),
            "median_ttft_ms": statistics.median(record.ttft_ms for record in arm_records),
            "median_decode_ms": statistics.median(record.decode_ms for record in arm_records),
            "median_end_to_end_latency_ms": statistics.median(
                record.end_to_end_latency_ms for record in arm_records
            ),
            "median_decode_tokens_per_second": statistics.median(
                record.decode_tokens_per_second for record in arm_records
            ),
            "median_draft_acceptance_rate": statistics.median(rates) if rates else None,
            "median_token_agreement_rate": statistics.median(
                record.token_agreement_rate
                for record in arm_records
                if record.token_agreement_rate is not None
            )
            if any(record.token_agreement_rate is not None for record in arm_records)
            else None,
            "median_common_prefix_tokens": statistics.median(
                record.common_prefix_tokens
                for record in arm_records
                if record.common_prefix_tokens is not None
            )
            if any(record.common_prefix_tokens is not None for record in arm_records)
            else None,
        }
    if "native_8b_greedy" in summary and "manual_speculative_greedy" in summary:
        native = summary["native_8b_greedy"]
        speculative = summary["manual_speculative_greedy"]
        summary["comparison"] = {
            "decode_tps_speedup": (
                speculative["median_decode_tokens_per_second"]
                / native["median_decode_tokens_per_second"]
            ),
            "ttft_ratio": speculative["median_ttft_ms"] / native["median_ttft_ms"],
            "end_to_end_latency_ratio": (
                speculative["median_end_to_end_latency_ms"]
                / native["median_end_to_end_latency_ms"]
            ),
        }
    return summary


def _load_audio(args: argparse.Namespace) -> tuple[Any, int, str | None, dict[str, Any]]:
    import numpy as np
    import soundfile as sf

    if args.audio_file is not None:
        audio, sampling_rate = sf.read(args.audio_file, dtype="float32", always_2d=False)
        sample = {"kind": "audio_file", "path": str(args.audio_file)}
        reference = None
    else:
        validate_development_index(args.dataset_index, allow_final_split=args.allow_final_split)
        import pyarrow.parquet as pq

        table = pq.read_table(args.dataset_parquet).slice(args.dataset_index, 1)
        rows = table.to_pylist()
        if not rows:
            raise IndexError(f"dataset index {args.dataset_index} is outside the parquet file")
        row = rows[0]
        audio, sampling_rate = sf.read(
            io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False
        )
        reference = str(row.get("reference", "")).strip() or None
        sample = {
            "kind": "parquet",
            "path": str(args.dataset_parquet),
            "index": args.dataset_index,
            "final_split_unlocked": bool(args.allow_final_split),
            "reference": reference,
        }
    if getattr(audio, "ndim", 1) == 2:
        audio = np.mean(audio, axis=1)
    return audio, int(sampling_rate), reference, sample


def _default_prompt(tokenizer: Any) -> str:
    turns = [
        {
            "role": "system",
            "content": "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D.",
        },
        {"role": "user", "content": "<|audio|>"},
    ]
    return tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)


def _validate_mapper(mapper: TransferMapArtifact, verifier: ModelSpec, draft: ModelSpec) -> None:
    mismatches = []
    for label, actual, expected in (
        ("source revision", mapper.source_revision, verifier.revision),
        ("target revision", mapper.target_revision, draft.revision),
    ):
        if actual != expected:
            mismatches.append(f"{label}: mapper={actual!r}, requested={expected!r}")
    if mismatches:
        raise ValueError("mapper/model pin mismatch: " + "; ".join(mismatches))
    if len(mapper.layer_maps) != 16:
        raise ValueError(f"8B-to-1B mapper must produce 16 layers, got {len(mapper.layer_maps)}")
    if mapper.source_kv_heads != EXPECTED_KV_HEADS or mapper.head_dim != VERIFIER_HEAD_DIM:
        raise ValueError("8B-to-1B mapper KV geometry does not match Ultravox")


def _cuda_environment(torch: Any) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("this benchmark requires at least two CUDA GPUs")
    requested_indices = {
        int(args.draft_device.split(":", 1)[1]),
        int(args.verifier_device.split(":", 1)[1]),
    }
    if max(requested_indices) >= torch.cuda.device_count():
        raise RuntimeError(
            f"requested devices {sorted(requested_indices)} but only "
            f"{torch.cuda.device_count()} CUDA devices are visible"
        )
    initialization = resolve_draft_initialization(args.draft_init, args.mapper)
    audio, sampling_rate, _reference, sample = _load_audio(args)
    dtype = getattr(torch, args.dtype)
    draft_spec = ModelSpec(
        args.draft_model,
        args.draft_revision,
        args.draft_backbone,
        args.draft_backbone_revision,
        args.draft_device,
    )
    verifier_spec = ModelSpec(
        args.verifier_model,
        args.verifier_revision,
        args.verifier_backbone,
        args.verifier_backbone_revision,
        args.verifier_device,
    )
    print("loading frozen Ultravox 1B draft on " + args.draft_device, flush=True)
    draft = _load_model(
        draft_spec,
        torch=torch,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )
    print("loading frozen Ultravox 8B verifier on " + args.verifier_device, flush=True)
    verifier = _load_model(
        verifier_spec,
        torch=torch,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )
    _validate_decoder_geometry(
        draft, layers=16, expected_head_dim=DRAFT_HEAD_DIM, label="draft"
    )
    _validate_decoder_geometry(
        verifier, layers=32, expected_head_dim=VERIFIER_HEAD_DIM, label="verifier"
    )
    assert_tokenizer_identity(verifier.processor.tokenizer, draft.processor.tokenizer)
    text = args.text or _default_prompt(verifier.processor.tokenizer)
    draft_backend = HfGreedyBackend(
        draft.model.language_model, torch=torch, device=args.draft_device
    )
    verifier_backend = HfGreedyBackend(
        verifier.model.language_model, torch=torch, device=args.verifier_device
    )

    mapper = None
    source_rope = None
    target_rope = QwenRotaryAdapter(draft.model.language_model)
    if initialization == "mapped":
        mapper = load_mapper_artifact(args.mapper, device=args.draft_device, dtype=dtype)
        _validate_mapper(mapper, verifier_spec, draft_spec)
        source_rotary = verifier.model.language_model.model.rotary_emb
        source_rope = RotaryModuleAdapter(
            source_rotary, torch=torch, device=args.draft_device
        )

    eos = verifier.processor.tokenizer.eos_token_id if args.stop_on_eos else None
    measured: list[RunRecord] = []
    total_iterations = args.warmups + args.repetitions
    for iteration in range(total_iterations):
        repetition = iteration - args.warmups
        is_warmup = iteration < args.warmups
        native_first = iteration % 2 == 0
        native_record: RunRecord | None = None
        speculative_record: RunRecord | None = None

        def native_arm() -> RunRecord:
            prefill = _audio_prefill(
                verifier, audio=audio, sampling_rate=sampling_rate, text=text, torch=torch
            )
            setup = _native_setup(prefill)
            generation = run_native_greedy(
                target=verifier_backend,
                state=setup.verifier_state,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos,
            )
            return make_run_record(
                repetition=repetition,
                arm="native_8b_greedy",
                initialization=None,
                setup=setup,
                generation=generation,
                tokenizer=verifier.processor.tokenizer,
                native_tokens=generation.token_ids,
            )

        def speculative_arm(native_tokens: Sequence[int] = ()) -> RunRecord:
            if initialization == "native":
                setup = _parallel_native_draft_setup(
                    verifier=verifier,
                    draft=draft,
                    audio=audio,
                    sampling_rate=sampling_rate,
                    text=text,
                    torch=torch,
                )
            else:
                verifier_prefill = _audio_prefill(
                    verifier, audio=audio, sampling_rate=sampling_rate, text=text, torch=torch
                )
                assert mapper is not None and source_rope is not None
                setup = _mapped_draft_setup(
                    verifier_prefill=verifier_prefill,
                    draft_backend=draft_backend,
                    mapper=mapper,
                    source_rope=source_rope,
                    target_rope=target_rope,
                    draft_device=args.draft_device,
                    draft_dtype=dtype,
                    torch=torch,
                )
            assert setup.draft_state is not None
            generation = run_speculative_greedy(
                draft=draft_backend,
                draft_state=setup.draft_state,
                verifier=verifier_backend,
                verifier_state=setup.verifier_state,
                max_new_tokens=args.max_new_tokens,
                proposal_length=args.proposal_length,
                eos_token_id=eos,
            )
            record = make_run_record(
                repetition=repetition,
                arm="manual_speculative_greedy",
                initialization=initialization,
                setup=setup,
                generation=generation,
                tokenizer=verifier.processor.tokenizer,
                native_tokens=native_tokens,
            )
            if (
                native_tokens
                and not record.exact_native_match
                and not args.allow_token_drift_audit
            ):
                assert_exact_token_identity(native_tokens, record.token_ids)
            return record

        # Alternate arm order to distribute thermal and cache-order effects. Exactness
        # is checked only after both paired outputs exist.
        if native_first:
            native_record = native_arm()
            speculative_record = speculative_arm(native_record.token_ids)
        else:
            speculative_record = speculative_arm()
            native_record = native_arm()
            exact = speculative_record.token_ids == native_record.token_ids
            agreement, common_prefix = token_identity_metrics(
                native_record.token_ids, speculative_record.token_ids
            )
            speculative_record = replace(
                speculative_record,
                exact_native_match=exact,
                token_agreement_rate=agreement,
                common_prefix_tokens=common_prefix,
            )
            if not exact and not args.allow_token_drift_audit:
                assert_exact_token_identity(
                    native_record.token_ids, speculative_record.token_ids
                )
        if not is_warmup:
            measured.extend((native_record, speculative_record))
        print(
            json.dumps(
                {
                    "iteration": iteration + 1,
                    "total": total_iterations,
                    "warmup": is_warmup,
                    "speculative_tps": speculative_record.decode_tokens_per_second,
                    "acceptance": speculative_record.draft_acceptance_rate,
                    "exact": speculative_record.exact_native_match,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    summary = summarize_records(measured)
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "configuration": {
            "draft": asdict(draft_spec),
            "verifier": asdict(verifier_spec),
            "draft_initialization": initialization,
            "mapper": str(args.mapper) if args.mapper is not None else None,
            "mapper_sha256": sha256_file(args.mapper) if args.mapper is not None else None,
            "max_new_tokens": args.max_new_tokens,
            "proposal_length": args.proposal_length,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "stop_on_eos": args.stop_on_eos,
            "allow_token_drift_audit": args.allow_token_drift_audit,
            "dtype": args.dtype,
            "attention_implementation": args.attn_implementation,
        },
        "measurement_contract": {
            "ttft": "audio processor + host-to-device + audio prefill + mapping/boundary when applicable + time to first exact commit",
            "decode_tps": "committed output tokens divided by synchronized post-prefill manual decode wall time",
            "model_loading_included": False,
            "audio_file_or_dataset_io_included": False,
            "native_draft_prefills_run_concurrently": initialization == "native",
            "verifier_cache": "always native Ultravox 8B audio prefill; mapped cache is draft-only",
            "exactness": (
                "token drift audit: mismatches are retained and quantified; this is not exact decoding"
                if args.allow_token_drift_audit
                else "every measured speculative token sequence must equal paired native 8B greedy token IDs"
            ),
            "forced_length": not args.stop_on_eos,
        },
        "sample": sample,
        "prompt": text,
        "environment": _cuda_environment(torch),
        "runs": [record.to_dict() for record in measured],
        "summary": summary,
    }
    write_artifact_json(args.output, artifact)
    return artifact


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
