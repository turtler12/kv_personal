# pyright: reportMissingImports=false
"""Acceptance-aligned two-H100 Ultravox multi-length latency benchmark.

The runner measures three real public paths under one co-resident model load:
small-model native audio generation, source-to-target KV transfer, and large-model
native audio generation. Every request includes a fresh audio prefill and forced
greedy generation. Model, mapper, and optional residual loading are timed
separately and excluded from request latency. When a residual is supplied, its
per-request computation is part of the transfer arm's measured latency.

No network transport or remote job control is performed by this module. It fails
closed when exactly physical H100 GPUs 0 and 1 are not exclusively available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import sha256_file, write_artifact_json
from .cache_adapter import create_dynamic_cache
from .mapper import load_mapper_artifact, pack_linear_mapper
from .modeling import QwenRotaryAdapter
from .qwen3_speculative_greedy_benchmark import (
    DecodeState,
    HfGreedyBackend,
    run_native_greedy,
)
from .ultravox_70b_to_8b_benchmark import (
    _load_wrapper,
    _memory,
    _source_prefix,
    _timed,
    selected_cache_to_device,
)
from .ultravox_speculative_greedy_benchmark import (
    ModelSpec,
    RotaryModuleAdapter,
    _default_prompt,
    _load_audio,
    _sync,
    _validate_decoder_geometry,
)
from .ultravox_transfer import assert_tokenizer_identity

SCHEMA_VERSION = "ultravox-multi-length-three-arm-latency/v1"
LATENCY_RESIDUAL_PROFILE_SCHEMA = "ultravox-latency-residual-profiles/v1"
TOKEN_LENGTHS = (16, 64, 128, 256)
ARMS = ("native_small", "transfer", "native_large")
DEFAULT_WARMUPS = 3
DEFAULT_REPETITIONS = 12
# These rows were historically called a final split, but have since been reused
# for optimization and latency work. Keep the existing explicit-unlock guard
# without representing them as untouched prospective data.
LEGACY_HELDOUT_SPLIT = range(384, 455)
EXPECTED_VISIBLE_GPUS = (0, 1)
ULTRAVOX_8B_TO_1B_MAPPER_SHA256 = (
    "a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa"
)


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    source_model: str
    source_revision: str
    source_backbone: str
    source_backbone_revision: str
    source_layers: int
    source_head_dim: int
    source_quantization: str | None
    target_model: str
    target_revision: str
    target_backbone: str
    target_backbone_revision: str
    target_layers: int
    target_kv_heads: int
    target_head_dim: int
    residual_feature_modes: tuple[str, ...]
    residual_kinds: tuple[str, ...]
    residual_pair: str | None

    def source_spec(self) -> ModelSpec:
        return ModelSpec(
            self.source_model,
            self.source_revision,
            self.source_backbone,
            self.source_backbone_revision,
            "cuda:0",
        )

    def target_spec(self) -> ModelSpec:
        return ModelSpec(
            self.target_model,
            self.target_revision,
            self.target_backbone,
            self.target_backbone_revision,
            "cuda:1",
        )


PROFILES = {
    "70b-to-8b": Profile(
        name="70b-to-8b",
        source_model="fixie-ai/ultravox-v0_5-llama-3_3-70b",
        source_revision="adbc4202680235e7d9b7666a5a6de3e666c36eec",
        source_backbone="mlx-community/Llama-3.3-70B-Instruct-bf16",
        source_backbone_revision="7ced2d99aa416177f4a9b582bb1d7f6f45457e44",
        source_layers=80,
        source_head_dim=128,
        source_quantization="nf4",
        target_model="fixie-ai/ultravox-v0_5-llama-3_1-8b",
        target_revision="94aa77f70ca548e669ea61f737e159b2fddbb7f7",
        target_backbone="NousResearch/Meta-Llama-3.1-8B-Instruct",
        target_backbone_revision="d10aef7999a2b5ba950ab3974312feeedbfe0b77",
        target_layers=32,
        target_kv_heads=8,
        target_head_dim=128,
        residual_feature_modes=("mapper_source_base",),
        residual_kinds=("gated",),
        residual_pair=None,
    ),
    "8b-to-1b": Profile(
        name="8b-to-1b",
        source_model="fixie-ai/ultravox-v0_5-llama-3_1-8b",
        source_revision="94aa77f70ca548e669ea61f737e159b2fddbb7f7",
        source_backbone="NousResearch/Meta-Llama-3.1-8B-Instruct",
        source_backbone_revision="d10aef7999a2b5ba950ab3974312feeedbfe0b77",
        source_layers=32,
        source_head_dim=128,
        source_quantization=None,
        target_model="fixie-ai/ultravox-v0_5-llama-3_2-1b",
        target_revision="b95bec8ab291eeb04b5cd600dd473377f6b79026",
        target_backbone="unsloth/Llama-3.2-1B-Instruct",
        target_backbone_revision="5a8abab4a5d6f164389b1079fb721cfab8d7126c",
        target_layers=16,
        target_kv_heads=8,
        target_head_dim=64,
        residual_feature_modes=("base",),
        residual_kinds=("mlp",),
        residual_pair="v05",
    ),
}


@dataclass(frozen=True, slots=True)
class Trial:
    arm: str
    generated_tokens: int
    repetition: int
    arm_order_position: int
    phases_ms: dict[str, float]
    ttft_ms: float
    post_ttft_decode_ms: float
    total_ms: float
    phase_sum_ms: float
    total_minus_phase_sum_ms: float
    post_ttft_tokens_per_second: float
    response_tokens_per_second: float
    cross_device_payload_bytes: int
    token_ids: tuple[int, ...]
    token_ids_sha256: str
    output: str
    prefix_cache_tokens: int
    boundary_token_id: int
    gpu_memory: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    source: Any
    target: Any
    source_backend: HfGreedyBackend
    target_backend: HfGreedyBackend
    packed_mapper: Any
    mapper: Any
    selected_layers: tuple[int, ...]
    residual: Any | None
    residual_feature_mode: str | None
    source_rope: Any
    target_rope: Any
    audio: Any
    sampling_rate: int
    text: str
    torch: Any


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    audio = parser.add_mutually_exclusive_group(required=True)
    audio.add_argument("--audio-file", type=Path)
    audio.add_argument("--dataset-parquet", type=Path)
    parser.add_argument("--dataset-index", type=int)
    parser.add_argument("--allow-final-split", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--mapper-sha256")
    parser.add_argument("--residual", type=Path)
    parser.add_argument("--residual-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="70b-to-8b")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=list(TOKEN_LENGTHS),
        help="Acceptance contract is fixed to 16 64 128 256.",
    )
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument(
        "--attn-implementation", choices=("sdpa", "eager"), default="sdpa"
    )
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.dataset_parquet is not None and args.dataset_index is None:
        parser.error("--dataset-parquet requires --dataset-index")
    if args.audio_file is not None and args.dataset_index is not None:
        parser.error("--dataset-index is only valid with --dataset-parquet")
    if (args.residual is None) != (args.residual_sha256 is None):
        parser.error("--residual and --residual-sha256 must be supplied together")
    for name in ("mapper_sha256", "residual_sha256"):
        value = getattr(args, name)
        if value is not None and (
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            parser.error(
                f"--{name.replace('_', '-')} must be 64 lowercase hexadecimal characters"
            )
    if args.dataset_index in LEGACY_HELDOUT_SPLIT and not args.allow_final_split:
        parser.error(
            "OpenBookQA indices 384-454 are burned legacy heldout data; "
            "--allow-final-split is required"
        )
    if tuple(args.lengths) != TOKEN_LENGTHS:
        parser.error("the acceptance contract requires --lengths 16 64 128 256")
    if args.warmups < 1:
        parser.error("at least one warmup is required")
    if args.repetitions < 2:
        parser.error("at least two repetitions are required")
    return args


def _nvidia_csv(query: str) -> list[list[str]]:
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [
        [part.strip() for part in line.split(",")]
        for line in output.splitlines()
        if line.strip()
    ]


def _competing_processes(gpu_uuids: set[str]) -> list[dict[str, Any]]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    competing: list[dict[str, Any]] = []
    for line in output.splitlines():
        gpu_uuid, separator, pid_text = line.partition(",")
        if not separator or gpu_uuid.strip() not in gpu_uuids:
            continue
        try:
            pid = int(pid_text.strip())
        except ValueError as error:
            raise RuntimeError(
                f"unexpected nvidia-smi compute row: {line!r}"
            ) from error
        if pid != os.getpid():
            competing.append({"gpu_uuid": gpu_uuid.strip(), "pid": pid})
    return competing


def assert_exclusive_gpus(inventory: Sequence[dict[str, Any]]) -> None:
    competing = _competing_processes({str(item["uuid"]) for item in inventory})
    if competing:
        raise RuntimeError(f"competing compute PIDs on benchmark GPUs: {competing}")


def validate_gpu_contract(torch: Any) -> list[dict[str, Any]]:
    """Fail closed unless physical GPUs 0 and 1 are the only visible H100s."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly '0,1'")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("benchmark requires exactly two visible CUDA devices")

    rows = _nvidia_csv("index,uuid,name,memory.total,memory.free")
    inventory: list[dict[str, Any]] = []
    for fields in rows:
        if len(fields) != 5:
            raise RuntimeError(f"unexpected nvidia-smi inventory row: {fields!r}")
        index, gpu_uuid, name, total_mib, free_mib = fields
        if int(index) not in EXPECTED_VISIBLE_GPUS:
            continue
        inventory.append(
            {
                "physical_index": int(index),
                "logical_index": int(index),
                "uuid": gpu_uuid,
                "name": name,
                "total_mib": int(total_mib),
                "free_mib_before_load": int(free_mib),
            }
        )
    inventory.sort(key=lambda item: item["physical_index"])
    if [item["physical_index"] for item in inventory] != list(EXPECTED_VISIBLE_GPUS):
        raise RuntimeError("nvidia-smi did not report physical GPUs 0 and 1")
    for item in inventory:
        logical_name = torch.cuda.get_device_name(item["logical_index"])
        if "H100" not in item["name"].upper() or "H100" not in logical_name.upper():
            raise RuntimeError(
                f"physical GPU{item['physical_index']} is not an H100: "
                f"nvidia-smi={item['name']!r}, torch={logical_name!r}"
            )
    assert_exclusive_gpus(inventory)
    return inventory


def validate_mapper(mapper: Any, profile: Profile) -> tuple[int, ...]:
    mismatches = []
    for label, actual, expected in (
        ("source model", mapper.source_model_id, profile.source_model),
        ("source revision", mapper.source_revision, profile.source_revision),
        ("target model", mapper.target_model_id, profile.target_model),
        ("target revision", mapper.target_revision, profile.target_revision),
    ):
        if actual != expected:
            mismatches.append(f"{label}: mapper={actual!r}, profile={expected!r}")
    if mismatches:
        raise ValueError("mapper/model pin mismatch: " + "; ".join(mismatches))
    ordered = sorted(mapper.layer_maps, key=lambda layer: layer.target_layer)
    if len(ordered) != profile.target_layers:
        raise ValueError(
            f"mapper must produce {profile.target_layers} target layers, "
            f"got {len(ordered)}"
        )
    if mapper.source_kv_heads != 8 or mapper.head_dim != profile.source_head_dim:
        raise ValueError("mapper source KV geometry does not match the profile")
    if [layer.target_layer for layer in ordered] != list(range(profile.target_layers)):
        raise ValueError("mapper target layers must be contiguous and profile-complete")
    for layer in ordered:
        if not layer.source_layers:
            raise ValueError("mapper target layers must select at least one source layer")
        feature_dim = (
            len(layer.source_layers) * mapper.source_kv_heads * mapper.head_dim
        )
        for kind, maps in (("key", layer.key_maps), ("value", layer.value_maps)):
            if len(maps) != profile.target_kv_heads:
                raise ValueError(
                    f"mapper target {kind} head count does not match the profile"
                )
            for target_head, head_map in enumerate(maps):
                if (
                    head_map.target_layer != layer.target_layer
                    or head_map.target_head != target_head
                    or head_map.kind != kind
                    or tuple(head_map.source_layers) != tuple(layer.source_layers)
                    or tuple(head_map.weights.shape)
                    != (feature_dim, profile.target_head_dim)
                    or tuple(head_map.x_mean.shape) != (feature_dim,)
                    or tuple(head_map.y_mean.shape) != (profile.target_head_dim,)
                ):
                    raise ValueError("mapper layer/head geometry does not match the profile")
    selected = tuple(
        sorted({index for layer in ordered for index in layer.source_layers})
    )
    if not selected or selected[0] < 0 or selected[-1] >= profile.source_layers:
        raise ValueError(
            "mapper selected source layers are outside the profile geometry"
        )
    return selected


def _mapper_source_count(mapper: Any) -> int:
    counts = {len(layer.source_layers) for layer in mapper.layer_maps}
    if len(counts) != 1:
        raise ValueError(
            "mapper_source_base residuals require a uniform source-layer count"
        )
    return counts.pop()


def validate_residual_metadata(
    metadata: Mapping[str, Any],
    *,
    profile: Profile,
    mapper: Any,
    mapper_digest: str,
) -> None:
    """Validate a loaded residual against the selected campaign before data/model work."""

    if metadata.get("format_version") != "real-kv-residual-rollout-checkpoint-v5":
        raise ValueError("residual checkpoint schema is not the registered v5 schema")
    if metadata.get("base_mode") != "ridge":
        raise ValueError("residual checkpoint must use the locked ridge mapper base")
    feature_mode = metadata.get("feature_mode")
    if feature_mode not in profile.residual_feature_modes:
        raise ValueError(
            f"residual checkpoint feature mode does not match {profile.name} campaign"
        )
    if metadata.get("mapper_digest") != mapper_digest:
        raise ValueError("residual checkpoint mapper digest mismatch")
    expected_source = f"{profile.source_model}@{profile.source_revision}"
    expected_target = f"{profile.target_model}@{profile.target_revision}"
    if metadata.get("source_teacher_pin") != expected_source:
        raise ValueError("residual checkpoint source pin mismatch")
    if metadata.get("target_decoder_pin") != expected_target:
        raise ValueError("residual checkpoint target pin mismatch")

    architecture = metadata.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("residual checkpoint architecture metadata is missing")
    required = {
        "kind",
        "layers",
        "heads",
        "head_dim",
        "input_dim",
        "rank",
        "key_rank",
        "value_rank",
    }
    if set(architecture) != required:
        raise ValueError("residual checkpoint architecture schema is incomplete")
    if architecture["kind"] not in profile.residual_kinds:
        raise ValueError("residual checkpoint architecture kind does not match campaign")
    if tuple(architecture[field] for field in ("layers", "heads", "head_dim")) != (
        profile.target_layers,
        profile.target_kv_heads,
        profile.target_head_dim,
    ):
        raise ValueError("residual checkpoint layer/head geometry does not match profile")
    for field in ("rank", "key_rank", "value_rank"):
        value = architecture[field]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"residual checkpoint {field} must be a positive integer")
    expected_input_dim = profile.target_head_dim
    if feature_mode == "mapper_source_base":
        expected_input_dim = profile.source_head_dim * (_mapper_source_count(mapper) + 1)
    if architecture["input_dim"] != expected_input_dim:
        raise ValueError("residual checkpoint input geometry does not match mapper features")

    training = metadata.get("training_config")
    if not isinstance(training, Mapping):
        raise ValueError("residual checkpoint campaign metadata is missing")
    if profile.residual_pair is not None:
        if (
            training.get("pair_key") != profile.residual_pair
            or architecture["rank"] != training.get("rank")
            or architecture["key_rank"] != training.get("rank")
            or architecture["value_rank"] != training.get("rank")
        ):
            raise ValueError("residual checkpoint campaign does not match official v0.5")
    else:
        mapper_k = _mapper_source_count(mapper)
        expected_training = {
            "base_mode": "ridge",
            "feature_mode": "mapper_source_base",
            "residual_kind": "gated",
            "key_rank": 4,
            "value_rank": 64,
            "source_layers": profile.source_layers,
            "target_layers": profile.target_layers,
            "kv_heads": profile.target_kv_heads,
            "head_dim": profile.target_head_dim,
            "mapper_k": mapper_k,
            "residual_input_dim": expected_input_dim,
        }
        if (
            (architecture["rank"], architecture["key_rank"], architecture["value_rank"])
            != (64, 4, 64)
            or any(
                training.get(key) != value for key, value in expected_training.items()
            )
        ):
            raise ValueError("residual checkpoint training campaign geometry mismatch")


def pack_profile_mapper(mapper: Any, profile: Profile, *, torch: Any) -> Any:
    """Pack a mapper while retaining distinct source and target head widths."""

    packed = pack_linear_mapper(mapper, device="cuda:1", dtype=torch.bfloat16)
    if profile.source_head_dim == profile.target_head_dim:
        return packed
    return replace(
        packed,
        layer_maps=tuple(
            replace(layer, head_dim=profile.target_head_dim)
            for layer in packed.layer_maps
        ),
    )


def load_validated_residual(
    path: Path,
    *,
    torch: Any,
    profile: Profile,
    mapper: Any,
    mapper_digest: str,
) -> tuple[Any, dict[str, Any]]:
    """Load residual state on CPU and validate it before any model or data execution."""

    from .residual_rollout import load_residual_for_inference

    residual, metadata = load_residual_for_inference(
        path,
        torch=torch,
        device="cpu",
        dtype=torch.float32,
        base_mode="ridge",
        mapper_digest=mapper_digest,
    )
    validate_residual_metadata(
        metadata,
        profile=profile,
        mapper=mapper,
        mapper_digest=mapper_digest,
    )
    return residual, metadata


def _rotated_arms(iteration: int) -> tuple[str, ...]:
    offset = iteration % len(ARMS)
    return ARMS[offset:] + ARMS[:offset]


def _phase_names(phases: dict[str, float], prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_audio_processor": phases["audio_processor"],
        f"{prefix}_host_to_device": phases["source_host_to_device"],
        f"{prefix}_audio_prefix_prefill": phases["source_audio_prefix_prefill"],
    }


def _token_digest(tokens: Sequence[int]) -> str:
    return hashlib.sha256(
        json.dumps(list(tokens), separators=(",", ":")).encode()
    ).hexdigest()


def _finish_trial(
    *,
    arm: str,
    tokens: int,
    repetition: int,
    arm_order_position: int,
    phases: dict[str, float],
    ttft_ms: float,
    decode_ms: float,
    total_ms: float,
    generation: Any,
    tokenizer: Any,
    prefix_length: int,
    boundary: int,
    torch: Any,
    cross_device_payload_bytes: int = 0,
) -> Trial:
    token_ids = tuple(int(token) for token in generation.token_ids)
    if len(token_ids) != tokens:
        raise AssertionError(
            f"{arm} returned {len(token_ids)} forced tokens; expected {tokens}"
        )
    post_ttft_tokens = max(len(token_ids) - 1, 0)
    complete_phases = {**phases, "post_ttft_decode": decode_ms}
    phase_sum_ms = sum(complete_phases.values())
    return Trial(
        arm=arm,
        generated_tokens=tokens,
        repetition=repetition,
        arm_order_position=arm_order_position,
        phases_ms=complete_phases,
        ttft_ms=ttft_ms,
        post_ttft_decode_ms=decode_ms,
        total_ms=total_ms,
        phase_sum_ms=phase_sum_ms,
        total_minus_phase_sum_ms=total_ms - phase_sum_ms,
        post_ttft_tokens_per_second=(
            post_ttft_tokens / (decode_ms / 1000.0) if decode_ms > 0 else float("inf")
        ),
        response_tokens_per_second=(
            len(token_ids) / (total_ms / 1000.0) if total_ms > 0 else float("inf")
        ),
        cross_device_payload_bytes=cross_device_payload_bytes,
        token_ids=token_ids,
        token_ids_sha256=_token_digest(token_ids),
        output=tokenizer.decode(token_ids, skip_special_tokens=True),
        prefix_cache_tokens=prefix_length,
        boundary_token_id=boundary,
        gpu_memory=_memory(torch),
    )


def _native_trial(
    context: RuntimeContext,
    *,
    arm: str,
    tokens: int,
    repetition: int,
    arm_order_position: int,
) -> Trial:
    if arm == "native_small":
        loaded = context.target
        backend = context.target_backend
        device = "cuda:1"
    elif arm == "native_large":
        loaded = context.source
        backend = context.source_backend
        device = "cuda:0"
    else:
        raise ValueError(f"not a native arm: {arm}")

    _sync(context.torch, "cuda:0", "cuda:1")
    wall_started = time.perf_counter()
    prefix, boundary, _prompt_ids, raw_phases = _source_prefix(
        loaded.model,
        loaded.processor,
        audio=context.audio,
        sampling_rate=context.sampling_rate,
        text=context.text,
        torch=context.torch,
        device=device,
    )
    state, boundary_ms = _timed(
        context.torch, (device,), lambda: backend.advance(prefix, boundary)
    )
    _sync(context.torch, "cuda:0", "cuda:1")
    ttft_ms = (time.perf_counter() - wall_started) * 1000.0
    generation, decode_ms = _timed(
        context.torch,
        (device,),
        lambda: run_native_greedy(target=backend, state=state, max_new_tokens=tokens),
    )
    _sync(context.torch, "cuda:0", "cuda:1")
    total_ms = (time.perf_counter() - wall_started) * 1000.0
    phases = _phase_names(raw_phases, arm)
    phases[f"{arm}_boundary_decode"] = boundary_ms
    return _finish_trial(
        arm=arm,
        tokens=tokens,
        repetition=repetition,
        arm_order_position=arm_order_position,
        phases=phases,
        ttft_ms=ttft_ms,
        decode_ms=decode_ms,
        total_ms=total_ms,
        generation=generation,
        tokenizer=loaded.processor.tokenizer,
        prefix_length=prefix.length,
        boundary=boundary,
        torch=context.torch,
    )


def _apply_residual(context: RuntimeContext, mapped: Any, transferred: Any, positions: Any) -> Any:
    if context.residual is None:
        return mapped
    from .residual_rollout import _residual_feature_cache, apply_residual

    feature_cache = None
    if context.residual_feature_mode == "mapper_source_base":
        feature_cache = _residual_feature_cache(
            mapped,
            source_cache=transferred,
            target_cache=None,
            positions=positions,
            base_mode="ridge",
            feature_mode="mapper_source_base",
            source_rope=context.source_rope,
            target_rope=context.target_rope,
            artifact=context.mapper,
        )
    elif context.residual_feature_mode != "base":
        raise ValueError(
            f"unsupported residual feature mode: {context.residual_feature_mode!r}"
        )
    with context.torch.inference_mode():
        return apply_residual(
            mapped,
            context.residual,
            positions=positions,
            source_rope=context.target_rope,
            target_rope=context.target_rope,
            feature_cache=feature_cache,
        )


def _transfer_trial(
    context: RuntimeContext,
    *,
    tokens: int,
    repetition: int,
    arm_order_position: int,
) -> Trial:
    torch = context.torch
    _sync(torch, "cuda:0", "cuda:1")
    wall_started = time.perf_counter()
    prefix, boundary, _prompt_ids, raw_phases = _source_prefix(
        context.source.model,
        context.source.processor,
        audio=context.audio,
        sampling_rate=context.sampling_rate,
        text=context.text,
        torch=torch,
        device="cuda:0",
    )
    transferred, transfer_ms = _timed(
        torch,
        ("cuda:0", "cuda:1"),
        lambda: selected_cache_to_device(
            prefix.cache,
            context.selected_layers,
            device="cuda:1",
            dtype=torch.bfloat16,
        ),
    )
    payload_bytes = sum(
        int(tensor.numel() * tensor.element_size())
        for index in context.selected_layers
        for tensor in (transferred[index].keys, transferred[index].values)
    )
    positions = torch.arange(prefix.length, device="cuda:1", dtype=torch.long)
    mapped, mapping_ms = _timed(
        torch,
        ("cuda:1",),
        lambda: context.packed_mapper.map(
            transferred,
            positions=positions,
            source_rope=context.source_rope,
            target_rope=context.target_rope,
        ),
    )
    residual_ms = None
    if context.residual is not None:
        mapped, residual_ms = _timed(
            torch,
            ("cuda:1",),
            lambda: _apply_residual(context, mapped, transferred, positions),
        )
    mapped_cache, materialize_ms = _timed(
        torch,
        ("cuda:1",),
        lambda: create_dynamic_cache(
            tuple((layer.keys, layer.values) for layer in mapped)
        ),
    )
    placeholder = DecodeState(mapped_cache, boundary, prefix.length)
    state, boundary_ms = _timed(
        torch,
        ("cuda:1",),
        lambda: context.target_backend.advance(placeholder, boundary),
    )
    _sync(torch, "cuda:0", "cuda:1")
    ttft_ms = (time.perf_counter() - wall_started) * 1000.0
    generation, decode_ms = _timed(
        torch,
        ("cuda:1",),
        lambda: run_native_greedy(
            target=context.target_backend, state=state, max_new_tokens=tokens
        ),
    )
    _sync(torch, "cuda:0", "cuda:1")
    total_ms = (time.perf_counter() - wall_started) * 1000.0
    phases = _phase_names(raw_phases, "source")
    phases.update(
        {
            "selected_cache_cross_device_transfer": transfer_ms,
            "packed_centered_mapping": mapping_ms,
            "target_cache_materialization": materialize_ms,
            "target_boundary_decode": boundary_ms,
        }
    )
    if residual_ms is not None:
        phases["learned_residual_correction"] = residual_ms
    # Keep source tensors alive through the synchronized decode, then release references.
    _ = transferred, mapped
    return _finish_trial(
        arm="transfer",
        tokens=tokens,
        repetition=repetition,
        arm_order_position=arm_order_position,
        phases=phases,
        ttft_ms=ttft_ms,
        decode_ms=decode_ms,
        total_ms=total_ms,
        generation=generation,
        tokenizer=context.target.processor.tokenizer,
        prefix_length=prefix.length,
        boundary=boundary,
        torch=torch,
        cross_device_payload_bytes=payload_bytes,
    )


def _run_trial(
    context: RuntimeContext,
    *,
    arm: str,
    tokens: int,
    repetition: int,
    arm_order_position: int,
) -> Trial:
    if arm == "transfer":
        return _transfer_trial(
            context,
            tokens=tokens,
            repetition=repetition,
            arm_order_position=arm_order_position,
        )
    return _native_trial(
        context,
        arm=arm,
        tokens=tokens,
        repetition=repetition,
        arm_order_position=arm_order_position,
    )


def summarize_trials(trials: Sequence[Trial]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for tokens in TOKEN_LENGTHS:
        for arm in ARMS:
            selected = [
                trial
                for trial in trials
                if trial.generated_tokens == tokens and trial.arm == arm
            ]
            if not selected:
                continue
            key = f"{arm}/{tokens}"
            summary[key] = {
                "arm": arm,
                "generated_tokens": tokens,
                "trial_count": len(selected),
                "median_ttft_ms": statistics.median(t.ttft_ms for t in selected),
                "median_post_ttft_decode_ms": statistics.median(
                    t.post_ttft_decode_ms for t in selected
                ),
                "median_total_ms": statistics.median(t.total_ms for t in selected),
                "median_post_ttft_tokens_per_second": statistics.median(
                    t.post_ttft_tokens_per_second for t in selected
                ),
                "median_response_tokens_per_second": statistics.median(
                    t.response_tokens_per_second for t in selected
                ),
                "median_cross_device_payload_bytes": statistics.median(
                    t.cross_device_payload_bytes for t in selected
                ),
                "first_token_stable": len({t.token_ids[0] for t in selected}) == 1,
            }
    return summary


def progress(percent: int, message: str) -> None:
    print(
        "JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}),
        flush=True,
    )


def validate_mapper_file_hash(
    path: Path, profile: str, expected_sha256: str | None = None
) -> str:
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("mapper file does not match the locked candidate hash")
    if profile == "8b-to-1b" and digest != ULTRAVOX_8B_TO_1B_MAPPER_SHA256:
        raise ValueError("8b-to-1b mapper file does not match the frozen candidate hash")
    return digest


def validate_residual_file_hash(path: Path, expected_sha256: str) -> str:
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError("residual checkpoint does not match the locked candidate hash")
    return digest


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite raw artifact: {args.output}")
    if not args.mapper.is_file():
        raise FileNotFoundError(f"mapper artifact not found: {args.mapper}")
    profile = PROFILES[args.profile]
    mapper_file_sha256 = validate_mapper_file_hash(
        args.mapper, args.profile, args.mapper_sha256
    )
    residual_file_sha256 = None
    if args.residual is not None:
        if not args.residual.is_file():
            raise FileNotFoundError(
                f"residual checkpoint not found: {args.residual}"
            )
        residual_file_sha256 = validate_residual_file_hash(
            args.residual, args.residual_sha256
        )

    mapper_started = time.perf_counter()
    mapper = load_mapper_artifact(args.mapper, device="cpu")
    selected = validate_mapper(mapper, profile)
    mapper_digest = mapper.digest()
    mapper_artifact_load_ms = (time.perf_counter() - mapper_started) * 1000.0
    residual = None
    residual_metadata = None
    residual_artifact_load_ms = None
    if args.residual is not None:
        residual_started = time.perf_counter()
        residual, residual_metadata = load_validated_residual(
            args.residual,
            torch=torch,
            profile=profile,
            mapper=mapper,
            mapper_digest=mapper_digest,
        )
        residual_artifact_load_ms = (time.perf_counter() - residual_started) * 1000.0

    # Candidate identity and compatibility are now fully checked. Only after that
    # may hardware, model loading, or the latency input be touched.
    inventory = validate_gpu_contract(torch)
    progress(2, "validated locked candidate and exclusive physical H100 GPUs 0 and 1")
    packed, mapper_pack_ms = _timed(
        torch,
        ("cuda:1",),
        lambda: pack_profile_mapper(mapper, profile, torch=torch),
    )
    residual_gpu_load_ms = None
    if residual is not None:
        residual, residual_gpu_load_ms = _timed(
            torch,
            ("cuda:1",),
            lambda: residual.to(device="cuda:1", dtype=torch.bfloat16),
        )

    audio, sampling_rate, reference, sample = _load_audio(args)

    source_spec = profile.source_spec()
    target_spec = profile.target_spec()
    assert_exclusive_gpus(inventory)
    _sync(torch, "cuda:0", "cuda:1")
    source_load_started = time.perf_counter()
    source = _load_wrapper(
        source_spec,
        torch=torch,
        source_quantization=profile.source_quantization,
        args=args,
    )
    _sync(torch, "cuda:0", "cuda:1")
    source_model_load_ms = (time.perf_counter() - source_load_started) * 1000.0
    progress(8, f"loaded pinned {profile.name} source model")

    assert_exclusive_gpus(inventory)
    _sync(torch, "cuda:0", "cuda:1")
    target_load_started = time.perf_counter()
    target = _load_wrapper(
        target_spec, torch=torch, source_quantization=None, args=args
    )
    _sync(torch, "cuda:0", "cuda:1")
    target_model_load_ms = (time.perf_counter() - target_load_started) * 1000.0
    progress(14, f"loaded pinned {profile.name} target model")

    _validate_decoder_geometry(
        source,
        layers=profile.source_layers,
        expected_head_dim=profile.source_head_dim,
        label="source",
    )
    _validate_decoder_geometry(
        target,
        layers=profile.target_layers,
        expected_head_dim=profile.target_head_dim,
        label="target",
    )
    assert_tokenizer_identity(source.processor.tokenizer, target.processor.tokenizer)
    text = args.text or _default_prompt(source.processor.tokenizer)
    context = RuntimeContext(
        source=source,
        target=target,
        source_backend=HfGreedyBackend(
            source.model.language_model, torch=torch, device="cuda:0"
        ),
        target_backend=HfGreedyBackend(
            target.model.language_model, torch=torch, device="cuda:1"
        ),
        packed_mapper=packed,
        mapper=mapper,
        selected_layers=selected,
        residual=residual,
        residual_feature_mode=(
            residual_metadata["feature_mode"] if residual_metadata is not None else None
        ),
        source_rope=RotaryModuleAdapter(
            source.model.language_model.model.rotary_emb,
            torch=torch,
            device="cuda:1",
        ),
        target_rope=QwenRotaryAdapter(target.model.language_model),
        audio=audio,
        sampling_rate=sampling_rate,
        text=text,
        torch=torch,
    )

    warmup_trials: list[Trial] = []
    trials: list[Trial] = []
    total_requests = len(TOKEN_LENGTHS) * len(ARMS) * (args.warmups + args.repetitions)
    completed = 0
    for tokens in TOKEN_LENGTHS:
        for warmup in range(args.warmups):
            for position, arm in enumerate(_rotated_arms(warmup)):
                assert_exclusive_gpus(inventory)
                warmup_trials.append(
                    _run_trial(
                        context,
                        arm=arm,
                        tokens=tokens,
                        repetition=warmup,
                        arm_order_position=position,
                    )
                )
                completed += 1
                progress(
                    14 + int(84 * completed / total_requests),
                    f"warmup {arm} length={tokens} {warmup + 1}/{args.warmups}",
                )
        for repetition in range(args.repetitions):
            for position, arm in enumerate(_rotated_arms(repetition)):
                assert_exclusive_gpus(inventory)
                trials.append(
                    _run_trial(
                        context,
                        arm=arm,
                        tokens=tokens,
                        repetition=repetition,
                        arm_order_position=position,
                    )
                )
                completed += 1
                progress(
                    14 + int(84 * completed / total_requests),
                    f"trial {arm} length={tokens} {repetition + 1}/{args.repetitions}",
                )

    expected_trials = len(TOKEN_LENGTHS) * len(ARMS) * args.repetitions
    expected_warmups = len(TOKEN_LENGTHS) * len(ARMS) * args.warmups
    summary = summarize_trials(trials)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "sample": sample,
        "reference": reference,
        "contract": {
            "profile": profile.name,
            "arms": list(ARMS),
            "generated_token_lengths": list(TOKEN_LENGTHS),
            "warmups_per_arm_and_length": args.warmups,
            "repetitions_per_arm_and_length": args.repetitions,
            "model_loading_excluded_from_request_timings": True,
            "audio_file_io_excluded_from_request_timings": True,
            "audio_processing_included_in_ttft": True,
            "fresh_audio_prefill_per_request": True,
            "forced_greedy_output": True,
            "transfer_residual_enabled": residual is not None,
            "residual_compute_included_in_transfer_timing": residual is not None,
            "transport": "in-memory selected-layer cuda:0-to-cuda:1 copy",
            "network_transport_measured": False,
            "source_precision": (
                "bitsandbytes-nf4-double-quant-bf16-compute"
                if profile.source_quantization == "nf4"
                else "bfloat16"
            ),
            "target_precision": "bfloat16",
            "source_device": "cuda:0",
            "target_device": "cuda:1",
            "synchronization": "both visible CUDA devices before and after total request timing; active devices around every phase",
            "arm_order": "cyclically rotated by repetition within each token length",
            "legacy_heldout_indices": [384, 454],
            "legacy_heldout_explicitly_unlocked": bool(args.allow_final_split),
        },
        "pins": {
            "source": asdict(source_spec),
            "target": asdict(target_spec),
            "mapper_path": str(args.mapper),
            "mapper_file_sha256": mapper_file_sha256,
            "mapper_digest": mapper_digest,
            "selected_source_layers": list(selected),
            "residual_path": str(args.residual) if args.residual is not None else None,
            "residual_file_sha256": residual_file_sha256,
            "residual_metadata": residual_metadata,
        },
        "load_timings_ms": {
            "mapper_artifact_cpu_load": mapper_artifact_load_ms,
            "mapper_gpu_pack": mapper_pack_ms,
            "residual_artifact_cpu_load": residual_artifact_load_ms,
            "residual_gpu_load": residual_gpu_load_ms,
            "source_model_and_processor_load": source_model_load_ms,
            "target_model_and_processor_load": target_model_load_ms,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_inventory_before_load": inventory,
        },
        "warmup_trials": [asdict(trial) for trial in warmup_trials],
        "trials": [asdict(trial) for trial in trials],
        "summary": summary,
        "integrity": {
            "expected_warmup_trial_count": expected_warmups,
            "actual_warmup_trial_count": len(warmup_trials),
            "expected_measured_trial_count": expected_trials,
            "actual_measured_trial_count": len(trials),
            "all_forced_token_counts_exact": all(
                len(trial.token_ids) == trial.generated_tokens
                for trial in (*warmup_trials, *trials)
            ),
            "all_summary_cells_present": len(summary) == len(TOKEN_LENGTHS) * len(ARMS),
        },
    }
    if len(trials) != expected_trials or len(warmup_trials) != expected_warmups:
        raise AssertionError("latency matrix is incomplete")
    write_artifact_json(args.output, payload)
    progress(100, f"wrote raw three-arm latency artifact to {args.output}")
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
