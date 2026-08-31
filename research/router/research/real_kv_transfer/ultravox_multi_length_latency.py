# pyright: reportMissingImports=false
"""Acceptance-aligned two-H100 Ultravox multi-length latency benchmark.

The runner measures three real public paths under one co-resident model load:
small-model native audio generation, source-to-target KV transfer, and large-model
native audio generation. Every request includes a fresh audio prefill and forced
greedy generation. Model and mapper loading are timed separately and excluded
from request latency.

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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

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
    target_head_dim: int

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
        target_head_dim=128,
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
        target_head_dim=64,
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
    selected_layers: tuple[int, ...]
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
    if len(mapper.layer_maps) != profile.target_layers:
        raise ValueError(
            f"mapper must produce {profile.target_layers} target layers, "
            f"got {len(mapper.layer_maps)}"
        )
    if mapper.source_kv_heads != 8 or mapper.head_dim != profile.source_head_dim:
        raise ValueError("mapper source KV geometry does not match the profile")
    selected = tuple(
        sorted({index for layer in mapper.layer_maps for index in layer.source_layers})
    )
    if not selected or selected[0] < 0 or selected[-1] >= profile.source_layers:
        raise ValueError(
            "mapper selected source layers are outside the profile geometry"
        )
    return selected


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


def validate_mapper_file_hash(path: Path, profile: str) -> str:
    digest = sha256_file(path)
    if profile == "8b-to-1b" and digest != ULTRAVOX_8B_TO_1B_MAPPER_SHA256:
        raise ValueError("8b-to-1b mapper file does not match the frozen candidate hash")
    return digest


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite raw artifact: {args.output}")
    if not args.mapper.is_file():
        raise FileNotFoundError(f"mapper artifact not found: {args.mapper}")
    mapper_file_sha256 = validate_mapper_file_hash(args.mapper, args.profile)
    inventory = validate_gpu_contract(torch)
    profile = PROFILES[args.profile]
    audio, sampling_rate, reference, sample = _load_audio(args)
    progress(2, "validated exclusive physical H100 GPUs 0 and 1")

    mapper_started = time.perf_counter()
    mapper = load_mapper_artifact(args.mapper, device="cpu")
    selected = validate_mapper(mapper, profile)
    mapper_artifact_load_ms = (time.perf_counter() - mapper_started) * 1000.0
    packed, mapper_pack_ms = _timed(
        torch,
        ("cuda:1",),
        lambda: pack_linear_mapper(mapper, device="cuda:1", dtype=torch.bfloat16),
    )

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
        selected_layers=selected,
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
            "mapper_digest": mapper.digest(),
            "selected_source_layers": list(selected),
        },
        "load_timings_ms": {
            "mapper_artifact_cpu_load": mapper_artifact_load_ms,
            "mapper_gpu_pack": mapper_pack_ms,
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
