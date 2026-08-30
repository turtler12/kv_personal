from __future__ import annotations

import io
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from router.research.real_kv_transfer import (
    CaptureSpec,
    LoadedRuntime,
    SOURCE_CHECKPOINT,
    TARGET_CHECKPOINT,
    audio_prefill,
    convert_to_target_cache,
    greedy_rollout,
    language_model_rotary_adapter,
    load_cache_safetensors,
    load_mapper_artifact,
    load_ultravox_checkpoint,
    normalise_cache_layers,
    shard_cache_safetensors,
    strip_rope_from_cache,
    verify_checksum_manifest,
    write_artifact_json,
    write_checksum_manifest,
)

T = TypeVar("T")
ROOT = Path.home() / "ultravox_campaign/end-to-end-ttft"
CACHE_DIR = ROOT / "source-cache"
SOURCE_RESULT = ROOT / "source-timings.json"
CHECKSUMS = ROOT / "transport-checksums.json"
OUTPUT = ROOT / "end-to-end-ttft.json"
DATA_PATH = Path.home() / "ultravox_campaign/data/openbookqa/test-00000-of-00001.parquet"
SOURCE_WRAPPER = Path.home() / "ultravox_campaign/patched-70b"
TARGET_WRAPPER = Path.home() / "ultravox_campaign/patched-8b"
MAPPER_PATH = (
    Path.home()
    / "ultravox_campaign/ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.safetensors"
)
SAMPLE_INDEX = int(os.environ.get("SAMPLE_INDEX", "386"))
REPEATS = int(os.environ.get("REPEATS", "5"))
WARMUPS = int(os.environ.get("WARMUPS", "1"))
PHASE = os.environ.get("PHASE", "")
EXPECTED_MAPPER_DIGEST = "d719e8874bb4f7b9be8660b8c383ca9a80b4b508ade72a31392e88ceabe5b7d6"


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def synchronize() -> None:
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def timed(call: Callable[[], T]) -> tuple[T, float]:
    synchronize()
    started = time.perf_counter()
    result = call()
    synchronize()
    return result, time.perf_counter() - started


def sample() -> tuple[np.ndarray, int]:
    row = pq.read_table(DATA_PATH).slice(SAMPLE_INDEX, 1).to_pylist()[0]
    audio, sampling_rate = sf.read(
        io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False
    )
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    return audio, sampling_rate


def prompt(processor: Any) -> str:
    turns = [
        {
            "role": "system",
            "content": "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D.",
        },
        {"role": "user", "content": "<|audio|>"},
    ]
    return processor.tokenizer.apply_chat_template(
        turns, add_generation_prompt=True, tokenize=False
    )


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def run_source() -> None:
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    ROOT.mkdir(parents=True, exist_ok=True)
    progress(5, "loading pinned Ultravox 70B")
    loaded = load_ultravox_checkpoint(
        "source",
        SOURCE_CHECKPOINT,
        SOURCE_WRAPPER,
        local_patched_wrapper=SOURCE_WRAPPER,
        backbone_path=SOURCE_WRAPPER,
        device_map="balanced",
        max_memory={0: "78GiB", 1: "78GiB", "cpu": "400GiB"},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    runtime = LoadedRuntime(loaded.model, None, loaded.processor)
    audio, sampling_rate = sample()
    text = prompt(loaded.processor)
    for _ in range(WARMUPS):
        warmup = audio_prefill(runtime, audio=audio, text=text, sampling_rate=sampling_rate)
        del warmup
    prefill_seconds: list[float] = []
    strip_seconds: list[float] = []
    last_content = None
    last_prefill = None
    progress(35, "measuring 70B audio prefill and cache canonicalization")
    for repeat in range(REPEATS):
        prefill, elapsed = timed(
            lambda: audio_prefill(runtime, audio=audio, text=text, sampling_rate=sampling_rate)
        )
        prefill_seconds.append(elapsed)
        positions = torch.arange(
            prefill.prefix_length, device=prefill.boundary_token_id.device, dtype=torch.long
        )
        content, elapsed = timed(
            lambda: strip_rope_from_cache(
                normalise_cache_layers(prefill.cache),
                positions=positions,
                rope=language_model_rotary_adapter(loaded.model),
            )
        )
        strip_seconds.append(elapsed)
        last_content = content
        last_prefill = prefill
        progress(35 + int(35 * (repeat + 1) / REPEATS), f"source timing {repeat + 1}/{REPEATS}")
    assert last_content is not None and last_prefill is not None
    progress(75, "measuring serialized transport boundary")
    manifest, serialize_seconds = timed(
        lambda: shard_cache_safetensors(
            last_content,
            output_dir=CACHE_DIR,
            spec=CaptureSpec(
                model_id=SOURCE_CHECKPOINT.model_id,
                revision=SOURCE_CHECKPOINT.revision,
                sample_ids=(str(SAMPLE_INDEX),),
                stride=1,
                dtype="bfloat16",
                post_rope=True,
                rope_stripped=True,
            ),
            metadata={"prefix_length": str(last_prefill.prefix_length)},
            tensors_per_shard=16,
        )
    )
    write_checksum_manifest(
        base_dir=ROOT,
        paths=[CACHE_DIR / shard for shard in manifest.shards],
        manifest_path=CHECKSUMS,
    )
    payload_bytes = sum((CACHE_DIR / shard).stat().st_size for shard in manifest.shards)
    result = {
        "phase": "source",
        "sample_index": SAMPLE_INDEX,
        "repeats": REPEATS,
        "warmups": WARMUPS,
        "prefix_length": last_prefill.prefix_length,
        "boundary_token_id": int(last_prefill.boundary_token_id.item()),
        "source_audio_prefill_seconds": prefill_seconds,
        "source_cache_canonicalization_seconds": strip_seconds,
        "source_audio_prefill_median_seconds": median(prefill_seconds),
        "source_cache_canonicalization_median_seconds": median(strip_seconds),
        "serialization_seconds": serialize_seconds,
        "serialized_payload_bytes": payload_bytes,
        "transport_shards": len(manifest.shards),
    }
    write_artifact_json(SOURCE_RESULT, result)
    print("JCODE_CHECKPOINT " + json.dumps(result), flush=True)


def one_token(model: Any, prefill: Any) -> tuple[int, ...]:
    return greedy_rollout(
        model.language_model,
        prefill.boundary_token_id,
        prefill.cache,
        prefill.prefix_length,
        max_new_tokens=1,
        eos_token_id=None,
    ).token_ids


def run_target() -> None:
    source = json.loads(SOURCE_RESULT.read_text())
    progress(5, "loading pinned Ultravox 8B")
    loaded = load_ultravox_checkpoint(
        "target",
        TARGET_CHECKPOINT,
        TARGET_WRAPPER,
        local_patched_wrapper=TARGET_WRAPPER,
        backbone_path=TARGET_WRAPPER,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    mapper = load_mapper_artifact(MAPPER_PATH, device="cpu")
    if mapper.digest() != EXPECTED_MAPPER_DIGEST:
        raise AssertionError("selected mapper identity changed")
    runtime = LoadedRuntime(loaded.model, None, loaded.processor)
    audio, sampling_rate = sample()
    text = prompt(loaded.processor)
    for _ in range(WARMUPS):
        warmup = audio_prefill(runtime, audio=audio, text=text, sampling_rate=sampling_rate)
        one_token(loaded.model, warmup)
    native_ttft: list[float] = []
    native_tokens: list[int] = []
    progress(25, "measuring native 8B audio-to-first-token")
    for repeat in range(REPEATS):
        def native_call() -> tuple[int, ...]:
            prefill = audio_prefill(runtime, audio=audio, text=text, sampling_rate=sampling_rate)
            return one_token(loaded.model, prefill)

        tokens, elapsed = timed(native_call)
        native_tokens.append(int(tokens[0]))
        native_ttft.append(elapsed)
        progress(25 + int(25 * (repeat + 1) / REPEATS), f"native timing {repeat + 1}/{REPEATS}")

    receive_seconds: list[float] = []
    map_seconds: list[float] = []
    first_token_seconds: list[float] = []
    transferred_tokens: list[int] = []
    prefix_length = int(source["prefix_length"])
    positions = torch.arange(prefix_length, device="cuda:0", dtype=torch.long)
    boundary = torch.tensor(
        [[int(source["boundary_token_id"])]], device="cuda:0", dtype=torch.long
    )
    progress(55, "measuring receiver, mapping, and transferred first-token stages")
    for repeat in range(REPEATS):
        def receive() -> Any:
            verify_checksum_manifest(CHECKSUMS, base_dir=ROOT)
            return load_cache_safetensors(CACHE_DIR, expected_layers=80, device="cuda:0")

        source_layers, elapsed = timed(receive)
        receive_seconds.append(elapsed)
        target_cache, elapsed = timed(
            lambda: convert_to_target_cache(
                source_layers,
                mapper,
                positions=positions,
                target_rotary_adapter=language_model_rotary_adapter(loaded.model),
            )
        )
        map_seconds.append(elapsed)
        tokens, elapsed = timed(
            lambda: greedy_rollout(
                loaded.model.language_model,
                boundary,
                target_cache,
                prefix_length,
                max_new_tokens=1,
                eos_token_id=None,
            ).token_ids
        )
        first_token_seconds.append(elapsed)
        transferred_tokens.append(int(tokens[0]))
        progress(55 + int(40 * (repeat + 1) / REPEATS), f"transfer timing {repeat + 1}/{REPEATS}")

    component_medians = {
        "source_audio_prefill": source["source_audio_prefill_median_seconds"],
        "source_cache_canonicalization": source[
            "source_cache_canonicalization_median_seconds"
        ],
        "serialization": source["serialization_seconds"],
        "receiver_verify_and_load": median(receive_seconds),
        "mapping": median(map_seconds),
        "transferred_first_token": median(first_token_seconds),
    }
    transfer_ttft = sum(component_medians.values())
    native_median = median(native_ttft)
    result = {
        "metric": "warm-model audio input to first generated token",
        "scope": "sequential two-process pipeline; model loading excluded",
        "transport": "local safetensors disk serialization proxy; network time not measured",
        "sample_index": SAMPLE_INDEX,
        "prefix_length": prefix_length,
        "repeats": REPEATS,
        "warmups": WARMUPS,
        "native_8b_ttft_seconds": native_ttft,
        "native_8b_median_ttft_seconds": native_median,
        "transferred_component_median_seconds": component_medians,
        "transferred_optimistic_median_sum_ttft_seconds": transfer_ttft,
        "transferred_over_native_ttft_ratio": transfer_ttft / native_median,
        "native_first_token_ids": native_tokens,
        "transferred_first_token_ids": transferred_tokens,
        "serialized_payload_bytes": source["serialized_payload_bytes"],
        "mapper_digest": mapper.digest(),
        "acceptance": {
            "timed_all_local_pipeline_components": True,
            "native_and_transferred_first_tokens_stable": (
                len(set(native_tokens)) == 1 and len(set(transferred_tokens)) == 1
            ),
            "network_transport_measured": False,
            "transferred_end_to_end_faster_than_native_8b": transfer_ttft < native_median,
        },
    }
    write_artifact_json(OUTPUT, result)
    print("JCODE_CHECKPOINT " + json.dumps(result), flush=True)


if PHASE == "source":
    run_source()
elif PHASE == "target":
    run_target()
else:
    raise SystemExit("set PHASE=source or PHASE=target")
