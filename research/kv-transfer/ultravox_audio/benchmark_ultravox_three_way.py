from __future__ import annotations

import io
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from router.research.real_kv_transfer import (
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
    verify_checksum_manifest,
    write_artifact_json,
)

T = TypeVar("T")
CAMPAIGN = Path.home() / "ultravox_campaign"
OUTPUT_ROOT = CAMPAIGN / "three-way-benchmark"
DATA_PATH = CAMPAIGN / "data/openbookqa/test-00000-of-00001.parquet"
SOURCE_WRAPPER = CAMPAIGN / "patched-70b"
TARGET_WRAPPER = CAMPAIGN / "patched-8b"
MAPPER_PATH = (
    CAMPAIGN / "ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.safetensors"
)
TRANSFER_ROOT = CAMPAIGN / "end-to-end-ttft"
TRANSFER_CACHE = TRANSFER_ROOT / "source-cache"
TRANSFER_CHECKSUMS = TRANSFER_ROOT / "transport-checksums.json"
TRANSFER_SOURCE_TIMINGS = TRANSFER_ROOT / "source-timings.json"
SAMPLE_INDEX = int(os.environ.get("SAMPLE_INDEX", "386"))
REPEATS = int(os.environ.get("REPEATS", "5"))
WARMUPS = int(os.environ.get("WARMUPS", "1"))
FORCED_TOKENS = int(os.environ.get("FORCED_TOKENS", "128"))
PHASE = os.environ.get("PHASE", "")
EXPECTED_MAPPER_DIGEST = "d719e8874bb4f7b9be8660b8c383ca9a80b4b508ade72a31392e88ceabe5b7d6"


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def synchronize() -> None:
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def timed(call: Callable[[], T]) -> tuple[T, float]:
    synchronize()
    started = time.perf_counter()
    result = call()
    synchronize()
    return result, time.perf_counter() - started


def median(values: list[float]) -> float:
    return float(statistics.median(values))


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


def native_request(
    loaded: Any,
    runtime: LoadedRuntime,
    audio: np.ndarray,
    sampling_rate: int,
    text: str,
    tokens: int,
):
    prefill = audio_prefill(runtime, audio=audio, text=text, sampling_rate=sampling_rate)
    return greedy_rollout(
        loaded.model.language_model,
        prefill.boundary_token_id,
        prefill.cache,
        prefill.prefix_length,
        max_new_tokens=tokens,
        eos_token_id=None,
        synchronize=synchronize,
    )


def summarize_native(
    loaded: Any,
    runtime: LoadedRuntime,
    audio: np.ndarray,
    sampling_rate: int,
    text: str,
    *,
    label: str,
) -> dict[str, Any]:
    for _ in range(WARMUPS):
        native_request(loaded, runtime, audio, sampling_rate, text, 1)
        native_request(loaded, runtime, audio, sampling_rate, text, FORCED_TOKENS)
    ttft: list[float] = []
    first_tokens: list[int] = []
    total: list[float] = []
    decode_tps: list[float] = []
    progress(30, f"measuring {label} TTFT")
    for repeat in range(REPEATS):
        rollout, elapsed = timed(
            lambda: native_request(loaded, runtime, audio, sampling_rate, text, 1)
        )
        ttft.append(elapsed)
        first_tokens.append(int(rollout.token_ids[0]))
        progress(30 + int(20 * (repeat + 1) / REPEATS), f"{label} TTFT {repeat + 1}/{REPEATS}")
    progress(55, f"measuring {label} {FORCED_TOKENS}-token requests")
    for repeat in range(REPEATS):
        rollout, elapsed = timed(
            lambda: native_request(
                loaded, runtime, audio, sampling_rate, text, FORCED_TOKENS
            )
        )
        if len(rollout.token_ids) != FORCED_TOKENS:
            raise AssertionError("forced rollout returned wrong token count")
        total.append(elapsed)
        decode_tps.append(rollout.decode_tokens_per_second)
        progress(55 + int(40 * (repeat + 1) / REPEATS), f"{label} total {repeat + 1}/{REPEATS}")
    return {
        "label": label,
        "sample_index": SAMPLE_INDEX,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "forced_tokens": FORCED_TOKENS,
        "ttft_seconds": ttft,
        "median_ttft_seconds": median(ttft),
        "first_token_ids": first_tokens,
        "first_token_stable": len(set(first_tokens)) == 1,
        "fixed_length_total_seconds": total,
        "median_fixed_length_total_seconds": median(total),
        "decode_tps": decode_tps,
        "median_decode_tps": median(decode_tps),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def run_70b() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    progress(5, "loading pinned sharded Ultravox 70B")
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
    audio, sampling_rate = sample()
    runtime = LoadedRuntime(loaded.model, None, loaded.processor)
    result = summarize_native(
        loaded,
        runtime,
        audio,
        sampling_rate,
        prompt(loaded.processor),
        label="native_70b",
    )
    write_artifact_json(OUTPUT_ROOT / "native-70b.json", result)
    print("JCODE_CHECKPOINT " + json.dumps(result), flush=True)


def transfer_request(
    loaded: Any,
    mapper: Any,
    positions: Any,
    boundary: Any,
    prefix_length: int,
    tokens: int,
):
    verify_checksum_manifest(TRANSFER_CHECKSUMS, base_dir=TRANSFER_ROOT)
    source_layers = load_cache_safetensors(
        TRANSFER_CACHE, expected_layers=80, device="cuda:0"
    )
    target_cache = convert_to_target_cache(
        source_layers,
        mapper,
        positions=positions,
        target_rotary_adapter=language_model_rotary_adapter(loaded.model),
    )
    return greedy_rollout(
        loaded.model.language_model,
        boundary,
        target_cache,
        prefix_length,
        max_new_tokens=tokens,
        eos_token_id=None,
        synchronize=synchronize,
    )


def run_target() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = json.loads(TRANSFER_SOURCE_TIMINGS.read_text())
    source_prep_seconds = (
        float(source["source_audio_prefill_median_seconds"])
        + float(source["source_cache_canonicalization_median_seconds"])
        + float(source["serialization_seconds"])
    )
    progress(5, "loading pinned Ultravox 8B and selected mapper")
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
    audio, sampling_rate = sample()
    runtime = LoadedRuntime(loaded.model, None, loaded.processor)
    text = prompt(loaded.processor)
    native = summarize_native(
        loaded,
        runtime,
        audio,
        sampling_rate,
        text,
        label="native_8b",
    )
    write_artifact_json(OUTPUT_ROOT / "native-8b.json", native)

    prefix_length = int(source["prefix_length"])
    positions = torch.arange(prefix_length, device="cuda:0", dtype=torch.long)
    boundary = torch.tensor(
        [[int(source["boundary_token_id"])]], device="cuda:0", dtype=torch.long
    )
    for _ in range(WARMUPS):
        transfer_request(loaded, mapper, positions, boundary, prefix_length, 1)
        transfer_request(
            loaded, mapper, positions, boundary, prefix_length, FORCED_TOKENS
        )
    target_ttft: list[float] = []
    first_tokens: list[int] = []
    target_total: list[float] = []
    decode_tps: list[float] = []
    progress(30, "measuring transferred receiver-to-first-token")
    for repeat in range(REPEATS):
        rollout, elapsed = timed(
            lambda: transfer_request(
                loaded, mapper, positions, boundary, prefix_length, 1
            )
        )
        target_ttft.append(elapsed)
        first_tokens.append(int(rollout.token_ids[0]))
        progress(30 + int(20 * (repeat + 1) / REPEATS), f"transfer TTFT {repeat + 1}/{REPEATS}")
    progress(55, f"measuring transferred {FORCED_TOKENS}-token requests")
    for repeat in range(REPEATS):
        rollout, elapsed = timed(
            lambda: transfer_request(
                loaded, mapper, positions, boundary, prefix_length, FORCED_TOKENS
            )
        )
        if len(rollout.token_ids) != FORCED_TOKENS:
            raise AssertionError("forced rollout returned wrong token count")
        target_total.append(elapsed)
        decode_tps.append(rollout.decode_tokens_per_second)
        progress(55 + int(40 * (repeat + 1) / REPEATS), f"transfer total {repeat + 1}/{REPEATS}")
    transfer = {
        "label": "transferred_70b_to_8b",
        "sample_index": SAMPLE_INDEX,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "forced_tokens": FORCED_TOKENS,
        "source_prep_component_median_sum_seconds": source_prep_seconds,
        "target_receiver_map_decode_one_token_seconds": target_ttft,
        "median_target_receiver_map_decode_one_token_seconds": median(target_ttft),
        "end_to_end_ttft_seconds": [source_prep_seconds + value for value in target_ttft],
        "median_end_to_end_ttft_seconds": source_prep_seconds + median(target_ttft),
        "first_token_ids": first_tokens,
        "first_token_stable": len(set(first_tokens)) == 1,
        "target_receiver_map_decode_fixed_length_seconds": target_total,
        "end_to_end_fixed_length_total_seconds": [
            source_prep_seconds + value for value in target_total
        ],
        "median_end_to_end_fixed_length_total_seconds": source_prep_seconds
        + median(target_total),
        "decode_tps": decode_tps,
        "median_decode_tps": median(decode_tps),
        "transport": "local safetensors disk proxy; network time not measured",
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    write_artifact_json(OUTPUT_ROOT / "transferred-70b-to-8b.json", transfer)
    print(
        "JCODE_CHECKPOINT " + json.dumps({"native_8b": native, "transfer": transfer}),
        flush=True,
    )


if PHASE == "70b":
    run_70b()
elif PHASE == "target":
    run_target()
else:
    raise SystemExit("set PHASE=70b or PHASE=target")
