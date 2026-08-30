from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from router.research.real_kv_transfer import (
    CaptureSpec,
    LoadedRuntime,
    SOURCE_CHECKPOINT,
    TARGET_CHECKPOINT,
    __version__,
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

ROOT = Path.home() / "ultravox_campaign/public-acceptance/sample-386"
CACHE_DIR = ROOT / "source-cache"
SOURCE_METADATA = ROOT / "source.json"
CHECKSUMS = ROOT / "transport-checksums.json"
OUTPUT = ROOT / "acceptance.json"
DATA_PATH = Path.home() / "ultravox_campaign/data/openbookqa/test-00000-of-00001.parquet"
SOURCE_WRAPPER = Path.home() / "ultravox_campaign/patched-70b"
TARGET_WRAPPER = Path.home() / "ultravox_campaign/patched-8b"
MAPPER_PATH = (
    Path.home()
    / "ultravox_campaign/ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.safetensors"
)
SAMPLE_INDEX = 386
EXPECTED_REFERENCE = "C"
EXPECTED_SOURCE = "C"
EXPECTED_NATIVE = "B"
EXPECTED_TRANSFERRED = "C"
EXPECTED_MAPPER_DIGEST = "d719e8874bb4f7b9be8660b8c383ca9a80b4b508ade72a31392e88ceabe5b7d6"
PHASE = os.environ.get("PHASE", "")


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def sample() -> tuple[np.ndarray, int, str, str]:
    row = pq.read_table(DATA_PATH).slice(SAMPLE_INDEX, 1).to_pylist()[0]
    audio, sampling_rate = sf.read(
        io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False
    )
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    reference = row["reference"].strip().upper()
    transcript = row["prompt"]
    if reference != EXPECTED_REFERENCE:
        raise AssertionError(f"sample reference changed: {reference}")
    return audio, sampling_rate, reference, transcript


def prompt(processor) -> str:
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


def choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def decode(model, tokenizer, prefill) -> tuple[str, str | None, tuple[int, ...]]:
    result = greedy_rollout(
        model.language_model,
        prefill.boundary_token_id,
        prefill.cache,
        prefill.prefix_length,
        max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    return text, choice(text), result.token_ids


def run_source() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    progress(5, "loading pinned sharded Ultravox 70B through the public loader")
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
    audio, sampling_rate, reference, transcript = sample()
    runtime = LoadedRuntime(loaded.model, None, loaded.processor)
    text = prompt(loaded.processor)
    progress(55, "running real audio prefill through the public API")
    prefill = audio_prefill(
        runtime, audio=audio, text=text, sampling_rate=sampling_rate
    )
    positions = torch.arange(
        prefill.prefix_length,
        device=prefill.boundary_token_id.device,
        dtype=torch.long,
    )
    content_cache = strip_rope_from_cache(
        normalise_cache_layers(prefill.cache),
        positions=positions,
        rope=language_model_rotary_adapter(loaded.model),
    )
    progress(70, "serializing the 80-layer cache transport boundary")
    manifest = shard_cache_safetensors(
        content_cache,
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
        metadata={"prefix_length": str(prefill.prefix_length)},
        tensors_per_shard=16,
    )
    # Use a fresh cache because autoregressive decoding mutates DynamicCache.
    source_generation = audio_prefill(
        runtime, audio=audio, text=text, sampling_rate=sampling_rate
    )
    source_text, source_choice, source_tokens = decode(
        loaded.model, loaded.processor.tokenizer, source_generation
    )
    metadata = {
        "package_version": __version__,
        "sample_index": SAMPLE_INDEX,
        "reference": reference,
        "transcript": transcript,
        "prefix_length": prefill.prefix_length,
        "boundary_token_id": int(prefill.boundary_token_id.item()),
        "source_output": source_text,
        "source_choice": source_choice,
        "source_token_ids": source_tokens,
        "source_cache_layers": len(content_cache),
        "transport_shards": manifest.shards,
        "transport_tensor_count": manifest.tensor_count,
    }
    write_artifact_json(SOURCE_METADATA, metadata)
    transport_files = [CACHE_DIR / shard for shard in manifest.shards]
    transport_files.append(SOURCE_METADATA)
    write_checksum_manifest(
        base_dir=ROOT,
        paths=transport_files,
        manifest_path=CHECKSUMS,
    )
    verify_checksum_manifest(CHECKSUMS, base_dir=ROOT)
    if source_choice != EXPECTED_SOURCE or len(content_cache) != 80:
        raise AssertionError(
            f"source acceptance failed: output={source_text!r}, layers={len(content_cache)}"
        )
    print(
        "JCODE_CHECKPOINT "
        + json.dumps(
            {
                "message": "public source/audio/transport phase passed",
                "source_choice": source_choice,
                "transport_shards": len(manifest.shards),
            }
        ),
        flush=True,
    )


def run_target() -> None:
    progress(5, "verifying and loading the serialized cache transport boundary")
    verified = verify_checksum_manifest(CHECKSUMS, base_dir=ROOT)
    metadata = json.loads(SOURCE_METADATA.read_text())
    source_layers = load_cache_safetensors(
        CACHE_DIR, expected_layers=80, device="cuda:0"
    )
    mapper = load_mapper_artifact(MAPPER_PATH, device="cpu")
    if mapper.digest() != EXPECTED_MAPPER_DIGEST:
        raise AssertionError("selected mapper identity changed")
    progress(25, "loading pinned Ultravox 8B through the public loader")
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
    audio, sampling_rate, reference, _transcript = sample()
    runtime = LoadedRuntime(loaded.model, None, loaded.processor)
    text = prompt(loaded.processor)
    progress(50, "running native 8B audio path through the public API")
    native_prefill = audio_prefill(
        runtime, audio=audio, text=text, sampling_rate=sampling_rate
    )
    native_text, native_choice, native_tokens = decode(
        loaded.model, loaded.processor.tokenizer, native_prefill
    )
    prefix_length = int(metadata["prefix_length"])
    if native_prefill.prefix_length != prefix_length:
        raise AssertionError("source and target public preprocessors disagree on positions")
    positions = torch.arange(prefix_length, device="cuda:0", dtype=torch.long)
    progress(70, "mapping and reinjecting the transported cache through public APIs")
    target_cache = convert_to_target_cache(
        source_layers,
        mapper,
        positions=positions,
        target_rotary_adapter=language_model_rotary_adapter(loaded.model),
    )
    boundary = torch.tensor(
        [[int(metadata["boundary_token_id"])]], device="cuda:0", dtype=torch.long
    )
    transferred = greedy_rollout(
        loaded.model.language_model,
        boundary,
        target_cache,
        prefix_length,
        max_new_tokens=16,
        eos_token_id=loaded.processor.tokenizer.eos_token_id,
    )
    transferred_text = loaded.processor.tokenizer.decode(
        transferred.token_ids, skip_special_tokens=True
    ).strip()
    transferred_choice = choice(transferred_text)
    acceptance = {
        "status": "passed",
        "package_version": __version__,
        "sample_index": SAMPLE_INDEX,
        "reference": reference,
        "source_70b": {
            "output": metadata["source_output"],
            "choice": metadata["source_choice"],
            "correct": metadata["source_choice"] == reference,
        },
        "native_8b": {
            "output": native_text,
            "choice": native_choice,
            "token_ids": native_tokens,
            "correct": native_choice == reference,
        },
        "transferred_70b_to_8b": {
            "output": transferred_text,
            "choice": transferred_choice,
            "token_ids": transferred.token_ids,
            "correct": transferred_choice == reference,
        },
        "prefix_length": prefix_length,
        "source_cache_layers": len(source_layers),
        "target_cache_layers": len(normalise_cache_layers(target_cache)),
        "transport_entries_verified": len(verified.entries),
        "mapper_digest": mapper.digest(),
        "acceptance": {
            "real_audio_processed_by_source": True,
            "cache_serialized_and_integrity_verified": True,
            "real_audio_processed_by_native_target": True,
            "transferred_output_better_than_native_on_preregistered_gain": (
                transferred_choice == reference and native_choice != reference
            ),
        },
    }
    if (
        metadata["source_choice"] != EXPECTED_SOURCE
        or native_choice != EXPECTED_NATIVE
        or transferred_choice != EXPECTED_TRANSFERRED
        or not all(acceptance["acceptance"].values())
        or acceptance["target_cache_layers"] != 32
    ):
        acceptance["status"] = "failed"
        write_artifact_json(OUTPUT, acceptance)
        raise AssertionError(f"public workflow acceptance failed: {acceptance}")
    write_artifact_json(OUTPUT, acceptance)
    print(
        "JCODE_CHECKPOINT "
        + json.dumps(
            {
                "message": "public real-audio KV-transfer acceptance passed",
                "native": native_choice,
                "transferred": transferred_choice,
                "reference": reference,
            }
        ),
        flush=True,
    )


if PHASE == "source":
    run_source()
elif PHASE == "target":
    run_target()
else:
    raise SystemExit("set PHASE=source or PHASE=target")
