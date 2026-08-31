# pyright: reportMissingImports=false
"""Pinned two-H100 native Ultravox 27B quality and latency benchmark.

This script intentionally has a closed, non-configurable experimental contract. It
runs only when physical H100 GPUs 0 and 1 are exclusively available. It never
replaces an existing result and retains every individual quality and timing trial.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import time
import uuid
from types import SimpleNamespace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import transformers
from huggingface_hub import snapshot_download

from router.research.real_kv_transfer.ultravox_transfer import (
    LoadedRuntime,
    materialize_patched_wrapper_config,
)

T = TypeVar("T")

WRAPPER_MODEL_ID = "fixie-ai/ultravox-v0_6-gemma-3-27b"
WRAPPER_REVISION = "17a79bc5441ef09916cce45aae525dc6a8b0c031"
BACKBONE_MODEL_ID = "callgg/gemma-3-27b-it-bf16"
BACKBONE_REVISION = "6ecf55db7d368d1eca849ac467838a77083aa50a"
DECLARED_BACKBONE_MODEL_ID = "google/gemma-3-27b-it"
EVALUATION_START = 384
EVALUATION_STOP = 455
EVALUATION_COUNT = 71
TIMING_INDEX = 386
QUALITY_TOKENS = 16
PAIRED_WARMUPS = 1
TTFT_REPEATS = 5
FORCED_REPEATS = 5
FORCED_TOKENS = 128
MINIMUM_FREE_MIB = 76_000
EXPECTED_VISIBLE_GPUS = (0, 1)
CAMPAIGN_ROOT = Path.home() / "ultravox_campaign"
DATA_PATH = CAMPAIGN_ROOT / "data/openbookqa/test-00000-of-00001.parquet"
PATCH_ROOT = CAMPAIGN_ROOT / "patched-27b"


def output_path() -> Path:
    configured = os.environ.get("OUTPUT_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return CAMPAIGN_ROOT / "raw" / "ultravox-27b-native" / f"voicebench-openbookqa-{stamp}.json"


def quality_checkpoint_path(destination: Path) -> Path:
    return destination.with_suffix(".quality-checkpoint.json")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing to overwrite temporary raw artifact: {temporary}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _nvidia_csv(query: str) -> list[list[str]]:
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [[part.strip() for part in line.split(",")] for line in output.splitlines() if line.strip()]


def validate_gpu_contract() -> list[dict[str, Any]]:
    """Fail closed unless exactly physical GPUs 0 and 1 are free, visible H100s."""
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
        inventory.append({
            "physical_index": int(index), "logical_index": int(index),
            "uuid": gpu_uuid, "name": name,
            "total_mib": int(total_mib), "free_mib_before_load": int(free_mib),
        })
    inventory.sort(key=lambda item: item["physical_index"])
    if [item["physical_index"] for item in inventory] != list(EXPECTED_VISIBLE_GPUS):
        raise RuntimeError("nvidia-smi did not report physical GPUs 0 and 1")
    for item in inventory:
        if "H100" not in item["name"].upper():
            raise RuntimeError(f"physical GPU{item['physical_index']} is not an H100: {item['name']}")
        if item["free_mib_before_load"] < MINIMUM_FREE_MIB:
            raise RuntimeError(
                f"physical GPU{item['physical_index']} has {item['free_mib_before_load']} MiB free; "
                f"at least {MINIMUM_FREE_MIB} MiB required"
            )

    applications = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    selected_uuids = {item["uuid"] for item in inventory}
    competing: list[dict[str, Any]] = []
    for line in applications.splitlines():
        gpu_uuid, separator, pid_text = line.partition(",")
        if separator and gpu_uuid.strip() in selected_uuids:
            pid = int(pid_text.strip())
            if pid != os.getpid():
                competing.append({"gpu_uuid": gpu_uuid.strip(), "pid": pid})
    if competing:
        raise RuntimeError(f"competing compute PIDs on benchmark GPUs: {competing}")
    return inventory


def assert_exclusive_gpus() -> None:
    inventory = _nvidia_csv("index,uuid")
    selected_uuids = {fields[1] for fields in inventory if len(fields) == 2 and int(fields[0]) in EXPECTED_VISIBLE_GPUS}
    if len(selected_uuids) != 2:
        raise RuntimeError("could not identify both benchmark GPU UUIDs")
    applications = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    competing = []
    for line in applications.splitlines():
        gpu_uuid, separator, pid_text = line.partition(",")
        if separator and gpu_uuid.strip() in selected_uuids and int(pid_text.strip()) != os.getpid():
            competing.append(int(pid_text.strip()))
    if competing:
        raise RuntimeError(f"competing compute PIDs on benchmark GPUs: {sorted(competing)}")


def exact_snapshot(model_id: str, revision: str) -> Path:
    path = Path(snapshot_download(repo_id=model_id, revision=revision)).resolve()
    if path.name != revision:
        raise RuntimeError(f"snapshot path {path} does not end in pinned revision {revision}")
    return path


def prepare_patched_wrapper() -> tuple[Path, Path, Path]:
    wrapper = exact_snapshot(WRAPPER_MODEL_ID, WRAPPER_REVISION)
    backbone = exact_snapshot(BACKBONE_MODEL_ID, BACKBONE_REVISION)
    destination = PATCH_ROOT / f"{WRAPPER_REVISION}-{uuid.uuid4().hex}"
    patched = materialize_patched_wrapper_config(
        wrapper, backbone, output_dir=destination, patch_nested_device_map=True
    )
    return wrapper, backbone, patched


def synchronize() -> None:
    for device in range(2):
        torch.cuda.synchronize(device)


def timed(call: Callable[[], T]) -> tuple[T, float]:
    synchronize()
    started = time.perf_counter()
    value = call()
    synchronize()
    return value, time.perf_counter() - started


def load_row(index: int) -> tuple[np.ndarray, int, dict[str, Any]]:
    if not EVALUATION_START <= index < EVALUATION_STOP:
        raise ValueError(f"index must be in [{EVALUATION_START}, {EVALUATION_STOP})")
    row = pq.read_table(DATA_PATH).slice(index, 1).to_pylist()[0]
    audio_bytes = row["audio"]["bytes"]
    audio, sampling_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    prompt_text = str(row["prompt"])
    return audio, int(sampling_rate), {
        "index": index,
        "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
        "prompt": prompt_text,
        "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "reference": str(row["reference"]).strip().upper(),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def chat_prompt(processor: Any) -> str:
    turns = [
        {"role": "system", "content": "Answer the spoken multiple-choice question with only A, B, C, or D."},
        {"role": "user", "content": "<|audio|>"},
    ]
    return processor.tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def request(
    runtime: LoadedRuntime,
    audio: np.ndarray,
    sampling_rate: int,
    text: str,
    tokens: int,
    *,
    eos_token_id: int | None = None,
):
    """Run Gemma's native generation path so HybridCache has continuation space."""
    encoded = runtime.processor(
        audio=audio,
        text=text,
        sampling_rate=sampling_rate,
        return_tensors="pt",
    )
    device = runtime.source_model.device
    encoded = encoded.to(device) if callable(getattr(encoded, "to", None)) else encoded
    inputs = dict(encoded)
    sequence_length = int(inputs["input_ids"].shape[-1])
    synchronize()
    generation_started = time.perf_counter()
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": tokens,
        "do_sample": False,
        "use_cache": True,
    }
    if eos_token_id is None:
        generation_kwargs["min_new_tokens"] = tokens
    with torch.inference_mode():
        sequences = runtime.source_model.generate(**inputs, **generation_kwargs)
    synchronize()
    generation_seconds = time.perf_counter() - generation_started
    generated = [int(value) for value in sequences[0, sequence_length:].tolist()]
    if eos_token_id is None and len(generated) != tokens:
        raise AssertionError(f"forced greedy rollout returned {len(generated)}, expected {tokens}")
    rollout = SimpleNamespace(
        token_ids=tuple(generated),
        decode_seconds=generation_seconds,
        decode_tokens_per_second=(len(generated) / generation_seconds if generation_seconds else float("inf")),
    )
    prefill = SimpleNamespace(prefix_length=sequence_length)
    return prefill, rollout


def quality_request(
    runtime: LoadedRuntime,
    audio: np.ndarray,
    sampling_rate: int,
    text: str,
    eos_token_id: int,
):
    """Match the native baselines: greedy generation through EOS, capped at 16 tokens."""
    return request(
        runtime,
        audio,
        sampling_rate,
        text,
        QUALITY_TOKENS,
        eos_token_id=eos_token_id,
    )


def prediction_from_output(output: str) -> str | None:
    match = re.search(r"(?<![A-Z])[ABCD](?![A-Z])", output.upper())
    return match.group(0) if match else None


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def main() -> None:
    destination = output_path()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite raw artifact: {destination}")
    inventory = validate_gpu_contract()  # Must happen before snapshots or model loading.
    progress(2, "validated exclusive physical H100 GPUs 0 and 1")
    wrapper, backbone, patched = prepare_patched_wrapper()

    load_started = time.perf_counter()
    model = transformers.AutoModel.from_pretrained(
        str(patched), trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map="balanced",
        max_memory={0: f"{MINIMUM_FREE_MIB}MiB", 1: f"{MINIMUM_FREE_MIB}MiB"},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).eval()
    processor = transformers.AutoProcessor.from_pretrained(
        str(patched), trust_remote_code=True, local_files_only=True
    )
    synchronize()
    load_seconds = time.perf_counter() - load_started
    runtime = LoadedRuntime(model, None, processor)
    progress(15, "loaded pinned BF16 model balanced across both GPUs")

    quality_checkpoint = quality_checkpoint_path(destination)
    quality_rows: list[dict[str, Any]] = []
    if quality_checkpoint.exists():
        checkpoint = json.loads(quality_checkpoint.read_text())
        if checkpoint.get("pins") != {
            "wrapper_model_id": WRAPPER_MODEL_ID,
            "wrapper_revision": WRAPPER_REVISION,
            "backbone_model_id": BACKBONE_MODEL_ID,
            "backbone_revision": BACKBONE_REVISION,
        }:
            raise RuntimeError("quality checkpoint model pins do not match this benchmark")
        quality_rows = list(checkpoint.get("quality_rows", []))
        expected_indices = list(range(EVALUATION_START, EVALUATION_START + len(quality_rows)))
        if [row.get("index") for row in quality_rows] != expected_indices:
            raise RuntimeError("quality checkpoint indices are not a contiguous registered prefix")
        progress(15, f"resuming after {len(quality_rows)}/{EVALUATION_COUNT} quality rows")
    for ordinal, index in enumerate(
        range(EVALUATION_START + len(quality_rows), EVALUATION_STOP),
        start=len(quality_rows),
    ):
        assert_exclusive_gpus()
        audio, rate, metadata = load_row(index)
        rendered = chat_prompt(processor)
        _, rollout = quality_request(
            runtime,
            audio,
            rate,
            rendered,
            int(processor.tokenizer.eos_token_id),
        )
        output = processor.tokenizer.decode(rollout.token_ids, skip_special_tokens=True)
        prediction = prediction_from_output(output)
        quality_rows.append({
            **metadata, "rendered_prompt": rendered, "token_ids": [int(x) for x in rollout.token_ids],
            "output": output, "prediction": prediction, "correct": prediction == metadata["reference"],
        })
        atomic_json(
            quality_checkpoint,
            {
                "schema_version": "ultravox-27b-native-quality-checkpoint/v1",
                "pins": {
                    "wrapper_model_id": WRAPPER_MODEL_ID,
                    "wrapper_revision": WRAPPER_REVISION,
                    "backbone_model_id": BACKBONE_MODEL_ID,
                    "backbone_revision": BACKBONE_REVISION,
                },
                "evaluation_indices": [EVALUATION_START, EVALUATION_STOP - 1],
                "quality_token_ceiling": QUALITY_TOKENS,
                "quality_rows": quality_rows,
            },
        )
        assert_exclusive_gpus()
        progress(15 + int(45 * (ordinal + 1) / EVALUATION_COUNT), f"quality {ordinal + 1}/{EVALUATION_COUNT}")
    if len(quality_rows) != EVALUATION_COUNT:
        raise AssertionError("quality row count changed")

    audio, rate, timing_metadata = load_row(TIMING_INDEX)
    rendered = chat_prompt(processor)
    assert_exclusive_gpus()
    _, warmup_ttft = request(runtime, audio, rate, rendered, 1)
    _, warmup_forced = request(runtime, audio, rate, rendered, FORCED_TOKENS)
    paired_warmup = {
        "repetition": 0,
        "ttft_token_ids": [int(x) for x in warmup_ttft.token_ids],
        "forced_128_token_ids": [int(x) for x in warmup_forced.token_ids],
        "forced_128_decode_seconds": float(warmup_forced.decode_seconds),
        "forced_128_decode_tokens_per_second": float(warmup_forced.decode_tokens_per_second),
    }

    ttft_trials: list[dict[str, Any]] = []
    for repetition in range(TTFT_REPEATS):
        assert_exclusive_gpus()
        (prefill, rollout), elapsed = timed(lambda: request(runtime, audio, rate, rendered, 1))
        ttft_trials.append({"repetition": repetition, "total_seconds": elapsed,
                            "first_token_id": int(rollout.token_ids[0]),
                            "prefix_length": int(prefill.prefix_length)})

    forced_trials: list[dict[str, Any]] = []
    for repetition in range(FORCED_REPEATS):
        assert_exclusive_gpus()
        (prefill, rollout), elapsed = timed(
            lambda: request(runtime, audio, rate, rendered, FORCED_TOKENS)
        )
        forced_trials.append({
            "repetition": repetition, "total_seconds": elapsed,
            "decode_seconds": float(rollout.decode_seconds),
            "decode_tokens_per_second": float(rollout.decode_tokens_per_second),
            "token_ids": [int(x) for x in rollout.token_ids],
            "prefix_length": int(prefill.prefix_length),
        })

    result = {
        "schema_version": "ultravox-27b-native-voicebench/v1",
        "created_at": datetime.now(UTC).isoformat(),
        "pins": {"wrapper_model_id": WRAPPER_MODEL_ID, "wrapper_revision": WRAPPER_REVISION,
                 "declared_backbone_model_id": DECLARED_BACKBONE_MODEL_ID,
                 "runtime_backbone_model_id": BACKBONE_MODEL_ID,
                 "runtime_backbone_revision": BACKBONE_REVISION,
                 "runtime_backbone_identity_caveat": (
                     "Public BF16 mirror used because the declared Google repository was gated; "
                     "configuration and runtime compatibility are checked, but original-weight "
                     "identity is not cryptographically established."
                 )},
        "snapshot_paths": {"wrapper": str(wrapper), "backbone": str(backbone), "patched_wrapper": str(patched)},
        "contract": {"dataset": "VoiceBench OpenBookQA",
                     "dataset_path": str(DATA_PATH), "dataset_sha256": sha256_file(DATA_PATH),
                     "evaluation_indices": [EVALUATION_START, EVALUATION_STOP - 1],
                     "evaluation_count": EVALUATION_COUNT,
                     "quality_generation": "greedy through EOS with a 16-token ceiling",
                     "quality_greedy_token_ceiling": QUALITY_TOKENS,
                     "timing_index": TIMING_INDEX, "paired_warmups": PAIRED_WARMUPS,
                     "ttft_repeats": TTFT_REPEATS, "forced_repeats": FORCED_REPEATS,
                     "forced_tokens": FORCED_TOKENS, "enable_thinking": False,
                     "model_loading_excluded_from_timings": True},
        "environment": {"hostname": platform.node(), "python": platform.python_version(),
                        "torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "gpu_inventory_before_load": inventory, "model_loading_seconds": load_seconds,
                        "gpu_peak_allocated_bytes": [int(torch.cuda.max_memory_allocated(i)) for i in range(2)]},
        "quality": {"rows": quality_rows, "correct": sum(row["correct"] for row in quality_rows),
                    "accuracy": sum(row["correct"] for row in quality_rows) / EVALUATION_COUNT},
        "timing": {"sample": timing_metadata, "paired_warmup_trials": [paired_warmup],
                   "ttft_trials": ttft_trials,
                   "ttft_median_seconds": statistics.median(x["total_seconds"] for x in ttft_trials),
                   "forced_128_trials": forced_trials,
                   "forced_128_total_median_seconds": statistics.median(x["total_seconds"] for x in forced_trials),
                   "forced_128_decode_median_seconds": statistics.median(x["decode_seconds"] for x in forced_trials)},
    }
    atomic_json(destination, result)
    progress(100, f"wrote raw artifact {destination}")


if __name__ == "__main__":
    main()
