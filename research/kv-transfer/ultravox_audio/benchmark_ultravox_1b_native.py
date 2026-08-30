# pyright: reportMissingImports=false
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import time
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
    audio_prefill,
    greedy_rollout,
    materialize_patched_wrapper_config,
)

T = TypeVar("T")

WRAPPER_MODEL_ID = "fixie-ai/ultravox-v0_5-llama-3_2-1b"
WRAPPER_REVISION = "b95bec8ab291eeb04b5cd600dd473377f6b79026"
BACKBONE_MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
BACKBONE_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
FINAL_UNTOUCHED_START = 384
DEFAULT_SAMPLE_INDEX = 320
DEFAULT_WARMUPS = 3
DEFAULT_REPEATS = 12
DEFAULT_FORCED_TOKENS = 128
MINIMUM_FREE_GPU_BYTES = 12 * 1024**3
CAMPAIGN_ROOT = Path.home() / "ultravox_campaign"
DATA_PATH = CAMPAIGN_ROOT / "data/openbookqa/test-00000-of-00001.parquet"
PATCHED_WRAPPER = CAMPAIGN_ROOT / "patched-1b"


def validate_sample_index(sample_index: int) -> None:
    if not 0 <= sample_index < FINAL_UNTOUCHED_START:
        raise ValueError(
            f"sample index must be in train/validation range [0, {FINAL_UNTOUCHED_START}); "
            f"got {sample_index}"
        )


def validate_gpu_contract() -> tuple[int, int]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "0":
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be exactly '0' so logical cuda:0 is physical GPU0"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("benchmark requires exactly one visible CUDA device")
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    if free_bytes < MINIMUM_FREE_GPU_BYTES:
        raise RuntimeError(
            f"physical GPU0 has only {free_bytes} free bytes; "
            f"at least {MINIMUM_FREE_GPU_BYTES} are required"
        )
    return int(free_bytes), int(total_bytes)


def assert_exclusive_gpu0() -> None:
    gpu_uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    applications = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    competing: list[int] = []
    for row in applications.splitlines():
        application_uuid, separator, pid_text = row.partition(",")
        if separator and application_uuid.strip() == gpu_uuid:
            pid = int(pid_text.strip())
            if pid != os.getpid():
                competing.append(pid)
    if competing:
        raise RuntimeError(
            f"physical GPU0 has competing compute processes: {sorted(competing)}"
        )


def progress(percent: int, message: str) -> None:
    print(
        "JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}),
        flush=True,
    )


def synchronize() -> None:
    torch.cuda.synchronize(0)


def timed(call: Callable[[], T]) -> tuple[T, float]:
    synchronize()
    started = time.perf_counter()
    result = call()
    synchronize()
    return result, time.perf_counter() - started


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def prepare_patched_wrapper() -> tuple[Path, Path, Path]:
    wrapper = Path(
        snapshot_download(repo_id=WRAPPER_MODEL_ID, revision=WRAPPER_REVISION)
    ).resolve()
    backbone = Path(
        snapshot_download(repo_id=BACKBONE_MODEL_ID, revision=BACKBONE_REVISION)
    ).resolve()
    if not PATCHED_WRAPPER.exists():
        patched = materialize_patched_wrapper_config(
            wrapper,
            backbone,
            output_dir=PATCHED_WRAPPER,
            patch_nested_device_map=True,
        )
    else:
        patched = PATCHED_WRAPPER.resolve()
        config = json.loads((patched / "config.json").read_text())
        if Path(config.get("text_model_id", "")).resolve() != backbone:
            raise RuntimeError(
                f"existing patched wrapper points at {config.get('text_model_id')!r}, "
                f"expected {str(backbone)!r}"
            )
    return wrapper, backbone, patched


def load_sample(sample_index: int) -> tuple[np.ndarray, int, dict[str, Any]]:
    validate_sample_index(sample_index)
    row = pq.read_table(DATA_PATH).slice(sample_index, 1).to_pylist()[0]
    audio_bytes = row["audio"]["bytes"]
    audio, sampling_rate = sf.read(
        io.BytesIO(audio_bytes), dtype="float32", always_2d=False
    )
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    metadata = {
        "sample_index": sample_index,
        "audio_sha256": sha256_bytes(audio_bytes),
        "audio_seconds": float(len(audio) / sampling_rate),
        "reference": row["reference"].strip().upper(),
        "prompt_sha256": sha256_bytes(row["prompt"].encode("utf-8")),
    }
    return audio, int(sampling_rate), metadata


def prompt(processor: Any) -> str:
    turns = [
        {
            "role": "system",
            "content": (
                "Answer the spoken multiple-choice question with only the option "
                "letter: A, B, C, or D."
            ),
        },
        {"role": "user", "content": "<|audio|>"},
    ]
    return processor.tokenizer.apply_chat_template(
        turns,
        add_generation_prompt=True,
        tokenize=False,
        date_string="26 Jul 2024",
    )


def request(
    runtime: LoadedRuntime,
    audio: np.ndarray,
    sampling_rate: int,
    text: str,
    tokens: int,
):
    prefill = audio_prefill(
        runtime, audio=audio, text=text, sampling_rate=sampling_rate
    )
    rollout = greedy_rollout(
        runtime.source_model.language_model,
        prefill.boundary_token_id,
        prefill.cache,
        prefill.prefix_length,
        max_new_tokens=tokens,
        eos_token_id=None,
        synchronize=synchronize,
    )
    if len(rollout.token_ids) != tokens:
        raise AssertionError(f"forced rollout returned {len(rollout.token_ids)} tokens")
    return prefill, rollout


def output_path(sample_index: int) -> Path:
    configured = os.environ.get("OUTPUT_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return (
        CAMPAIGN_ROOT
        / "raw"
        / "ultravox-1b-native"
        / f"sample-{sample_index:03d}-{stamp}.json"
    )


def main() -> None:
    sample_index = int(os.environ.get("SAMPLE_INDEX", str(DEFAULT_SAMPLE_INDEX)))
    warmups = int(os.environ.get("WARMUPS", str(DEFAULT_WARMUPS)))
    repeats = int(os.environ.get("REPEATS", str(DEFAULT_REPEATS)))
    forced_tokens = int(
        os.environ.get("FORCED_TOKENS", str(DEFAULT_FORCED_TOKENS))
    )
    validate_sample_index(sample_index)
    if (warmups, repeats, forced_tokens) != (
        DEFAULT_WARMUPS,
        DEFAULT_REPEATS,
        DEFAULT_FORCED_TOKENS,
    ):
        raise ValueError(
            "benchmark contract requires exactly 3 warmups, 12 repeats, and 128 forced tokens"
        )
    destination = output_path(sample_index)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite raw artifact: {destination}")

    free_before, total_bytes = validate_gpu_contract()
    progress(3, "physical GPU0 has sufficient free memory")
    wrapper, backbone, patched = prepare_patched_wrapper()
    progress(15, "loading pinned public Ultravox 1B on physical GPU0")
    load_started = time.perf_counter()
    model = transformers.AutoModel.from_pretrained(
        str(patched),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    processor = transformers.AutoProcessor.from_pretrained(
        str(patched), trust_remote_code=True, local_files_only=True
    )
    synchronize()
    assert_exclusive_gpu0()
    load_seconds = time.perf_counter() - load_started
    runtime = LoadedRuntime(model, None, processor)
    audio, sampling_rate, sample_metadata = load_sample(sample_index)
    text = prompt(processor)

    progress(30, f"running {warmups} paired warmups")
    for ordinal in range(warmups):
        assert_exclusive_gpu0()
        request(runtime, audio, sampling_rate, text, 1)
        request(runtime, audio, sampling_rate, text, forced_tokens)
        assert_exclusive_gpu0()
        progress(30 + int(15 * (ordinal + 1) / warmups), f"warmup {ordinal + 1}/{warmups}")

    ttft_seconds: list[float] = []
    ttft_first_token_ids: list[int] = []
    prefix_lengths: list[int] = []
    progress(48, f"measuring audio-to-first-token TTFT for {repeats} repeats")
    for ordinal in range(repeats):
        assert_exclusive_gpu0()
        (prefill, rollout), elapsed = timed(
            lambda: request(runtime, audio, sampling_rate, text, 1)
        )
        assert_exclusive_gpu0()
        ttft_seconds.append(elapsed)
        ttft_first_token_ids.append(int(rollout.token_ids[0]))
        prefix_lengths.append(int(prefill.prefix_length))
        progress(48 + int(20 * (ordinal + 1) / repeats), f"TTFT {ordinal + 1}/{repeats}")

    decode_tps: list[float] = []
    decode_seconds: list[float] = []
    fixed_length_total_seconds: list[float] = []
    decode_first_token_ids: list[int] = []
    progress(70, f"measuring forced {forced_tokens}-token decode for {repeats} repeats")
    for ordinal in range(repeats):
        assert_exclusive_gpu0()
        (_prefill, rollout), elapsed = timed(
            lambda: request(runtime, audio, sampling_rate, text, forced_tokens)
        )
        assert_exclusive_gpu0()
        decode_tps.append(float(rollout.decode_tokens_per_second))
        decode_seconds.append(float(rollout.decode_seconds))
        fixed_length_total_seconds.append(elapsed)
        decode_first_token_ids.append(int(rollout.token_ids[0]))
        progress(70 + int(27 * (ordinal + 1) / repeats), f"decode {ordinal + 1}/{repeats}")

    result = {
        "schema_version": "ultravox-1b-native-audio-benchmark/v1",
        "created_at": datetime.now(UTC).isoformat(),
        "model": {
            "wrapper_model_id": WRAPPER_MODEL_ID,
            "wrapper_revision": WRAPPER_REVISION,
            "wrapper_snapshot": str(wrapper),
            "backbone_model_id": BACKBONE_MODEL_ID,
            "backbone_revision": BACKBONE_REVISION,
            "backbone_snapshot": str(backbone),
            "patched_wrapper": str(patched),
        },
        "sample": sample_metadata,
        "contract": {
            "final_untouched_start": FINAL_UNTOUCHED_START,
            "warmups": warmups,
            "repeats": repeats,
            "forced_tokens": forced_tokens,
            "physical_gpu": 0,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "date_string": "26 Jul 2024",
        },
        "environment": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_bytes": total_bytes,
            "gpu_free_bytes_before_load": free_before,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "load_seconds": load_seconds,
        },
        "prefix_length": prefix_lengths[0],
        "prefix_lengths_stable": len(set(prefix_lengths)) == 1,
        "ttft": {
            "definition": "audio input through first generated token; model loading excluded",
            "seconds": ttft_seconds,
            "median_seconds": statistics.median(ttft_seconds),
            "p05_seconds": percentile(ttft_seconds, 5),
            "p95_seconds": percentile(ttft_seconds, 95),
            "first_token_ids": ttft_first_token_ids,
            "first_token_stable": len(set(ttft_first_token_ids)) == 1,
        },
        "decode": {
            "definition": "forced token-by-token decode only; audio processing and prefill excluded",
            "tokens_per_second": decode_tps,
            "median_tokens_per_second": statistics.median(decode_tps),
            "p05_tokens_per_second": percentile(decode_tps, 5),
            "p95_tokens_per_second": percentile(decode_tps, 95),
            "seconds": decode_seconds,
            "fixed_length_total_seconds": fixed_length_total_seconds,
            "median_fixed_length_total_seconds": statistics.median(
                fixed_length_total_seconds
            ),
            "first_token_ids": decode_first_token_ids,
            "first_token_stable": len(set(decode_first_token_ids)) == 1,
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    progress(100, f"wrote raw artifact {destination}")
    print("JCODE_CHECKPOINT " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
