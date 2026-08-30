from __future__ import annotations

# pyright: reportMissingImports=false
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch
import transformers
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    pack_linear_mapper,
)
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
from safetensors.torch import load_file

CAMPAIGN = Path.home() / "ultravox_campaign"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", CAMPAIGN / "patched-8b"))
SOURCE_ROOT = Path(
    os.environ.get("SOURCE_ROOT", CAMPAIGN / "source-70b-openbookqa-dev")
)
MAPPER_PATH = Path(
    os.environ.get(
        "MAPPER_PATH",
        CAMPAIGN
        / "ridge-arms/normalized-k2-ridge-10-train0-319-eval320-383.safetensors",
    )
)
OUTPUT = Path(
    os.environ.get("OUTPUT", CAMPAIGN / "packed-mapper-ablation-sample-320.json")
)
SAMPLE_INDEX = int(os.environ.get("SAMPLE_INDEX", "320"))
WARMUPS = int(os.environ.get("WARMUPS", "5"))
REPEATS = int(os.environ.get("REPEATS", "20"))
RTOL = float(os.environ.get("BF16_RTOL", "0.02"))
ATOL = float(os.environ.get("BF16_ATOL", "0.01"))
FINAL_UNTOUCHED_START = 384
MINIMUM_FREE_GPU_BYTES = 30 * 1024**3


def progress(percent: int, message: str) -> None:
    print(
        "JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}),
        flush=True,
    )


def validate_benchmark_contract() -> None:
    if not 0 <= SAMPLE_INDEX < FINAL_UNTOUCHED_START:
        raise ValueError(
            f"sample index must be in train/validation range [0, {FINAL_UNTOUCHED_START})"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be exactly '0' so logical cuda:0 is physical GPU0"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "packed mapper benchmark requires exactly one visible CUDA device"
        )
    free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
    if free_bytes < MINIMUM_FREE_GPU_BYTES:
        raise RuntimeError(
            f"physical GPU0 has only {free_bytes} free bytes; "
            f"at least {MINIMUM_FREE_GPU_BYTES} are required"
        )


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
    competing = []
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


def load_source_cache(path: Path) -> tuple[tuple[CacheLayer, ...], torch.Tensor]:
    tensors = load_file(path)
    keys = torch.stack([tensors[f"layers.{i}.key_content"] for i in range(80)]).cuda()
    values = torch.stack([tensors[f"layers.{i}.value"] for i in range(80)]).cuda()
    boundary = tensors["boundary_token_id"].cuda()
    return tuple(CacheLayer(keys[i], values[i]) for i in range(80)), boundary


def measured(call: Callable[[], Any]) -> tuple[Any, float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - started


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return float(ordered[index])


def numerical_comparison(
    reference: tuple[CacheLayer, ...], candidate: tuple[CacheLayer, ...]
) -> dict[str, Any]:
    max_absolute = 0.0
    mean_absolute_total = 0.0
    element_count = 0
    max_tolerance_ratio = 0.0
    within_tolerance = True
    for reference_layer, candidate_layer in zip(reference, candidate, strict=True):
        for reference_tensor, candidate_tensor in (
            (reference_layer.keys, candidate_layer.keys),
            (reference_layer.values, candidate_layer.values),
        ):
            reference_float = reference_tensor.float()
            difference = (candidate_tensor.float() - reference_float).abs()
            tolerance = ATOL + RTOL * reference_float.abs()
            max_absolute = max(max_absolute, float(difference.max().item()))
            mean_absolute_total += float(difference.sum().item())
            element_count += difference.numel()
            max_tolerance_ratio = max(
                max_tolerance_ratio, float((difference / tolerance).max().item())
            )
            within_tolerance = within_tolerance and bool(
                torch.allclose(candidate_tensor, reference_tensor, rtol=RTOL, atol=ATOL)
            )
    return {
        "rtol": RTOL,
        "atol": ATOL,
        "within_tolerance": within_tolerance,
        "max_absolute_error": max_absolute,
        "mean_absolute_error": mean_absolute_total / element_count,
        "max_tolerance_ratio": max_tolerance_ratio,
    }


def summary(values: list[float]) -> dict[str, float]:
    return {
        "median_seconds": float(statistics.median(values)),
        "p10_seconds": percentile(values, 0.1),
        "p90_seconds": percentile(values, 0.9),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def main() -> None:
    if WARMUPS < 1 or REPEATS < 1:
        raise ValueError("WARMUPS and REPEATS must be positive")
    validate_benchmark_contract()
    assert_exclusive_gpu0()

    progress(5, "loading selected mapper, source cache, and frozen 8B rotary adapter")
    mapper = load_mapper_artifact(MAPPER_PATH, device="cpu")
    mapper_digest = mapper.digest()
    source_layers, _boundary = load_source_cache(
        SOURCE_ROOT / f"sample-{SAMPLE_INDEX:03d}.safetensors"
    )
    prefix_positions = int(source_layers[0].keys.shape[-2])
    positions = torch.arange(prefix_positions, device="cuda:0")
    model = transformers.AutoModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    target_rope = QwenRotaryAdapter(model.language_model)

    progress(25, "prepacking mapper parameters on the target GPU")
    packed, packing_seconds = measured(
        lambda: pack_linear_mapper(mapper, device="cuda:0", dtype=torch.bfloat16)
    )
    assert_exclusive_gpu0()

    def current_call() -> tuple[CacheLayer, ...]:
        return map_source_cache_to_target_cache(
            source_layers,
            mapper,
            positions=positions,
            target_rope=target_rope,
        )

    def packed_call() -> tuple[CacheLayer, ...]:
        return packed.map(
            source_layers,
            positions=positions,
            target_rope=target_rope,
        )

    progress(35, "checking packed mapper against the current BF16 runtime")
    current_output, _ = measured(current_call)
    assert_exclusive_gpu0()
    packed_output, _ = measured(packed_call)
    assert_exclusive_gpu0()
    comparison = numerical_comparison(current_output, packed_output)
    if not comparison["within_tolerance"]:
        raise AssertionError(f"packed mapper exceeded BF16 tolerance: {comparison}")
    del current_output, packed_output

    progress(45, "warming current and packed mapper paths")
    for _ in range(WARMUPS):
        assert_exclusive_gpu0()
        current_output = current_call()
        packed_output = packed_call()
        assert_exclusive_gpu0()
        del current_output, packed_output
    torch.cuda.synchronize()

    current_seconds: list[float] = []
    packed_seconds: list[float] = []
    progress(55, "running paired warm mapping trials")
    for repeat in range(REPEATS):
        arms = (("current", current_call), ("packed", packed_call))
        if repeat % 2:
            arms = tuple(reversed(arms))
        for label, call in arms:
            assert_exclusive_gpu0()
            output, elapsed = measured(call)
            assert_exclusive_gpu0()
            if label == "current":
                current_seconds.append(elapsed)
            else:
                packed_seconds.append(elapsed)
            del output
        progress(
            55 + int(40 * (repeat + 1) / REPEATS),
            f"paired mapping trial {repeat + 1}/{REPEATS}",
        )

    current_summary = summary(current_seconds)
    packed_summary = summary(packed_seconds)
    artifact = {
        "metric": "warm 70B-content-cache to 8B post-RoPE cache mapping seconds",
        "sample_index": SAMPLE_INDEX,
        "prefix_positions": prefix_positions,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "mapper_path": str(MAPPER_PATH),
        "mapper_digest": mapper_digest,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "packing_seconds": packing_seconds,
        "packed_parameter_bytes": packed.resident_bytes,
        "current": {**current_summary, "trials_seconds": current_seconds},
        "packed": {**packed_summary, "trials_seconds": packed_seconds},
        "median_speedup": current_summary["median_seconds"]
        / packed_summary["median_seconds"],
        "numerical_comparison": comparison,
        "quality_evaluation_performed": False,
        "physical_gpu0_exclusive_checks": True,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print("JCODE_CHECKPOINT " + json.dumps(artifact), flush=True)


if __name__ == "__main__":
    main()
