from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file

from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
)
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
from router.research.real_kv_transfer.ultravox_transfer import greedy_rollout

MODEL_PATH = str(Path.home() / "ultravox_campaign/patched-8b")
SOURCE_ROOT = Path.home() / "ultravox_campaign/source-70b-openbookqa-dev"
TARGET_ROOT = Path.home() / "ultravox_campaign/target-8b-openbookqa-dev"
MAPPER_PATH = Path(
    os.environ.get(
        "MAPPER_PATH",
        str(
            Path.home()
            / "ultravox_campaign/ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.safetensors"
        ),
    )
)
OUTPUT = Path.home() / "ultravox_campaign/selected-mapper-decode-tps.json"
SAMPLE_INDEX = int(os.environ.get("SAMPLE_INDEX", "384"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
WARMUPS = int(os.environ.get("WARMUPS", "3"))
REPEATS = int(os.environ.get("REPEATS", "12"))


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def load_cache(path: Path, layer_count: int):
    tensors = load_file(path)
    keys = torch.stack([tensors[f"layers.{i}.key_content"] for i in range(layer_count)]).cuda()
    values = torch.stack([tensors[f"layers.{i}.value"] for i in range(layer_count)]).cuda()
    return keys, values, tensors["boundary_token_id"].cuda()


def clone_layers(layers: tuple[CacheLayer, ...]) -> tuple[CacheLayer, ...]:
    return tuple(CacheLayer(layer.keys.clone(), layer.values.clone()) for layer in layers)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


progress(5, "loading frozen Ultravox 8B decoder and selected mapper")
model = transformers.AutoModel.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
).eval()
adapter = QwenRotaryAdapter(model.language_model)
mapper = load_mapper_artifact(MAPPER_PATH, device="cpu")
source_keys, source_values, source_boundary = load_cache(
    SOURCE_ROOT / f"sample-{SAMPLE_INDEX:03d}.safetensors", 80
)
target_keys, target_values, target_boundary = load_cache(
    TARGET_ROOT / f"sample-{SAMPLE_INDEX:03d}.safetensors", 32
)
if int(source_boundary.item()) != int(target_boundary.item()):
    raise ValueError("source and target boundary tokens differ")
if source_keys.shape[-2] != target_keys.shape[-2]:
    raise ValueError("source and target prefix lengths differ")
positions = torch.arange(source_keys.shape[-2], device="cuda:0")
source_layers = tuple(
    CacheLayer(source_keys[index], source_values[index]) for index in range(80)
)

progress(25, "mapping the 70B cache with the selected heldout mapper")
torch.cuda.synchronize()
mapping_started = time.perf_counter()
transferred_layers = map_source_cache_to_target_cache(
    source_layers,
    mapper,
    positions=positions,
    target_rope=adapter,
)
torch.cuda.synchronize()
mapping_seconds = time.perf_counter() - mapping_started
native_layers = tuple(
    CacheLayer(adapter.apply_keys(target_keys[index], positions), target_values[index])
    for index in range(32)
)

def run(layers: tuple[CacheLayer, ...]):
    cache = create_dynamic_cache(
        tuple((layer.keys, layer.values) for layer in clone_layers(layers))
    )
    return greedy_rollout(
        model.language_model,
        target_boundary,
        cache,
        int(target_keys.shape[-2]),
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=None,
    )


progress(45, "warming native and transferred decode paths")
for _ in range(WARMUPS):
    run(native_layers)
    run(transferred_layers)

native_tps: list[float] = []
transferred_tps: list[float] = []
native_tokens: tuple[int, ...] = ()
transferred_tokens: tuple[int, ...] = ()
progress(60, "running paired decode-only throughput trials")
for repeat in range(REPEATS):
    # Alternate order to avoid assigning all thermal drift to one arm.
    arms = (("native", native_layers), ("transferred", transferred_layers))
    if repeat % 2:
        arms = tuple(reversed(arms))
    for label, layers in arms:
        result = run(layers)
        if len(result.token_ids) != MAX_NEW_TOKENS:
            raise AssertionError("forced-length rollout returned the wrong token count")
        if label == "native":
            native_tps.append(result.decode_tokens_per_second)
            native_tokens = result.token_ids
        else:
            transferred_tps.append(result.decode_tokens_per_second)
            transferred_tokens = result.token_ids
    progress(60 + int(35 * (repeat + 1) / REPEATS), f"throughput pair {repeat + 1}/{REPEATS}")

native_median = statistics.median(native_tps)
transferred_median = statistics.median(transferred_tps)
artifact = {
    "sample_index": SAMPLE_INDEX,
    "prefix_positions": int(target_keys.shape[-2]),
    "forced_new_tokens": MAX_NEW_TOKENS,
    "warmups": WARMUPS,
    "repeats": REPEATS,
    "metric": "decode-only generated tokens per second; cache mapping excluded",
    "mapper_path": str(MAPPER_PATH),
    "mapper_sha256": sha256(MAPPER_PATH),
    "mapper_digest": mapper.digest(),
    "mapping_seconds": mapping_seconds,
    "native_8b_tps": native_tps,
    "transferred_70b_to_8b_tps": transferred_tps,
    "native_8b_median_tps": native_median,
    "transferred_median_tps": transferred_median,
    "transferred_over_native_ratio": transferred_median / native_median,
    "native_token_ids": native_tokens,
    "transferred_token_ids": transferred_tokens,
    "gpu_name": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
}
OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
print(
    "JCODE_CHECKPOINT "
    + json.dumps(
        {
            "message": "selected mapper TPS benchmark complete",
            "native_median_tps": native_median,
            "transferred_median_tps": transferred_median,
            "ratio": artifact["transferred_over_native_ratio"],
        }
    ),
    flush=True,
)
