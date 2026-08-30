from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file

from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache
from router.research.real_kv_transfer.mapper import CacheLayer, nearest_layer_copy
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter

MODEL_PATH = str(Path.home() / "ultravox_campaign/patched-8b")
SOURCE_ROOT = Path.home() / "ultravox_campaign/source-70b-openbookqa-dev"
TARGET_ROOT = Path.home() / "ultravox_campaign/target-8b-openbookqa-dev"
BASELINE_PATH = Path.home() / "ultravox_campaign/native-8b-openbookqa-dev.json"
OUTPUT = Path.home() / "ultravox_campaign/nearest-layer-70b-to-8b-dev.json"
COUNT = 8
HELDOUT = {6, 7}


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def load_content(path: Path, layer_count: int, device: str = "cuda:0"):
    tensors = load_file(path)
    layers = tuple(
        CacheLayer(
            keys=tensors[f"layers.{i}.key_content"].to(device),
            values=tensors[f"layers.{i}.value"].to(device),
        )
        for i in range(layer_count)
    )
    return layers, tensors["boundary_token_id"].to(device)


def apply_target_rope(layers, adapter, positions):
    return tuple(
        CacheLayer(
            keys=adapter.apply_keys(layer.keys, positions, index),
            values=layer.values,
        )
        for index, layer in enumerate(layers)
    )


def make_cache(layers):
    return create_dynamic_cache(tuple((layer.keys.clone(), layer.values.clone()) for layer in layers))


def rollout(model, tokenizer, layers, boundary, max_tokens: int, *, stop_eos: bool):
    cache = make_cache(layers)
    prefix = int(layers[0].keys.shape[-2])
    generated = []
    token = boundary
    torch.cuda.synchronize()
    started = time.perf_counter()
    for offset in range(max_tokens):
        pos = token.new_full((1,), prefix + offset)
        with torch.inference_mode():
            output = model.language_model(
                input_ids=token,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
        cache = output.past_key_values
        token = output.logits[..., -1, :].argmax(dim=-1, keepdim=True)
        token_id = int(token.item())
        generated.append(token_id)
        if stop_eos and token_id == tokenizer.eos_token_id:
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return generated, elapsed


progress(5, "loading pinned Ultravox 8B target")
model = transformers.AutoModel.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
).eval()
processor = transformers.AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
adapter = QwenRotaryAdapter(model.language_model)
baseline = json.loads(BASELINE_PATH.read_text())

results = []
for index in range(COUNT):
    source, boundary = load_content(SOURCE_ROOT / f"sample-{index:03d}.safetensors", 80)
    prefix = int(source[0].keys.shape[-2])
    positions = torch.arange(prefix, device="cuda:0")
    map_started = time.perf_counter()
    mapped_content = nearest_layer_copy(source, 32)
    mapped = apply_target_rope(mapped_content, adapter, positions)
    torch.cuda.synchronize()
    mapping_seconds = time.perf_counter() - map_started
    token_ids, decode_seconds = rollout(model, processor.tokenizer, mapped, boundary, 16, stop_eos=True)
    output = processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    predicted = extract_choice(output)
    reference = baseline["results"][index]["reference"]
    results.append({
        "index": index,
        "split": "heldout" if index in HELDOUT else "train",
        "reference": reference,
        "predicted": predicted,
        "correct": predicted == reference,
        "output": output,
        "token_ids": token_ids,
        "mapping_seconds": mapping_seconds,
        "decode_seconds": decode_seconds,
        "prefix_positions": prefix,
    })
    del source, mapped_content, mapped
    torch.cuda.empty_cache()
    progress(20 + int(55 * (index + 1) / COUNT), f"evaluated nearest-layer cache {index + 1}/{COUNT}")

progress(80, "benchmarking target-only decode TPS")
source, boundary = load_content(SOURCE_ROOT / "sample-000.safetensors", 80)
target, target_boundary = load_content(TARGET_ROOT / "sample-000.safetensors", 32)
prefix = int(source[0].keys.shape[-2])
positions = torch.arange(prefix, device="cuda:0")
transferred_layers = apply_target_rope(nearest_layer_copy(source, 32), adapter, positions)
native_layers = apply_target_rope(target, adapter, positions)
# Warm both paths before timing.
rollout(model, processor.tokenizer, native_layers, target_boundary, 8, stop_eos=False)
rollout(model, processor.tokenizer, transferred_layers, boundary, 8, stop_eos=False)
native_tps = []
transfer_tps = []
for _ in range(3):
    ids, elapsed = rollout(model, processor.tokenizer, native_layers, target_boundary, 64, stop_eos=False)
    native_tps.append(len(ids) / elapsed)
    ids, elapsed = rollout(model, processor.tokenizer, transferred_layers, boundary, 64, stop_eos=False)
    transfer_tps.append(len(ids) / elapsed)

train = [row for row in results if row["split"] == "train"]
heldout = [row for row in results if row["split"] == "heldout"]
artifact = {
    "arm": "normalized_nearest_source_layer_no_fit",
    "count": COUNT,
    "train_accuracy": sum(r["correct"] for r in train) / len(train),
    "heldout_accuracy": sum(r["correct"] for r in heldout) / len(heldout),
    "native_8b_full_dev_accuracy": baseline["accuracy"],
    "native_8b_heldout_accuracy": sum(baseline["results"][i]["correct"] for i in HELDOUT) / len(HELDOUT),
    "decode_tps": {
        "native_runs": native_tps,
        "transferred_runs": transfer_tps,
        "native_median": statistics.median(native_tps),
        "transferred_median": statistics.median(transfer_tps),
        "ratio": statistics.median(transfer_tps) / statistics.median(native_tps),
        "mapping_excluded": True,
        "tokens_per_run": 64,
    },
    "results": results,
}
OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
print("JCODE_CHECKPOINT " + json.dumps({"message": "nearest-layer arm complete", "heldout_accuracy": artifact["heldout_accuracy"], "tps_ratio": artifact["decode_tps"]["ratio"]}), flush=True)
