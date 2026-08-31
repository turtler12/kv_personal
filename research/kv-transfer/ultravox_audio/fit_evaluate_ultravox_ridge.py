from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file

from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache
from router.research.real_kv_transfer.layer_selection import LayerPairScore
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    fit_transfer_map,
    map_source_cache_to_target_cache,
    save_mapper_artifact,
)
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter

MODEL_PATH = str(Path.home() / "ultravox_campaign/patched-8b")
SOURCE_ROOT = Path(
    os.environ.get("SOURCE_ROOT", str(Path.home() / "ultravox_campaign/source-70b-openbookqa-dev"))
)
TARGET_ROOT = Path(
    os.environ.get("TARGET_ROOT", str(Path.home() / "ultravox_campaign/target-8b-openbookqa-dev"))
)
BASELINE_PATH = Path(
    os.environ.get(
        "BASELINE_PATH",
        str(Path.home() / "ultravox_campaign/target-8b-cache-capture.json"),
    )
)
OUT_ROOT = Path(os.environ.get("OUT_ROOT", str(Path.home() / "ultravox_campaign/ridge-arms")))
TRAIN_START = int(os.environ.get("TRAIN_START", "0"))
TRAIN_COUNT = int(os.environ.get("TRAIN_COUNT", "6"))
EVAL_START = int(os.environ.get("EVAL_START", "6"))
EVAL_COUNT = int(os.environ.get("EVAL_COUNT", "2"))
TRAIN_INDICES = tuple(range(TRAIN_START, TRAIN_START + TRAIN_COUNT))
EVAL_INDICES = tuple(range(EVAL_START, EVAL_START + EVAL_COUNT))
RIDGE_LAMBDA = float(os.environ.get("RIDGE_LAMBDA", "1.0"))
K = int(os.environ.get("K", "1"))
ARM = (
    f"normalized-k{K}-ridge-{RIDGE_LAMBDA:g}"
    f"-train{TRAIN_START}-{TRAIN_START + TRAIN_COUNT - 1}"
    f"-eval{EVAL_START}-{EVAL_START + EVAL_COUNT - 1}"
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT = OUT_ROOT / f"{ARM}.json"
MAPPER_PATH = OUT_ROOT / f"{ARM}.safetensors"


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def install_awq_transformers_compat() -> bool:
    """Restore the Transformers symbol expected by pinned AutoAWQ 0.2.9."""

    activations = transformers.activations
    if hasattr(activations, "PytorchGELUTanh"):
        return False
    if not hasattr(activations, "GELUTanh"):
        raise RuntimeError("Transformers exposes neither GELUTanh compatibility class")
    activations.PytorchGELUTanh = activations.GELUTanh
    return True


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def load_one(path: Path, layer_count: int, device: str):
    tensors = load_file(path)
    keys = torch.stack([tensors[f"layers.{i}.key_content"] for i in range(layer_count)]).to(device)
    values = torch.stack([tensors[f"layers.{i}.value"] for i in range(layer_count)]).to(device)
    boundary = tensors["boundary_token_id"].to(device)
    return keys, values, boundary


def load_concat(root: Path, layer_count: int, indices, device: str):
    keys = []
    values = []
    lengths = []
    for index in indices:
        k, v, _ = load_one(root / f"sample-{index:03d}.safetensors", layer_count, "cpu")
        keys.append(k)
        values.append(v)
        lengths.append(int(k.shape[-2]))
    return torch.cat(keys, dim=3).to(device), torch.cat(values, dim=3).to(device), lengths


def normalized_scores():
    scores = []
    for target in range(32):
        target_depth = target / 31
        for source in range(80):
            score = -abs(source / 79 - target_depth)
            scores.append(LayerPairScore(source, target, score, score, score))
    return tuple(scores)


def make_cache(layers):
    return create_dynamic_cache(tuple((layer.keys, layer.values) for layer in layers))


def rollout(model, tokenizer, layers, boundary, max_tokens=16):
    cache = make_cache(layers)
    prefix = int(layers[0].keys.shape[-2])
    token = boundary
    generated = []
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
        generated.append(int(token.item()))
        if int(token.item()) == tokenizer.eos_token_id:
            break
    torch.cuda.synchronize()
    return generated, time.perf_counter() - started


progress(5, f"loading paired content-space caches for {ARM}")
source_keys, source_values, source_lengths = load_concat(SOURCE_ROOT, 80, TRAIN_INDICES, "cuda:0")
target_keys, target_values, target_lengths = load_concat(TARGET_ROOT, 32, TRAIN_INDICES, "cuda:0")
if source_lengths != target_lengths:
    raise ValueError(f"source/target prefix lengths differ: {source_lengths} vs {target_lengths}")
progress(15, f"fitting {ARM} mapper")
torch.cuda.synchronize()
fit_started = time.perf_counter()
artifact = fit_transfer_map(
    source_keys,
    source_values,
    target_keys,
    target_values,
    layer_scores=normalized_scores(),
    k=K,
    ridge_lambda=RIDGE_LAMBDA,
    solve_dtype="float32",
    standardize=True,
    source_model_id="fixie-ai/ultravox-v0_5-llama-3_3-70b",
    source_revision="adbc4202680235e7d9b7666a5a6de3e666c36eec",
    target_model_id="fixie-ai/ultravox-v0_5-llama-3_1-8b",
    target_revision="94aa77f70ca548e669ea61f737e159b2fddbb7f7",
)
torch.cuda.synchronize()
fit_seconds = time.perf_counter() - fit_started
save_mapper_artifact(artifact, MAPPER_PATH)
del source_keys, source_values, target_keys, target_values
torch.cuda.empty_cache()
progress(65, "loading frozen Ultravox 8B decoder for held-out evaluation")
install_awq_transformers_compat()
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
for ordinal, index in enumerate(EVAL_INDICES):
    source_k, source_v, boundary = load_one(SOURCE_ROOT / f"sample-{index:03d}.safetensors", 80, "cuda:0")
    target_k, _target_v, target_boundary = load_one(TARGET_ROOT / f"sample-{index:03d}.safetensors", 32, "cuda:0")
    if int(boundary.item()) != int(target_boundary.item()) or source_k.shape[-2] != target_k.shape[-2]:
        raise ValueError(f"source/target boundary mismatch for sample {index}")
    source_layers = tuple(CacheLayer(source_k[layer], source_v[layer]) for layer in range(80))
    positions = torch.arange(source_k.shape[-2], device="cuda:0")
    torch.cuda.synchronize()
    map_started = time.perf_counter()
    mapped = map_source_cache_to_target_cache(
        source_layers,
        artifact,
        positions=positions,
        target_rope=adapter,
    )
    torch.cuda.synchronize()
    mapping_seconds = time.perf_counter() - map_started
    token_ids, decode_seconds = rollout(model, processor.tokenizer, mapped, boundary)
    output = processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    predicted = extract_choice(output)
    reference = baseline["results"][index]["reference"]
    results.append({
        "index": index,
        "reference": reference,
        "predicted": predicted,
        "correct": predicted == reference,
        "native_8b_predicted": baseline["results"][index]["predicted"],
        "native_8b_correct": baseline["results"][index]["correct"],
        "output": output,
        "token_ids": token_ids,
        "mapping_seconds": mapping_seconds,
        "decode_seconds": decode_seconds,
        "prefix_positions": int(source_k.shape[-2]),
    })
    del source_k, source_v, target_k, source_layers, mapped
    torch.cuda.empty_cache()
    progress(80 + 10 * (ordinal + 1), f"evaluated held-out cache {ordinal + 1}/{len(EVAL_INDICES)}")

artifact_json = {
    "arm": ARM,
    "train_indices": TRAIN_INDICES,
    "eval_indices": EVAL_INDICES,
    "fit_seconds": fit_seconds,
    "training_positions": sum(source_lengths),
    "mapper_path": str(MAPPER_PATH),
    "mapper_digest": artifact.digest(),
    "heldout_accuracy": sum(row["correct"] for row in results) / len(results),
    "native_8b_heldout_accuracy": sum(row["native_8b_correct"] for row in results) / len(results),
    "results": results,
}
OUTPUT.write_text(json.dumps(artifact_json, indent=2, sort_keys=True) + "\n")
print("JCODE_CHECKPOINT " + json.dumps({"message": f"{ARM} complete", "heldout_accuracy": artifact_json["heldout_accuracy"], "native": artifact_json["native_8b_heldout_accuracy"]}), flush=True)
