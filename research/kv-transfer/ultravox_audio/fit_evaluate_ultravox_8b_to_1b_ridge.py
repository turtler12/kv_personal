from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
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
from router.research.real_kv_transfer.ultravox_pairs import (
    default_capture_root,
    default_capture_summary,
    default_model_path,
    select_pair,
    validate_cache_tensor_geometry,
    validate_capture_metadata,
    validate_local_model_pin,
    validate_runtime_geometry,
)

PAIR = select_pair()
MODEL_PATH = Path(os.environ.get("ULTRAVOX_TARGET_MODEL_PATH", default_model_path(PAIR, "target")))
SOURCE_ROOT = Path(os.environ.get("ULTRAVOX_SOURCE_CAPTURE_ROOT", default_capture_root(PAIR, "source")))
TARGET_ROOT = Path(os.environ.get("ULTRAVOX_TARGET_CAPTURE_ROOT", default_capture_root(PAIR, "target")))
BASELINE_PATH = Path(
    os.environ.get(
        "BASELINE_PATH",
        str(default_capture_summary(PAIR, "target")),
    )
)
OUT_ROOT = Path(
    os.environ.get(
        "ULTRAVOX_RIDGE_ROOT",
        Path.home() / "ultravox_campaign" / ("8b-to-1b-ridge-arms" if PAIR.key == "v05" else "v03/8b-to-1b-ridge-arms"),
    )
)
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


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def load_one(path: Path, pin, device: str):
    with safe_open(path, framework="pt", device="cpu") as handle:
        fingerprint = validate_capture_metadata(handle.metadata() or {}, PAIR, pin.role)
    tensors = load_file(path)
    keys = torch.stack([tensors[f"layers.{i}.key_content"] for i in range(pin.geometry.layers)]).to(device)
    values = torch.stack([tensors[f"layers.{i}.value"] for i in range(pin.geometry.layers)]).to(device)
    boundary = tensors["boundary_token_id"].to(device)
    prefix_tokens = tensors.get("prefix_token_ids")
    if PAIR.key != "v05" and prefix_tokens is None:
        raise ValueError(f"{path}: v0.3 capture lacks exact prefix_token_ids")
    validate_cache_tensor_geometry(keys, values, pin)
    return keys, values, boundary, fingerprint, prefix_tokens


def load_concat(root: Path, pin, indices, device: str):
    keys = []
    values = []
    lengths = []
    prefixes = []
    fingerprints = set()
    for index in indices:
        k, v, _, fingerprint, prefix_tokens = load_one(
            root / f"sample-{index:03d}.safetensors", pin, "cpu"
        )
        keys.append(k)
        values.append(v)
        lengths.append(int(k.shape[-2]))
        fingerprints.add(fingerprint)
        prefixes.append(prefix_tokens)
    if len(fingerprints) != 1:
        raise ValueError(f"{pin.role} captures use inconsistent tokenizer fingerprints")
    return (
        torch.cat(keys, dim=3).to(device),
        torch.cat(values, dim=3).to(device),
        lengths,
        fingerprints.pop(),
        prefixes,
    )


def normalized_scores():
    scores = []
    for target in range(PAIR.target.geometry.layers):
        target_depth = target / (PAIR.target.geometry.layers - 1)
        for source in range(PAIR.source.geometry.layers):
            score = -abs(source / (PAIR.source.geometry.layers - 1) - target_depth)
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
source_keys, source_values, source_lengths, source_tokenizer, source_prefixes = load_concat(SOURCE_ROOT, PAIR.source, TRAIN_INDICES, "cuda:0")
target_keys, target_values, target_lengths, target_tokenizer, target_prefixes = load_concat(TARGET_ROOT, PAIR.target, TRAIN_INDICES, "cuda:0")
if source_lengths != target_lengths:
    raise ValueError(f"source/target prefix lengths differ: {source_lengths} vs {target_lengths}")
if source_tokenizer != target_tokenizer:
    raise ValueError("source and target captures do not have identical tokenizers")
for ordinal, (source_prefix, target_prefix) in enumerate(zip(source_prefixes, target_prefixes, strict=True)):
    if source_prefix is not None and not torch.equal(source_prefix, target_prefix):
        raise ValueError(f"source and target prefix token IDs differ for training item {ordinal}")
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
    source_model_id=PAIR.source.model_id,
    source_revision=PAIR.source.revision,
    target_model_id=PAIR.target.model_id,
    target_revision=PAIR.target.revision,
)
artifact.metadata.update(
    {
        "ultravox_pair": PAIR.key,
        "tokenizer_fingerprint": target_tokenizer or "legacy-v05-unrecorded",
        "greedy_alignment": "exact-prefix-token-ids",
    }
)
torch.cuda.synchronize()
fit_seconds = time.perf_counter() - fit_started
save_mapper_artifact(artifact, MAPPER_PATH)
del source_keys, source_values, target_keys, target_values
torch.cuda.empty_cache()
progress(65, "loading frozen Ultravox 1B decoder for held-out evaluation")
if PAIR.key != "v05":
    validate_local_model_pin(MODEL_PATH, PAIR.target)
model = transformers.AutoModel.from_pretrained(
    str(MODEL_PATH),
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
).eval()
processor = transformers.AutoProcessor.from_pretrained(str(MODEL_PATH), trust_remote_code=True, local_files_only=True)
runtime_tokenizer = validate_runtime_geometry(model, processor.tokenizer, PAIR.target)
if target_tokenizer is not None and runtime_tokenizer != target_tokenizer:
    raise ValueError("loaded target tokenizer differs from target captures")
adapter = QwenRotaryAdapter(model.language_model)
baseline = json.loads(BASELINE_PATH.read_text())
if baseline.get("wrapper_revision") != PAIR.target.revision:
    raise ValueError("native target baseline has the wrong wrapper revision")
if baseline.get("pair", "v05") != PAIR.key:
    raise ValueError("native target baseline belongs to a different model pair")
if PAIR.key != "v05" and baseline.get("wrapper_model_id") != PAIR.target.model_id:
    raise ValueError("native target baseline has the wrong wrapper model ID")
results = []
for ordinal, index in enumerate(EVAL_INDICES):
    source_k, source_v, boundary, source_fp, source_prefix = load_one(SOURCE_ROOT / f"sample-{index:03d}.safetensors", PAIR.source, "cuda:0")
    target_k, _target_v, target_boundary, target_fp, target_prefix = load_one(TARGET_ROOT / f"sample-{index:03d}.safetensors", PAIR.target, "cuda:0")
    if int(boundary.item()) != int(target_boundary.item()) or source_k.shape[-2] != target_k.shape[-2]:
        raise ValueError(f"source/target boundary mismatch for sample {index}")
    if source_fp != target_fp or (target_fp is not None and target_fp != runtime_tokenizer):
        raise ValueError(f"source/target/runtime tokenizer mismatch for sample {index}")
    if source_prefix is not None and not torch.equal(source_prefix, target_prefix):
        raise ValueError(f"source/target prefix token IDs differ for sample {index}")
    source_layers = tuple(CacheLayer(source_k[layer], source_v[layer]) for layer in range(PAIR.source.geometry.layers))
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
        "native_1b_predicted": baseline["results"][index]["predicted"],
        "native_1b_correct": baseline["results"][index]["correct"],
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
    "pair": PAIR.key,
    "source_pin": PAIR.source.pin,
    "target_pin": PAIR.target.pin,
    "tokenizer_fingerprint": runtime_tokenizer,
    "train_indices": TRAIN_INDICES,
    "eval_indices": EVAL_INDICES,
    "fit_seconds": fit_seconds,
    "training_positions": sum(source_lengths),
    "mapper_path": str(MAPPER_PATH),
    "mapper_digest": artifact.digest(),
    "heldout_accuracy": sum(row["correct"] for row in results) / len(results),
    "native_1b_heldout_accuracy": sum(row["native_1b_correct"] for row in results) / len(results),
    "results": results,
}
OUTPUT.write_text(json.dumps(artifact_json, indent=2, sort_keys=True) + "\n")
print("JCODE_CHECKPOINT " + json.dumps({"message": f"{ARM} complete", "heldout_accuracy": artifact_json["heldout_accuracy"], "native_1b": artifact_json["native_1b_heldout_accuracy"]}), flush=True)
