from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import transformers
from safetensors.torch import save_file

from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
    SOURCE_BACKBONE,
    SOURCE_BACKBONE_REVISION,
    SOURCE_MODEL,
    SOURCE_REVISION,
    ModelSpec,
    _load_wrapper,
)

MODEL_PATH = str(Path.home() / "ultravox_campaign/patched-70b")
DATA_PATH = Path.home() / "ultravox_campaign/data/openbookqa/test-00000-of-00001.parquet"
ROOT = Path(os.environ.get("ROOT", str(Path.home() / "ultravox_campaign/source-70b-openbookqa-dev")))
OUTPUT = Path(os.environ.get("OUTPUT", str(Path.home() / "ultravox_campaign/source-70b-openbookqa-dev.json")))
START = int(os.environ.get("START", "0"))
COUNT = int(os.environ.get("COUNT", "8"))
SOURCE_QUANTIZATION = os.environ.get("SOURCE_QUANTIZATION", "bf16")
MAX_NEW_TOKENS = 16
ROOT.mkdir(parents=True, exist_ok=True)


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def legacy(cache):
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def dynamic_clone(cache):
    cls = transformers.DynamicCache
    result = cls()
    for layer_index, (keys, values) in enumerate(legacy(cache)):
        result.update(keys.clone(), values.clone(), layer_index)
    return result


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def invert_rope(keys, cos, sin):
    cos = cos.unsqueeze(1).to(device=keys.device, dtype=keys.dtype)
    sin = sin.unsqueeze(1).to(device=keys.device, dtype=keys.dtype)
    return keys * cos - rotate_half(keys) * sin


def apply_rope(keys, cos, sin):
    cos = cos.unsqueeze(1).to(device=keys.device, dtype=keys.dtype)
    sin = sin.unsqueeze(1).to(device=keys.device, dtype=keys.dtype)
    return keys * cos + rotate_half(keys) * sin


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


progress(2, f"loading pinned Ultravox 70B with {SOURCE_QUANTIZATION} weights")
load_start = time.perf_counter()
if SOURCE_QUANTIZATION == "bf16":
    model = transformers.AutoModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="balanced",
        max_memory={0: "78GiB", 1: "78GiB", "cpu": "400GiB"},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    processor = transformers.AutoProcessor.from_pretrained(
        MODEL_PATH, trust_remote_code=True, local_files_only=True
    )
elif SOURCE_QUANTIZATION in {"nf4", "int8"}:
    load_args = argparse.Namespace(local_files_only=True, attn_implementation="sdpa")
    loaded = _load_wrapper(
        ModelSpec(
            SOURCE_MODEL,
            SOURCE_REVISION,
            SOURCE_BACKBONE,
            SOURCE_BACKBONE_REVISION,
            "cuda:0",
        ),
        torch=torch,
        source_quantization=SOURCE_QUANTIZATION,
        args=load_args,
    )
    model, processor = loaded.model, loaded.processor
else:
    raise ValueError("SOURCE_QUANTIZATION must be bf16, nf4, or int8")
load_seconds = time.perf_counter() - load_start
progress(55, "70B loaded; capturing real audio caches")

rows = pq.read_table(DATA_PATH).slice(START, COUNT).to_pylist()
turns = [
    {"role": "system", "content": "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D."},
    {"role": "user", "content": "<|audio|>"},
]
text = processor.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
rotary = model.language_model.model.rotary_emb
results = []
correct = 0
max_roundtrip_error = 0.0
for offset, row in enumerate(rows):
    index = START + offset
    audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    inputs = processor(text=text, audio=audio, sampling_rate=sr, return_tensors="pt")
    inputs = {k: v.to("cuda:0") if hasattr(v, "to") else v for k, v in inputs.items()}
    if "audio_values" in inputs:
        inputs["audio_values"] = inputs["audio_values"].to(model.dtype)
    seq = int(inputs["input_ids"].shape[-1])
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        full = model(**inputs, use_cache=True, return_dict=True)
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - started

    # Generate from the already-computed full prompt cache without re-running audio.
    cache = dynamic_clone(full.past_key_values)
    next_token = full.logits[..., -1, :].argmax(dim=-1, keepdim=True)
    generated = []
    for generation_offset in range(MAX_NEW_TOKENS):
        generated.append(int(next_token.item()))
        if (
            int(next_token.item()) == processor.tokenizer.eos_token_id
            or generation_offset + 1 == MAX_NEW_TOKENS
        ):
            break
        pos = next_token.new_full((1,), seq + generation_offset)
        with torch.inference_mode():
            out = model.language_model(
                input_ids=next_token,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
        cache = out.past_key_values
        next_token = out.logits[..., -1, :].argmax(dim=-1, keepdim=True)
    decoded = processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
    predicted = extract_choice(decoded)
    reference = row["reference"].strip().upper()
    correct += int(predicted == reference)

    # Keep only the transferable prefix and store source keys in RoPE-free content space.
    tensors = {}
    positions = torch.arange(seq - 1, device="cuda:0", dtype=torch.long).unsqueeze(0)
    for layer_index, (keys, values) in enumerate(legacy(full.past_key_values)):
        keys = keys[..., :-1, :]
        values = values[..., :-1, :]
        reference_tensor = torch.zeros((keys.shape[0], keys.shape[2], 1), device=keys.device, dtype=keys.dtype)
        with torch.inference_mode():
            cos, sin = rotary(reference_tensor, positions.to(keys.device))
            content_keys = invert_rope(keys, cos, sin)
            if layer_index == 0:
                restored = apply_rope(content_keys, cos, sin)
                max_roundtrip_error = max(max_roundtrip_error, float((restored.float() - keys.float()).abs().max().item()))
        tensors[f"layers.{layer_index}.key_content"] = content_keys.detach().cpu().contiguous()
        tensors[f"layers.{layer_index}.value"] = values.detach().cpu().contiguous()
    tensors["boundary_token_id"] = inputs["input_ids"][..., -1:].detach().cpu().contiguous()
    save_file(tensors, ROOT / f"sample-{index:03d}.safetensors", metadata={
        "source_model": "fixie-ai/ultravox-v0_5-llama-3_3-70b",
        "source_revision": "adbc4202680235e7d9b7666a5a6de3e666c36eec",
        "sequence_length": str(seq - 1),
        "sample_index": str(index),
        "key_space": "content_pre_rope",
        "source_quantization": SOURCE_QUANTIZATION,
    })
    results.append({
        "index": index,
        "reference": reference,
        "predicted": predicted,
        "correct": predicted == reference,
        "output": decoded,
        "input_positions": seq,
        "prefix_positions": seq - 1,
        "audio_seconds": float(len(audio) / sr),
        "prefill_seconds": prefill_seconds,
        "transcript": row["prompt"],
        "cache_file": str(ROOT / f"sample-{index:03d}.safetensors"),
    })
    del full, cache, tensors
    torch.cuda.empty_cache()
    progress(
        55 + int(43 * (offset + 1) / COUNT),
        f"captured 70B source cache {offset + 1}/{COUNT} (dataset index {index})",
    )

artifact = {
    "checkpoint": MODEL_PATH,
    "wrapper_revision": "adbc4202680235e7d9b7666a5a6de3e666c36eec",
    "runtime_backbone_revision": "7ced2d99aa416177f4a9b582bb1d7f6f45457e44",
    "source_quantization": SOURCE_QUANTIZATION,
    "dataset_revision": "b02edcef1330480be3a11bd6f7434ac32f05ad08",
    "count": COUNT,
    "start": START,
    "accuracy": correct / COUNT,
    "correct": correct,
    "load_seconds": load_seconds,
    "rope_roundtrip_max_abs_error": max_roundtrip_error,
    "device_map": {
        str(k): str(v)
        for k, v in getattr(
            model,
            "hf_device_map",
            getattr(model.language_model, "hf_device_map", {}),
        ).items()
    },
    "gpu_peak_bytes": [int(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())],
    "results": results,
}
OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
print("JCODE_CHECKPOINT " + json.dumps({"message": "70B source capture complete", "accuracy": artifact["accuracy"], "rope_error": max_roundtrip_error}), flush=True)
