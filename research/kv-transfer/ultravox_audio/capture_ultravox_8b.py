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
import transformers
from safetensors.torch import save_file

MODEL_PATH = str(Path.home() / "ultravox_campaign/patched-8b")
DATA_PATH = Path.home() / "ultravox_campaign/data/openbookqa/test-00000-of-00001.parquet"
ROOT = Path.home() / "ultravox_campaign/target-8b-openbookqa-dev"
OUTPUT = Path.home() / "ultravox_campaign/target-8b-cache-capture.json"
START = int(os.environ.get("START", "0"))
COUNT = int(os.environ.get("COUNT", "8"))
ROOT.mkdir(parents=True, exist_ok=True)
MAX_NEW_TOKENS = 16


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def legacy(cache):
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def dynamic_clone(cache):
    result = transformers.DynamicCache()
    for layer_index, (keys, values) in enumerate(legacy(cache)):
        result.update(keys.clone(), values.clone(), layer_index)
    return result


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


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


progress(5, "loading pinned Ultravox 8B for target cache capture")
model = transformers.AutoModel.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
).eval()
processor = transformers.AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
rows = pq.read_table(DATA_PATH).slice(START, COUNT).to_pylist()
turns = [
    {"role": "system", "content": "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D."},
    {"role": "user", "content": "<|audio|>"},
]
text = processor.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
rotary = model.language_model.model.rotary_emb
results = []
max_roundtrip_error = 0.0
correct = 0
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
    with torch.inference_mode():
        full = model(**inputs, use_cache=True, return_dict=True)
    cache = dynamic_clone(full.past_key_values)
    next_token = full.logits[..., -1, :].argmax(dim=-1, keepdim=True)
    generated = []
    for generation_offset in range(MAX_NEW_TOKENS):
        token_id = int(next_token.item())
        generated.append(token_id)
        if token_id == processor.tokenizer.eos_token_id or generation_offset + 1 == MAX_NEW_TOKENS:
            break
        position = next_token.new_full((1,), seq + generation_offset)
        with torch.inference_mode():
            output = model.language_model(
                input_ids=next_token,
                past_key_values=cache,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
        cache = output.past_key_values
        next_token = output.logits[..., -1, :].argmax(dim=-1, keepdim=True)
    decoded = processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
    predicted = extract_choice(decoded)
    reference = row["reference"].strip().upper()
    correct += int(predicted == reference)
    positions = torch.arange(seq - 1, device="cuda:0", dtype=torch.long).unsqueeze(0)
    tensors = {}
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
    path = ROOT / f"sample-{index:03d}.safetensors"
    save_file(tensors, path, metadata={
        "target_model": "fixie-ai/ultravox-v0_5-llama-3_1-8b",
        "target_revision": "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
        "sequence_length": str(seq - 1),
        "sample_index": str(index),
        "key_space": "content_pre_rope",
    })
    results.append(
        {
            "index": index,
            "prefix_positions": seq - 1,
            "reference": reference,
            "predicted": predicted,
            "correct": predicted == reference,
            "output": decoded,
            "token_ids": generated,
            "cache_file": str(path),
        }
    )
    del full, cache, tensors
    torch.cuda.empty_cache()
    progress(
        15 + int(80 * (offset + 1) / COUNT),
        f"captured native 8B target cache {offset + 1}/{COUNT} (dataset index {index})",
    )

artifact = {
    "count": COUNT,
    "start": START,
    "correct": correct,
    "accuracy": correct / COUNT,
    "wrapper_revision": "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
    "runtime_backbone_revision": "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
    "rope_roundtrip_max_abs_error": max_roundtrip_error,
    "results": results,
}
OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
print("JCODE_CHECKPOINT " + json.dumps({"message": "8B target cache capture complete", "rope_error": max_roundtrip_error}), flush=True)
