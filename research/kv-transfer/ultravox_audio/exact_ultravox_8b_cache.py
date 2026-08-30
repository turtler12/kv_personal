from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import transformers

MODEL_PATH = str(Path.home() / "ultravox_campaign/patched-8b")
DATA_PATH = Path.home() / "ultravox_campaign/data/openbookqa/test-00000-of-00001.parquet"
OUTPUT = Path.home() / "ultravox_campaign/exact-8b-cache-reinjection.json"
TOKENS = 8


def progress(percent: int, message: str) -> None:
    print("JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}), flush=True)


def legacy(cache):
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def dynamic(pairs):
    cls = transformers.DynamicCache
    if hasattr(cls, "from_legacy_cache"):
        return cls.from_legacy_cache(tuple(pairs))
    result = cls()
    for index, (keys, values) in enumerate(pairs):
        result.update(keys, values, index)
    return result


def clone_cache(cache, end=None):
    return dynamic(tuple((k[..., :end, :].clone(), v[..., :end, :].clone()) for k, v in legacy(cache)))


progress(5, "loading pinned Ultravox 8B for exact cache control")
model = transformers.AutoModel.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
).eval()
processor = transformers.AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
row = pq.read_table(DATA_PATH).slice(0, 1).to_pylist()[0]
audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False)
if audio.ndim == 2:
    audio = np.mean(audio, axis=1)
turns = [
    {"role": "system", "content": "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D."},
    {"role": "user", "content": "<|audio|>"},
]
text = processor.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
inputs = processor(text=text, audio=audio, sampling_rate=sr, return_tensors="pt")
inputs = {k: v.to("cuda:0") if hasattr(v, "to") else v for k, v in inputs.items()}
if "audio_values" in inputs:
    inputs["audio_values"] = inputs["audio_values"].to(model.dtype)
seq = int(inputs["input_ids"].shape[-1])

progress(70, "running native generation and cache reinjection")
with torch.inference_mode():
    native = model.generate(**inputs, do_sample=False, max_new_tokens=TOKENS)
    full = model(**inputs, use_cache=True, return_dict=True)

prefix_cache = clone_cache(full.past_key_values, end=-1)
boundary = inputs["input_ids"][..., -1:]
pos = boundary.new_full((1,), seq - 1)
with torch.inference_mode():
    boundary_out = model.language_model(
        input_ids=boundary,
        past_key_values=prefix_cache,
        cache_position=pos,
        position_ids=pos.unsqueeze(0),
        use_cache=True,
        return_dict=True,
    )
max_logit_error = float((full.logits[..., -1, :].float() - boundary_out.logits[..., -1, :].float()).abs().max().item())
mean_logit_error = float((full.logits[..., -1, :].float() - boundary_out.logits[..., -1, :].float()).abs().mean().item())

generated = []
next_token = boundary_out.logits[..., -1, :].argmax(dim=-1, keepdim=True)
cache = boundary_out.past_key_values
for offset in range(TOKENS):
    token_id = int(next_token.item())
    generated.append(token_id)
    if token_id == processor.tokenizer.eos_token_id or offset + 1 == TOKENS:
        break
    p = next_token.new_full((1,), seq + offset)
    with torch.inference_mode():
        out = model.language_model(
            input_ids=next_token,
            past_key_values=cache,
            cache_position=p,
            position_ids=p.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )
    cache = out.past_key_values
    next_token = out.logits[..., -1, :].argmax(dim=-1, keepdim=True)

native_ids = [int(x) for x in native[0, seq:].cpu().tolist()]
artifact = {
    "sample_index": 0,
    "input_positions": seq,
    "reference": row["reference"],
    "max_abs_logit_error": max_logit_error,
    "mean_abs_logit_error": mean_logit_error,
    "native_token_ids": native_ids,
    "reinjected_token_ids": generated,
    "tokens_exact_match": generated == native_ids,
    "native_output": processor.tokenizer.decode(native_ids, skip_special_tokens=True),
    "reinjected_output": processor.tokenizer.decode(generated, skip_special_tokens=True),
    "cache_layers": len(legacy(full.past_key_values)),
    "cache_shape_layer_0": list(legacy(full.past_key_values)[0][0].shape),
}
OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
if not artifact["tokens_exact_match"]:
    raise SystemExit("exact cache reinjection control failed token identity")
print("JCODE_CHECKPOINT " + json.dumps({"message": "exact 8B cache reinjection passed", "max_abs_logit_error": max_logit_error, "output": artifact["reinjected_output"]}), flush=True)
