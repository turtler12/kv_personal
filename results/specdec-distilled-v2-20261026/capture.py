#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""v2 unified capture: 70B-NF4 or 8B-BF16 content-space prefix caches.

Env: MODEL=70b|8b, DATA_PATH, ROOT (output dir), START, COUNT, PROMPT_STYLE=mc|open,
SUMMARY (json path). Cache format matches v1 capture scripts:
layers.{i}.key_content (RoPE-stripped), layers.{i}.value, boundary_token_id.
"""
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
from safetensors.torch import save_file

import argparse as _ap

from router.research.real_kv_transfer.modeling import invert_rope, apply_rope
from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import ModelSpec, _load_wrapper
from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
    DRAFT_BACKBONE, DRAFT_BACKBONE_REVISION, DRAFT_MODEL, DRAFT_REVISION,
    SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION, SOURCE_MODEL, SOURCE_REVISION,
)
import transformers
import transformers.activations as _act
if not hasattr(_act, "PytorchGELUTanh"):
    _act.PytorchGELUTanh = _act.GELUTanh

MODEL = os.environ["MODEL"]
DATA_PATH = Path(os.environ["DATA_PATH"])
ROOT = Path(os.environ["ROOT"])
START = int(os.environ.get("START", "0"))
COUNT = int(os.environ.get("COUNT", "8"))
PROMPT_STYLE = os.environ.get("PROMPT_STYLE", "mc")
SUMMARY = Path(os.environ.get("SUMMARY", str(ROOT) + f"-summary-{START}.json"))
ROOT.mkdir(parents=True, exist_ok=True)

if MODEL == "70b":
    spec = ModelSpec(SOURCE_MODEL, SOURCE_REVISION, SOURCE_BACKBONE,
                     SOURCE_BACKBONE_REVISION, "cuda:0")
    quant = "nf4"
    layers = 80
else:
    spec = ModelSpec(DRAFT_MODEL, DRAFT_REVISION, DRAFT_BACKBONE,
                     DRAFT_BACKBONE_REVISION, "cuda:0")
    quant = None
    layers = 32

load_args = _ap.Namespace(local_files_only=True, attn_implementation="sdpa")
loaded = _load_wrapper(spec, torch=torch, source_quantization=quant, args=load_args)
model, processor = loaded.model, loaded.processor
lm = model.language_model
rotary = lm.model.rotary_emb
tok = processor.tokenizer

if PROMPT_STYLE == "mc":
    system = "Answer the spoken multiple-choice question with only the option letter: A, B, C, or D."
else:
    system = "Answer the spoken question directly and concisely."
turns = [{"role": "system", "content": system}, {"role": "user", "content": "<|audio|>"}]
text = tok.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)

rows = pq.read_table(DATA_PATH).slice(START, COUNT).to_pylist()
print(json.dumps({"stage": f"{MODEL} loaded; capturing {len(rows)}"}), flush=True)

def extract_choice(s):
    m = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", s.strip().upper())
    return m.group(1) if m else None

results = []
for off, row in enumerate(rows):
    index = START + off
    audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    inputs = processor(text=text, audio=audio, sampling_rate=sr, return_tensors="pt")
    inputs = {k: (v.to("cuda:0") if hasattr(v, "to") else v) for k, v in inputs.items()}
    if "audio_values" in inputs:
        inputs["audio_values"] = inputs["audio_values"].to(model.dtype)
    seq = int(inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        full = model(**inputs, use_cache=True, return_dict=True)
    # greedy answer for baseline bookkeeping (short)
    cache = transformers.DynamicCache()
    for li, (k, v) in enumerate(full.past_key_values.to_legacy_cache()
                                if hasattr(full.past_key_values, "to_legacy_cache")
                                else [(l.keys, l.values) for l in full.past_key_values.layers]):
        cache.update(k.clone(), v.clone(), li)
    nt = full.logits[..., -1, :].argmax(dim=-1, keepdim=True)
    gen = []
    with torch.inference_mode():
        for g in range(16):
            gen.append(int(nt.item()))
            if int(nt.item()) == tok.eos_token_id or g == 15:
                break
            pos = nt.new_full((1,), seq + g)
            o = lm(input_ids=nt, past_key_values=cache, cache_position=pos,
                   position_ids=pos.unsqueeze(0), use_cache=True, return_dict=True)
            cache = o.past_key_values
            nt = o.logits[..., -1, :].argmax(dim=-1, keepdim=True)
    out_text = tok.decode(gen, skip_special_tokens=True).strip()
    reference = str(row.get("reference", "")).strip() or None

    tensors = {}
    positions = torch.arange(seq - 1, device="cuda:0", dtype=torch.long).unsqueeze(0)
    legacy = (full.past_key_values.to_legacy_cache()
              if hasattr(full.past_key_values, "to_legacy_cache")
              else [(l.keys, l.values) for l in full.past_key_values.layers])
    with torch.inference_mode():
        for li, (keys, values) in enumerate(legacy):
            keys = keys[..., :-1, :]
            values = values[..., :-1, :]
            ref_t = torch.zeros((keys.shape[0], keys.shape[2], 1), device=keys.device, dtype=keys.dtype)
            cos, sin = rotary(ref_t, positions.to(keys.device))
            tensors[f"layers.{li}.key_content"] = invert_rope(keys, cos, sin).cpu().contiguous()
            tensors[f"layers.{li}.value"] = values.cpu().contiguous()
    tensors["boundary_token_id"] = inputs["input_ids"][..., -1:].cpu().contiguous()
    save_file(tensors, ROOT / f"sample-{index:03d}.safetensors",
              metadata={"model": MODEL, "prompt_style": PROMPT_STYLE,
                        "sequence_length": str(seq - 1), "sample_index": str(index)})
    results.append({"index": index, "reference": reference,
                    "predicted": extract_choice(out_text) if PROMPT_STYLE == "mc" else None,
                    "output": out_text, "prefix_positions": seq - 1})
    del full, cache, tensors
    torch.cuda.empty_cache()
    if (off + 1) % 10 == 0 or off + 1 == len(rows):
        print(json.dumps({"done": off + 1, "total": len(rows)}), flush=True)

SUMMARY.parent.mkdir(parents=True, exist_ok=True)
SUMMARY.write_text(json.dumps({"model": MODEL, "data": str(DATA_PATH),
                               "prompt_style": PROMPT_STYLE, "results": results}))
print("CAPTURE_DONE", flush=True)
