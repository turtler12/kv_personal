#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Generate 70B greedy teacher continuations from captured caches.

Loads the NF4 70B wrapper once, reconstructs each captured prefix cache
(re-applies RoPE to content-space keys), and decodes TEACH_TOKENS greedy
tokens. Output: JSON {index: [token ids]} per shard.
Env: START, COUNT, OUT (json path).
"""
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

import argparse as _argparse

from router.research.real_kv_transfer.modeling import apply_rope
from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import ModelSpec, _load_wrapper
from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
    SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION, SOURCE_MODEL, SOURCE_REVISION,
    install_awq_transformers_compatibility,
)

C = Path.home() / "ultravox_campaign"
START = int(os.environ["START"])
COUNT = int(os.environ["COUNT"])
OUT = Path(os.environ["OUT"])
TEACH_TOKENS = int(os.environ.get("TEACH_TOKENS", "64"))
ROOT = C / "source-70b-openbookqa-dev"

try:
    install_awq_transformers_compatibility()
except AttributeError:
    import transformers.activations as _act
    if not hasattr(_act, "PytorchGELUTanh"):
        _act.PytorchGELUTanh = _act.GELUTanh

spec = ModelSpec(SOURCE_MODEL, SOURCE_REVISION, SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION, "cuda:0")
load_args = _argparse.Namespace(local_files_only=True, attn_implementation="sdpa")
loaded = _load_wrapper(spec, torch=torch, source_quantization="nf4", args=load_args)
model = loaded.model
lm = model.language_model
rotary = lm.model.rotary_emb
print(json.dumps({"stage": "70B loaded"}), flush=True)

import transformers

teachers = {}
for n, index in enumerate(range(START, START + COUNT)):
    t = load_file(ROOT / f"sample-{index:03d}.safetensors")
    boundary = t["boundary_token_id"].to("cuda:0")
    prefix = int(t["layers.0.key_content"].shape[-2])
    positions = torch.arange(prefix, device="cuda:0", dtype=torch.long).unsqueeze(0)
    cache = transformers.DynamicCache()
    with torch.inference_mode():
        for i in range(80):
            ck = t[f"layers.{i}.key_content"].to("cuda:0")
            v = t[f"layers.{i}.value"].to("cuda:0")
            ref = torch.zeros((ck.shape[0], ck.shape[2], 1), device="cuda:0", dtype=ck.dtype)
            cos, sin = rotary(ref, positions)
            cache.update(apply_rope(ck, cos, sin), v, i)
        token = boundary
        ids = []
        for off in range(TEACH_TOKENS):
            pos = token.new_full((1,), prefix + off)
            out = lm(input_ids=token, past_key_values=cache, cache_position=pos,
                     position_ids=pos.unsqueeze(0), use_cache=True, return_dict=True)
            cache = out.past_key_values
            token = out.logits[..., -1, :].argmax(dim=-1, keepdim=True)
            ids.append(int(token.item()))
    teachers[index] = ids
    del cache, t
    torch.cuda.empty_cache()
    if (n + 1) % 8 == 0 or n + 1 == COUNT:
        print(json.dumps({"done": n + 1, "total": COUNT}), flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"teach_tokens": TEACH_TOKENS, "teachers": teachers}))
print("TEACHER_DONE", flush=True)
