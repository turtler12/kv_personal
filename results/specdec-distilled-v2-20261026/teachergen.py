#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""v2 teacher generation: 70B greedy tokens + top-16 logits per step.

Env: ROOT (capture dir with sample-*.safetensors), START, COUNT, OUT,
TEACH_TOKENS (default 32). Output JSON:
{"teach_tokens": N, "teachers": {idx: {"ids": [...], "top_ids": [[16]...], "top_logits": [[16]...]}}}
"""
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

import argparse as _ap

from router.research.real_kv_transfer.modeling import apply_rope
from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import ModelSpec, _load_wrapper
from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
    SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION, SOURCE_MODEL, SOURCE_REVISION,
)
import transformers
import transformers.activations as _act
if not hasattr(_act, "PytorchGELUTanh"):
    _act.PytorchGELUTanh = _act.GELUTanh

ROOT = Path(os.environ["ROOT"])
START = int(os.environ["START"])
COUNT = int(os.environ["COUNT"])
OUT = Path(os.environ["OUT"])
TEACH = int(os.environ.get("TEACH_TOKENS", "32"))
TOPK = int(os.environ.get("TOPK", "16"))

spec = ModelSpec(SOURCE_MODEL, SOURCE_REVISION, SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION, "cuda:0")
load_args = _ap.Namespace(local_files_only=True, attn_implementation="sdpa")
loaded = _load_wrapper(spec, torch=torch, source_quantization="nf4", args=load_args)
lm = loaded.model.language_model
rotary = lm.model.rotary_emb
eos = loaded.processor.tokenizer.eos_token_id
print(json.dumps({"stage": "70B loaded"}), flush=True)

teachers = {}
done = 0
for index in range(START, START + COUNT):
    f = ROOT / f"sample-{index:03d}.safetensors"
    if not f.exists():
        continue
    t = load_file(f)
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
        ids, top_ids, top_logits = [], [], []
        for off in range(TEACH):
            pos = token.new_full((1,), prefix + off)
            out = lm(input_ids=token, past_key_values=cache, cache_position=pos,
                     position_ids=pos.unsqueeze(0), use_cache=True, return_dict=True)
            cache = out.past_key_values
            logits = out.logits[..., -1, :].float()
            tv, ti = torch.topk(logits[0], TOPK)
            token = ti[:1].unsqueeze(0)
            ids.append(int(token.item()))
            top_ids.append([int(x) for x in ti])
            top_logits.append([round(float(x), 4) for x in tv])
            if int(token.item()) == eos:
                break
    teachers[index] = {"ids": ids, "top_ids": top_ids, "top_logits": top_logits}
    del cache, t
    torch.cuda.empty_cache()
    done += 1
    if done % 10 == 0 or done == COUNT:
        print(json.dumps({"done": done, "total": COUNT}), flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"teach_tokens": TEACH, "topk": TOPK, "root": str(ROOT),
                           "teachers": teachers}))
print("TEACHER_DONE", flush=True)
