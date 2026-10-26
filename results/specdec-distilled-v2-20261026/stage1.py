#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""v2 stage-1: mixed-domain ridge fit.

Env: K, LAMBDA, OUT. Fits on OBQA 0-319 + MMSU 0-299 + sdqa 0-99 paired caches.
"""
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from router.research.real_kv_transfer.mapper import fit_transfer_map, save_mapper_artifact
from router.research.real_kv_transfer.layer_selection import LayerPairScore

C = Path.home() / "ultravox_campaign"
V2 = C / "specdec-v2"
K = int(os.environ.get("K", "2"))
LAM = float(os.environ.get("LAMBDA", "10"))
OUT = Path(os.environ["OUT"])

SETS = [
    (C / "source-70b-openbookqa-dev", C / "target-8b-openbookqa-dev", range(0, 320)),
    (V2 / "mmsu-src70", V2 / "mmsu-tgt8", range(0, 300)),
    (V2 / "sdqa-src70", V2 / "sdqa-tgt8", range(0, 100)),
]

def load_cat(kind_index):
    pieces_k, pieces_v = [], []
    for src_root, tgt_root, idxs in SETS:
        root = (src_root, tgt_root)[kind_index]
        layers = (80, 32)[kind_index]
        for i in idxs:
            f = root / f"sample-{i:03d}.safetensors"
            if not f.exists():
                continue
            t = load_file(f)
            pieces_k.append(torch.stack([t[f"layers.{l}.key_content"] for l in range(layers)]))
            pieces_v.append(torch.stack([t[f"layers.{l}.value"] for l in range(layers)]))
    k = torch.cat(pieces_k, dim=3).to("cuda:0")
    v = torch.cat(pieces_v, dim=3).to("cuda:0")
    return k, v

print(json.dumps({"stage": "loading mixed captures"}), flush=True)
sk, sv = load_cat(0)
tk, tv = load_cat(1)
print(json.dumps({"positions": int(sk.shape[-2])}), flush=True)

def scores():
    out = []
    for tgt in range(32):
        td = tgt / 31
        for src in range(80):
            s = -abs(src / 79 - td)
            out.append(LayerPairScore(src, tgt, s, s, s))
    return tuple(out)

t0 = time.time()
art = fit_transfer_map(
    sk, sv, tk, tv, layer_scores=scores(), k=K, ridge_lambda=LAM,
    solve_dtype="float32", standardize=True,
    source_model_id="fixie-ai/ultravox-v0_5-llama-3_3-70b",
    source_revision="adbc4202680235e7d9b7666a5a6de3e666c36eec",
    target_model_id="fixie-ai/ultravox-v0_5-llama-3_1-8b",
    target_revision="94aa77f70ca548e669ea61f737e159b2fddbb7f7",
)
save_mapper_artifact(art, OUT)
print(json.dumps({"fit_seconds": round(time.time()-t0, 1), "saved": str(OUT)}), flush=True)
print("STAGE1_DONE", flush=True)
