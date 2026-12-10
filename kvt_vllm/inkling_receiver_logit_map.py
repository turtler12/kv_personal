"""Apply fixed receiver-calibrated gains without changing frozen GEMM rounding."""

import json

import torch

from kvt_vllm.inkling_grid_memory import features
from kvt_vllm.inkling_transfer import file_digest


def load_gains(directory, checkpoint_index_sha256):
    summary = json.loads((directory / "summary.json").read_text())
    path = directory / "gains.json"
    assert summary["complete"] and summary["gains_sha256"] == file_digest(path)
    obj = json.loads(path.read_text())
    assert obj["fit_only"] and obj["checkpoint_index_sha256"] == checkpoint_index_sha256
    gains = torch.tensor(obj["gains"], dtype=torch.float32)
    assert gains.shape == (8, 2) and torch.isfinite(gains).all() and (gains >= 0).all() and (gains <= 2).all()
    return gains


def apply_gains(tokens, kv, head, k_map, v_map, gains):
    assert gains.shape == (2,) and torch.isfinite(gains).all() and (gains >= 0).all() and (gains <= 2).all()
    x = features(tokens, kv)
    out = kv.float().clone()
    # Scale the correction after GEMM. Folding gains into W can alter FP32
    # reduction rounding, and interpolation of already-rounded caches is different.
    out[head:, 0] += (x[head:] @ k_map.float()) * gains[0]
    out[head:, 1] += (x[head:] @ v_map.float()) * gains[1]
    return out.bfloat16()
