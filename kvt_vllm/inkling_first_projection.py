"""CPU reconstruction of Mini visit0 pre-attention K/V; not a transformer block."""

import torch
from safetensors import safe_open

NAMES = ("attn_norm.weight", "attn.wk_dv.weight", "attn.wv_dv.weight", "attn.k_sconv.weight", "attn.v_sconv.weight")


def load_weights(model):
    with safe_open(model / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as source:
        values = {name: source.get_tensor("model.llm.layers.0." + name) for name in NAMES}
    assert all(v.dtype == torch.bfloat16 for v in values.values())
    return values


@torch.inference_mode()
def reconstruct(embedding, weights):
    assert embedding.device.type == "cpu" and embedding.dtype == torch.bfloat16 and embedding.shape[1] == 2304
    x = embedding.float()
    x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weights["attn_norm.weight"].float()).bfloat16()
    raw, cache = {}, {}
    for kind in ("k", "v"):
        z = (x @ weights[f"attn.w{kind}_dv.weight"].T).bfloat16()
        raw[kind] = z
        taps = weights[f"attn.{kind}_sconv.weight"][:, 0].float()
        acc = torch.zeros_like(z, dtype=torch.float32)
        for i in range(4):
            lag = 3 - i
            if lag:
                acc[lag:].add_(z[:-lag].float() * taps[:, i])
            else:
                acc.add_(z.float() * taps[:, i])
        y = ((acc + z.float()) * (5**-0.5)).bfloat16().float().view(len(z), 8, 128)
        norm = y.square().sum(-1, keepdim=True)
        if kind == "v":
            y = y * torch.rsqrt(norm / 128 + 1e-6)
        else:
            y = y * ((22.627416997969522 / (torch.sqrt(norm) + 1e-6)).clamp(max=1))
        cache[kind] = y.bfloat16().flatten(1)
    return cache, raw
