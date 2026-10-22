"""Q35-S2RUN: the folded one-token masked GQA path of kvt.models.gqa._causal_attention vs transformers'
sdpa_attention_forward (repeat_kv) on random bf16 / fp32 tensors with a boolean and a float mask."""
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from kvt.models.gqa import _causal_attention

class M(torch.nn.Module):
    is_causal = True
    num_key_value_groups = 4
for dev in ("cpu", "cuda"):
    for dt in (torch.float32, torch.bfloat16):
        g = torch.Generator().manual_seed(0)
        B, Hk, G, W, D = 5, 4, 4, 333, 256
        q = torch.randn(B, Hk * G, 1, D, generator=g).to(dev, dt)
        k = torch.randn(B, Hk, W, D, generator=g).to(dev, dt)
        v = torch.randn(B, Hk, W, D, generator=g).to(dev, dt)
        lens = torch.tensor([10, 333, 1, 200, 50])
        mask = (torch.arange(W)[None] < lens[:, None])[:, None, None]
        for m in (mask, torch.where(mask, 0.0, float("-inf")).to(dt)):
            m = m.to(dev)
            want, _ = sdpa_attention_forward(M(), q, k, v, m, scaling=D ** -0.5)
            got, _ = _causal_attention(M(), q, k, v, m, scaling=D ** -0.5)
            err = (got.float() - want.float()).abs().max().item()
            print(dev, dt, m.dtype, tuple(got.shape), tuple(want.shape), "max abs err", err)
