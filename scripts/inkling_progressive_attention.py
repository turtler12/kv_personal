"""Layer-progressive causal cache residuals, initialized to a frozen single block."""

import torch
from torch import nn
from torch.nn import functional as F

from scripts.inkling_attention_aux_fit import GlobalAttentionAux


class IdentityAttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))
        for layer in (self.attn_out, self.ff[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, hidden):
        q, k, v = self.qkv(self.attn_norm(hidden)).reshape(len(hidden), 3, self.heads, -1).unbind(1)
        q, k, v = [value.transpose(0, 1).unsqueeze(0) for value in (q, k, v)]
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        hidden = hidden + self.attn_out(context.squeeze(0).transpose(0, 1).flatten(1))
        return hidden + self.ff(self.ff_norm(hidden))


class ProgressiveAttentionAux(GlobalAttentionAux):
    def __init__(self, dims, width, loc, inv, scale, anchor, heads=4):
        assert anchor in (5, 11, 17)
        super().__init__(dims, width, loc, inv, scale, heads=heads)
        self.anchor = anchor
        self.first_predicted_group = (anchor + 1) // 6
        self.stages = nn.ModuleDict(
            {str(group): IdentityAttentionBlock(width, heads) for group in range(self.first_predicted_group + 1, 8)}
        )

    def initialize_from_single(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) == {"stages." + name for name in self.stages.state_dict()}

    def encode(self, x):
        hidden = super().encode(x)
        levels = [hidden] * (self.first_predicted_group + 1)
        for group in range(self.first_predicted_group + 1, 8):
            hidden = self.stages[str(group)](hidden)
            levels.append(hidden)
        return torch.stack(levels)

    def correction(self, hidden, group, rank):
        return super().correction(hidden[group], group, rank)
