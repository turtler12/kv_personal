"""Use deterministic causal linear attention to give a Mini KV mapper full-prefix history."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.inkling_student_readout import StudentCorpus, objective
from scripts.inkling_temporal_global import Corpus, TemporalGlobal, batch_loss, fit


def attend(q, k, v, state, decays):
    """Evaluate blocks of equal length in parallel and carry exact decayed K⊗V sums."""
    n, heads, _ = q.shape
    block = min(64, n)
    chunks = n // block
    count = block * chunks
    qi, ki, vi = (t[:count].reshape(chunks, block, heads, -1).transpose(1, 2) for t in (q, k, v))
    pos = torch.arange(block, device=q.device)
    delta = pos[:, None] - pos[None, :]
    local_mask = (decays[:, None, None] ** delta.clamp_min(0)) * (delta >= 0)
    inplace_scores = (qi @ ki.transpose(-1, -2)) * local_mask
    within = inplace_scores @ vi
    decay_to_end = decays[:, None] ** (block - 1 - pos)
    adds = (ki * decay_to_end[None, :, :, None]).transpose(-1, -2) @ vi
    block_id = torch.arange(chunks, device=q.device)
    diff = block_id[:, None] - block_id[None, :] - 1
    block_weights = decays[:, None, None] ** (block * diff.clamp_min(0)) * (diff >= 0)
    start = torch.einsum("hij,jhdv->ihdv", block_weights, adds)
    start = start + (decays[None, :] ** (block * block_id[:, None]))[:, :, None, None] * state[None]
    outputs = within + (qi @ start) * (decays[:, None] ** (pos + 1))[None, :, :, None]
    end = adds[-1] + start[-1] * (decays**block)[:, None, None]
    outputs = outputs.transpose(1, 2).reshape(count, heads, -1)
    if count < n:
        last, end = attend(q[count:], k[count:], v[count:], end, decays)
        outputs = torch.cat((outputs, last))
    return outputs, end


class AssociativeGlobal(TemporalGlobal):
    heads, key_dim, val_dim = 4, 24, 24

    def __init__(self, dims, width, loc, inv, scale):
        super().__init__(dims, width, loc, inv, scale)
        self.assoc_proj = nn.Linear(width, self.heads * (2 * self.key_dim + self.val_dim + 1))
        self.assoc_out = nn.Linear(self.heads * self.val_dim, width, bias=False)
        nn.init.zeros_(self.assoc_out.weight)
        self.register_buffer("assoc_decay", torch.tensor([1.0, 0.999, 0.99, 0.94]))
        self.architecture = dict(
            architecture="causal-linear-attention-v1",
            heads=self.heads,
            key_dim=self.key_dim,
            value_dim=self.val_dim,
            decays=self.assoc_decay.tolist(),
            every_original_position=True,
        )

    def load_initial(self, state):
        if "assoc_decay" in state:
            self.load_state_dict(state)
        else:
            missing, unknown = self.load_state_dict(state, strict=False)
            assert not unknown and missing and all(k.startswith("assoc_") for k in missing)

    def memory(self, h, state=None):
        q, k, v, write = (
            self.assoc_proj(h).reshape(len(h), self.heads, -1).split([self.key_dim, self.key_dim, self.val_dim, 1], -1)
        )
        with torch.autocast(device_type=h.device.type, enabled=False):
            q = (q.float() * 2).softmax(-1)
            k = (k.float() * 2).softmax(-1) * (2 * write.float().sigmoid())
            v = F.pad(v.float(), (0, 1), value=1.0)
            if state is None:
                state = h.new_zeros(self.heads, self.key_dim, self.val_dim + 1, dtype=torch.float32)
            values = []
            for start in range(0, len(h), 1024):
                total, state = attend(
                    q[start : start + 1024], k[start : start + 1024], v[start : start + 1024], state, self.assoc_decay
                )
                values.append(total[..., :-1] / total[..., -1:].clamp_min(1e-7))
            output = torch.cat(values).flatten(1)
        return h + self.assoc_out(output), state

    def encode(self, x):
        return self.memory(super().encode(x))[0]

    def stream(self, x, history, state):
        # Only the three short residual mixers need the last 21 original tokens.
        h = super().encode(x)[history:]
        return self.memory(h, state)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("answers", "student_queries", "mass", "data", "queries", "priors", "base", "gold", "output"):
        p.add_argument(
            "--" + key.replace("_", "-"), type=Path, required=key not in ("answers", "student_queries", "mass")
        )
    p.add_argument("--student", action="store_true")
    p.add_argument("--initial", type=Path)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=1280)
    p.add_argument("--interval", type=int, default=128)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=62231)
    p.add_argument("--amp", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    fit(a, StudentCorpus if a.student else Corpus, objective if a.student else batch_loss, AssociativeGlobal)
