"""Absorbed-MLA decode attention (queries projected into the latent space with W_uk, attention over [T, 512 + 64],
output through W_uv; FP8 activation fake-quant reproduced). Used by MlaDsaAdapter's decode state.
Owner: agent B (phase 2). STUB."""

from __future__ import annotations

from torch import Tensor, nn

_OWNER = "agent B: kvt/models/mla_absorb.py"


def install_absorbed_decode(model: nn.Module) -> None:
    raise NotImplementedError(_OWNER)


def absorbed_attention(attn: nn.Module, hidden: Tensor, latent: Tensor, rope_k: Tensor, positions: Tensor,
                       mask: Tensor | None) -> Tensor:
    """One decode step of one attention module over the static latent / rope-key buffers -> [B, 1, d_model]."""
    raise NotImplementedError(_OWNER)
