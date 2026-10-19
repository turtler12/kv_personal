"""GqaAdapter: Qwen3, Ministral3 / Mistral-Medium-3.5 (tf5 native ``ministral3``, text-only, FP8 streaming dequant +
weight key-prefix remap), ERNIE-4.5 (interleaved RoPE). Slots ``k`` / ``v``; capabilities ATTENTION_OUTPUT,
ATTENTION_SCORES, ATTENTION_PROBS; engine ``ring``. Owner: agent A (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt.models.base import (
    AdapterKind,
    AttnProbe,
    CacheSpec,
    Capability,
    DecodeState,
    ForwardOut,
    ModelAdapter,
    NativeCache,
    PerLayerTrace,
    Placement,
    Slots,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

_OWNER = "agent A: kvt/models/gqa.py"


class GqaAdapter(ModelAdapter):
    capabilities: ClassVar[Capability] = (Capability.ATTENTION_OUTPUT | Capability.ATTENTION_SCORES
                                          | Capability.ATTENTION_PROBS)
    engine: ClassVar[Literal["ring", "padded"]] = "ring"
    kind: ClassVar[AdapterKind] = "gqa"

    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        raise NotImplementedError(_OWNER)

    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> GqaAdapter:
        raise NotImplementedError(_OWNER)

    def new_cache(self, batch: int = 1) -> NativeCache:
        raise NotImplementedError(_OWNER)

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        raise NotImplementedError(_OWNER)

    def to_slots(self, cache: NativeCache, *, stride: int = 1) -> Slots:
        raise NotImplementedError(_OWNER)

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        raise NotImplementedError(_OWNER)

    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        raise NotImplementedError(_OWNER)

    def decoder_layers(self) -> list[nn.Module]:
        raise NotImplementedError(_OWNER)

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        raise NotImplementedError(_OWNER)

    def attention_probe(self, ids: Tensor, layers: Sequence[int], q_positions: Tensor) -> AttnProbe:
        raise NotImplementedError(_OWNER)

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        raise NotImplementedError(_OWNER)

    def per_layer_capture(self, layers: Sequence[int], *, attn_out: bool, attn_probs: bool,
                          hidden: bool) -> AbstractContextManager[PerLayerTrace]:
        raise NotImplementedError(_OWNER)
