"""MlaDsaAdapter: GLM-4.7-Flash (glm4_moe_lite) and GLM-5.3 (glm_moe_dsa, FP8 native, DSA indexer). Slots
``rope_k`` (64, RoPE "half"), ``latent`` (512), ``index`` (128, partial RoPE, 21 layers, trainable=False); chunked
prefill with indexer bookkeeping, static MLA + indexer decode state, FP8 config fix-up and row chunking,
``transformers>=5.15`` asserted. Capability ATTENTION_SCORES only (absorbed queries, mass summed over heads ->
heads=1); engine ``padded``. Owner: agent B (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt.models.base import (
    AdapterKind,
    CacheSpec,
    Capability,
    DecodeState,
    ForwardOut,
    ModelAdapter,
    NativeCache,
    Placement,
    Slots,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

_OWNER = "agent B: kvt/models/mla_dsa.py"


class MlaDsaAdapter(ModelAdapter):
    capabilities: ClassVar[Capability] = Capability.ATTENTION_SCORES
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "mla_dsa"

    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        raise NotImplementedError(_OWNER)

    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> MlaDsaAdapter:
        raise NotImplementedError(_OWNER)

    def new_cache(self, batch: int = 1) -> NativeCache:
        raise NotImplementedError(_OWNER)

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        raise NotImplementedError(_OWNER)

    def prefill(self, ids: Tensor, *, cache: NativeCache | None = None, attention_mask: Tensor | None = None,
                position_ids: Tensor | None = None, logits_to_keep: int = 1) -> ForwardOut:
        raise NotImplementedError(_OWNER)

    def to_slots(self, cache: NativeCache, *, stride: int = 1) -> Slots:
        raise NotImplementedError(_OWNER)

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        raise NotImplementedError(_OWNER)

    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        raise NotImplementedError(_OWNER)

    def decoder_layers(self) -> list[nn.Module]:
        raise NotImplementedError(_OWNER)

    def grad_context(self) -> AbstractContextManager[None]:
        raise NotImplementedError(_OWNER)

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        raise NotImplementedError(_OWNER)

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        raise NotImplementedError(_OWNER)
