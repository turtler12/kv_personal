"""Model lookup and loading: ``configs/models/<name>.toml`` -> :class:`ModelSpec` (``kvt.config.load``), the adapter
table (adapter kind -> class, imported lazily so CPU-only steps never import model code), the pinned HF config and
tokenizer, ``load(spec, placement)`` and the tokenizer fingerprint (:func:`tokenizer_fingerprint`; a source and a
receiver must share a tokenizer, DECISIONS #20).

Files come from the model's own HF hub cache (``ModelSpec.hf_cache`` -> ``kvt.paths.weights_cache``); ``kvt weights``
fetches the checkpoint AND the ``tokenizer_id@tokenizer_revision`` tokenizer files into that cache. Tests and tools
pass ``cache_dir`` explicitly.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.load import load_model, load_models
from kvt.config.schema import ModelSpec, SpeedConfig
from kvt.models.base import AdapterKind, CacheSpec, ModelAdapter, Placement

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

ADAPTERS: dict[AdapterKind, str] = {"gqa": "kvt.models.gqa:GqaAdapter", "mla_dsa": "kvt.models.mla_dsa:MlaDsaAdapter",
                                    "qwen3_5": "kvt.models.qwen3_5:Qwen35Adapter",
                                    "gemma4": "kvt.models.gemma4:Gemma4Adapter",
                                    "gemma4_kv": "kvt.models.gemma4:Gemma4KvAdapter"}
"""Adapter kind -> ``module:Class``. A new family is one line here (``ModelSpec.adapter`` names a key)."""


def model_spec(name: str, *, root: Path | None = None) -> ModelSpec:
    """``configs/models/<name>.toml`` (``root`` = another ``configs/`` dir)."""
    return load_model(name, root=root)


def model_specs(*, root: Path | None = None) -> dict[str, ModelSpec]:
    """Every model TOML, by name."""
    return load_models(root=root)


def adapter_class(kind: AdapterKind) -> type[ModelAdapter]:
    """The adapter class of ``kind`` (lazy import of its module)."""
    if kind not in ADAPTERS:
        raise KeyError(f"unknown adapter {kind!r} (known: {sorted(ADAPTERS)})")
    module, _, cls_name = ADAPTERS[kind].partition(":")
    cls = getattr(importlib.import_module(module), cls_name)
    if not (isinstance(cls, type) and issubclass(cls, ModelAdapter)) or cls.kind != kind:
        raise TypeError(f"{ADAPTERS[kind]} is not a ModelAdapter of kind {kind!r}")
    return cls


def _cache(spec: ModelSpec, cache_dir: Path | str | None) -> str:
    return str(paths.weights_cache(spec.hf_cache) if cache_dir is None else cache_dir)


def hf_config(spec: ModelSpec, *, cache_dir: Path | str | None = None, local_files_only: bool = False
              ) -> PretrainedConfig:
    """config.json at the pinned revision (CPU, no weights)."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(spec.hf_id, revision=spec.revision, cache_dir=_cache(spec, cache_dir),
                                      local_files_only=local_files_only)


def cache_spec(spec: ModelSpec, *, cache_dir: Path | str | None = None, local_files_only: bool = False) -> CacheSpec:
    """The slot geometry of ``spec`` (its adapter's ``cache_spec_for`` on the pinned config; asserts the geometry)."""
    cfg = hf_config(spec, cache_dir=cache_dir, local_files_only=local_files_only)
    return adapter_class(spec.adapter).cache_spec_for(spec, cfg)


def load_tokenizer(spec: ModelSpec, *, cache_dir: Path | str | None = None, local_files_only: bool = False
                   ) -> PreTrainedTokenizerBase:
    """The pinned tokenizer (``tokenizer_id@tokenizer_revision``) alone, without weights."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.tokenizer_id, revision=spec.tokenizer_revision,
                                        cache_dir=_cache(spec, cache_dir), local_files_only=local_files_only)
    tok.model_max_length = 1 << 30   # no "sequence length is longer than" warnings; kvt never truncates
    return tok


def resolve_prefill_chunk(spec: ModelSpec, speed: SpeedConfig) -> int | None:
    """``SpeedConfig.prefill_chunk`` (``"auto"`` = the model's recommended ``ModelSpec.prefill_chunk``)."""
    return spec.prefill_chunk if speed.prefill_chunk == "auto" else int(speed.prefill_chunk)


def load(spec: ModelSpec, placement: Placement, *, train: bool = False, speed: SpeedConfig) -> ModelAdapter:
    """Load ``spec`` over ``placement`` with its adapter (weights at the pinned revision). The SDPA backends of its
    GPUs are checked here (``kvt.models.base.sdpa_backends``), before any forward runs under autograd hooks or a CUDA
    graph capture."""
    import torch

    from kvt.models.base import sdpa_backends

    adapter = adapter_class(spec.adapter).load(spec, placement, train=train,
                                               prefill_chunk=resolve_prefill_chunk(spec, speed))
    for index in sorted({d.index or 0 for d in map(torch.device, adapter.layer_devices) if d.type == "cuda"}):
        sdpa_backends(index)
    return adapter


def tokenizer_fingerprint(tok: PreTrainedTokenizerBase) -> str:
    """sha256 (16 hex) of what decides a tokenizer's ids: the vocabulary (token -> id), the added tokens (id, content,
    special) and the backend's normalizer / pre-tokenizer / model / post-processor JSON. Two pins with equal
    fingerprints tokenize every text identically (the Qwen3 pairs use different repos for one tokenizer, so the pin
    names cannot be compared)."""
    from kvt.config.keys import h16

    backend = getattr(tok, "backend_tokenizer", None)
    pieces: dict[str, object] = {}
    if backend is not None:
        full = json.loads(backend.to_str())
        pieces = {k: full.get(k) for k in ("normalizer", "pre_tokenizer", "model", "post_processor")}
    added = sorted((int(i), str(t.content), bool(t.special)) for i, t in (tok.added_tokens_decoder or {}).items())
    vocab = sorted((str(t), int(i)) for t, i in tok.get_vocab().items())
    return h16({"vocab": vocab, "added": added, "backend": pieces})
