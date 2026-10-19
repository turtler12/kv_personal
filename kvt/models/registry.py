"""Model lookup and loading: ``configs/models/<name>.toml`` -> :class:`ModelSpec` (``kvt.config.load``), the adapter
table (adapter kind -> class, imported lazily so CPU-only steps never import model code), the pinned HF config and
tokenizer, and ``load(spec, placement)``.

Files come from the model's own HF hub cache (``ModelSpec.hf_cache`` -> ``kvt.paths.weights_cache``); ``kvt weights``
fetches the checkpoint AND the ``tokenizer_id@tokenizer_revision`` tokenizer files into that cache. Tests and tools
pass ``cache_dir`` explicitly.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.load import load_model, load_models
from kvt.config.schema import ModelSpec, SpeedConfig
from kvt.models.base import AdapterKind, CacheSpec, ModelAdapter, Placement

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

ADAPTERS: dict[AdapterKind, str] = {"gqa": "kvt.models.gqa:GqaAdapter", "mla_dsa": "kvt.models.mla_dsa:MlaDsaAdapter"}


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

    return AutoTokenizer.from_pretrained(spec.tokenizer_id, revision=spec.tokenizer_revision,
                                         cache_dir=_cache(spec, cache_dir), local_files_only=local_files_only)


def resolve_prefill_chunk(spec: ModelSpec, speed: SpeedConfig) -> int | None:
    """``SpeedConfig.prefill_chunk`` (``"auto"`` = the model's recommended ``ModelSpec.prefill_chunk``)."""
    return spec.prefill_chunk if speed.prefill_chunk == "auto" else int(speed.prefill_chunk)


def load(spec: ModelSpec, placement: Placement, *, train: bool = False, speed: SpeedConfig) -> ModelAdapter:
    """Load ``spec`` over ``placement`` with its adapter (weights at the pinned revision)."""
    return adapter_class(spec.adapter).load(spec, placement, train=train,
                                            prefill_chunk=resolve_prefill_chunk(spec, speed))
