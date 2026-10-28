"""Where the bench loaders read their pinned inputs (``data/eval-raw/`` raw files, ``data/eval-hf-datasets/`` the HF
``datasets`` cache), and a tokenizer-keyed length cache. A missing file raises ``FileNotFoundError`` naming the pin:
eval steps never download. No eval item set depends on a tokenizer."""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.store.atomic import read_text

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["HF_PIN", "RAW_PIN", "hf_dataset", "parquet_rows", "parquet_url",
           "raw_file", "raw_json", "raw_text", "tokenizer_digest"]

RAW_PIN = "eval-raw"
HF_PIN = "eval-hf-datasets"


def raw_file(rel: str, pin: str = RAW_PIN) -> Path:
    """``<hot>/data/<pin>/<rel>`` (default the ``eval-raw`` pin); raises when the pin lacks it."""
    p = paths.hot(f"{paths.data_rel(pin)}/{rel}")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: data pin {pin!r} lacks {rel} (restore the pin; evals never fetch)")
    return p


def raw_text(rel: str, pin: str = RAW_PIN) -> str:
    return read_text(raw_file(rel, pin))


def raw_json(rel: str, pin: str = RAW_PIN) -> Any:
    return json.loads(raw_text(rel, pin))


def parquet_rows(rel: str, pin: str = RAW_PIN, columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Rows of a parquet file of the pin (default ``eval-raw``; pyarrow ``to_pylist``, file order)."""
    import pyarrow.parquet as pq

    return pq.read_table(raw_file(rel, pin), columns=list(columns) if columns else None).to_pylist()


def _hf_cache() -> str:
    return str(paths.hot(paths.data_rel(HF_PIN)))


def hf_dataset(dataset_id: str, *, name: str | None, split: str, revision: str) -> Sequence[Mapping[str, Any]]:
    """``datasets.load_dataset(dataset_id, name, split=, revision=)`` from the pinned datasets cache."""
    from datasets import load_dataset

    return load_dataset(dataset_id, name=name, split=split, revision=revision, cache_dir=_hf_cache())


def parquet_url(url: str, *, split: str) -> Sequence[Mapping[str, Any]]:
    """``load_dataset("parquet", data_files={split: url})`` from the pinned datasets cache."""
    from datasets import load_dataset

    return load_dataset("parquet", data_files={split: url}, split=split, cache_dir=_hf_cache())


# ------------------------------------------------------------------------------------------------- token counts
_DIGESTS: weakref.WeakKeyDictionary[object, str] = weakref.WeakKeyDictionary()


def tokenizer_digest(tok: PreTrainedTokenizerBase) -> str:
    """sha256 (16 hex) of the tokenizer's serialized backend: equal digests count tokens alike."""
    if tok not in _DIGESTS:
        backend = getattr(tok, "backend_tokenizer", None)
        if backend is not None:
            blob = backend.to_str()
        elif hasattr(tok, "get_vocab"):
            blob = json.dumps(sorted(tok.get_vocab().items()))
        else:  # a vocabulary-less stand-in (tests)
            blob = json.dumps([type(tok).__qualname__, getattr(tok, "vocab_size", None)])
        _DIGESTS[tok] = hashlib.sha256(blob.encode()).hexdigest()[:16]
    return _DIGESTS[tok]
