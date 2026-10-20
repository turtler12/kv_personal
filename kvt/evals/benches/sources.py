"""Where the bench loaders read their pinned inputs, and the filter-tokenizer length cache.

Two declared data pins (SCHEMAS.md section 13; restored to hot before an eval step, never fetched by it):

* ``data/eval-raw/``: raw files in the old ``$HF_HOME/kvt-raw`` layout (BAMBOO jsonl, LongBench v2 ``data.json``,
  ZebraLogic / MATH-500 files under ``reason/<repo>/<rev12>/``, the QMSum release, the frozen DevEval / BCB eval
  files, the task-split files ``taskdata/<bench>-v1.json``).
* ``data/eval-hf-datasets/``: the ``datasets`` cache of the HF-hosted benches (HellaSwag, PIQA, ARC, QuALITY,
  ContractNLI and LongHealth parquet), read with ``load_dataset`` at the pinned revisions exactly as the old loaders
  did (row order defines the item ids).

A missing file raises ``FileNotFoundError`` naming the pin: eval steps never download. Item-length filters count
tokens with ONE pinned tokenizer for every pair (:func:`filter_tokenizer`: ``globals [items].filter_tokenizer``, the
ModelSpec whose tokenizer revision pins it; critic #13); counts are cached in ``_hot/tokcache`` under the tokenizer's
content digest.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.store.atomic import read_text, write_text_atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import GlobalsConfig

__all__ = ["HF_PIN", "RAW_PIN", "count_tokens", "filter_tokenizer", "hf_dataset", "parquet_rows", "parquet_url",
           "raw_file", "raw_json", "raw_text", "tokenizer_digest"]

RAW_PIN = "eval-raw"
HF_PIN = "eval-hf-datasets"


def raw_file(rel: str) -> Path:
    """``<hot>/data/eval-raw/<rel>``; raises when the pin lacks it."""
    p = paths.hot(f"{paths.data_rel(RAW_PIN)}/{rel}")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: data pin {RAW_PIN!r} lacks {rel} (restore the pin; evals never fetch)")
    return p


def raw_text(rel: str) -> str:
    return read_text(raw_file(rel))


def raw_json(rel: str) -> Any:
    return json.loads(raw_text(rel))


def parquet_rows(rel: str) -> list[dict[str, Any]]:
    """Rows of a raw parquet file of the pin (pyarrow ``to_pylist``, file order)."""
    import pyarrow.parquet as pq

    return pq.read_table(raw_file(rel)).to_pylist()


def _hf_cache() -> str:
    return str(paths.hot(paths.data_rel(HF_PIN)))


def hf_dataset(dataset_id: str, *, name: str | None, split: str, revision: str) -> Sequence[Mapping[str, Any]]:
    """``datasets.load_dataset(dataset_id, name, split=, revision=)`` from the pinned datasets cache."""
    from datasets import load_dataset

    return load_dataset(dataset_id, name=name, split=split, revision=revision, cache_dir=_hf_cache())


def parquet_url(url: str, *, split: str) -> Sequence[Mapping[str, Any]]:
    """``load_dataset("parquet", data_files={split: url})`` from the pinned datasets cache (old ContractNLI /
    LongHealth readers: the Hub's parquet files at a pinned commit)."""
    from datasets import load_dataset

    return load_dataset("parquet", data_files={split: url}, split=split, cache_dir=_hf_cache())


# ------------------------------------------------------------------------------------------------- token counts
def filter_tokenizer(rules: GlobalsConfig) -> PreTrainedTokenizerBase:
    """The pinned tokenizer every item-length filter counts with (module doc)."""
    from kvt.config.load import load_model
    from kvt.models.registry import load_tokenizer

    return load_tokenizer(load_model(rules.items.filter_tokenizer))


_DIGESTS: weakref.WeakKeyDictionary[object, str] = weakref.WeakKeyDictionary()


def tokenizer_digest(tok: PreTrainedTokenizerBase) -> str:
    """sha256 (16 hex) of the tokenizer's serialized backend (its vocabulary, merges, normalizer and pre-tokenizer):
    two tokenizers with one digest count tokens alike."""
    if tok not in _DIGESTS:
        backend = getattr(tok, "backend_tokenizer", None)
        if backend is not None:
            blob = backend.to_str()
        elif hasattr(tok, "get_vocab"):
            blob = json.dumps(sorted(tok.get_vocab().items()))
        else:   # a vocabulary-less stand-in (tests): its class and size
            blob = json.dumps([type(tok).__qualname__, getattr(tok, "vocab_size", None)])
        _DIGESTS[tok] = hashlib.sha256(blob.encode()).hexdigest()[:16]
    return _DIGESTS[tok]


def count_tokens(name: str, tok: PreTrainedTokenizerBase, texts: Mapping[str, str | None],
                 compute: Callable[[str], int] | None = None) -> dict[str, int]:
    """key -> token count of ``texts[key]`` with ``tok`` (``add_special_tokens=False``); a None text counts -1 (too long
    to tokenize). Cached as ``_hot/tokcache/<name>-<tokenizer digest>.json`` (only ever grows)."""
    path = paths.tokcache_dir() / f"{name}-{tokenizer_digest(tok)}.json"
    have: dict[str, int] = json.loads(read_text(path)) if path.exists() else {}
    todo = [k for k in texts if k not in have]
    if todo:
        count = compute or (lambda t: len(tok.encode(t, add_special_tokens=False)))
        for k in todo:
            t = texts[k]
            have[k] = -1 if t is None else int(count(t))
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(have, sort_keys=True))
    return {k: have[k] for k in texts}
