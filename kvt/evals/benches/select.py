"""Deterministic row selection of the option benches, bit-compatible with the old ``kvt/data.py``
``select_deterministic_samples`` and ``kvt/benchmarks/spec.py`` (``_whole_documents``, ``_sampled_documents``), so item
ids (``exact_id``) and their order equal the old eval sets.

A row's selection key is sha256 over (namespace, dataset name, split, row index, example id, content hash) joined by
NUL; rows are taken in key order. Grouped benches order whole documents by sha256(namespace NUL document) and their
questions by selection key; document-sampled benches keep the first ``questions_per_doc`` questions of the first
``n_docs`` documents with at least that many.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = ["Sample", "sampled_documents", "select", "whole_documents"]


@dataclass(frozen=True)
class Sample:
    """One eligible dataset row (old ``DatasetExample``)."""

    dataset: str
    split: str
    row_index: int
    example_id: str
    content_hash: str
    selection_key: str
    text: str
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def exact_id(self) -> str:
        """``<dataset>:<split>:<row index>:<example id>:<content sha256>`` (the old item id)."""
        return f"{self.dataset}:{self.split}:{self.row_index}:{self.example_id}:{self.content_hash}"


def select(records: Iterable[Mapping[str, object]], *, dataset: str, split: str, text_key: str, id_key: str | None,
           namespace: str, metadata_keys: Sequence[str]) -> list[Sample]:
    """Every row whose ``text_key`` is a non-blank string, in selection-key order (the old selection with ``count`` =
    all eligible rows; any prefix is the old ``--examples`` set)."""
    out = []
    for row_index, record in enumerate(records):
        raw = record.get(text_key)
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        raw_id = record.get(id_key) if id_key else None
        example_id = str(raw_id if raw_id is not None else row_index)
        key = hashlib.sha256("\0".join([namespace, dataset, split, str(row_index), example_id, digest])
                             .encode("utf-8")).hexdigest()
        out.append(Sample(dataset=dataset, split=split, row_index=row_index, example_id=example_id,
                          content_hash=digest, selection_key=key, text=text,
                          metadata={k: record[k] for k in metadata_keys if k in record}))
    return sorted(out, key=lambda s: s.selection_key)


def _by_doc(samples: Sequence[Sample], group_key: str) -> dict[str, list[Sample]]:
    by_doc: dict[str, list[Sample]] = {}
    for s in samples:
        by_doc.setdefault(str(s.metadata[group_key]), []).append(s)
    return by_doc


def _doc_order(namespace: str, doc: str) -> str:
    return hashlib.sha256(f"{namespace}\0{doc}".encode()).hexdigest()


def whole_documents(samples: Sequence[Sample], *, group_key: str, namespace: str) -> list[Sample]:
    """Documents in hash order, each document's questions in selection-key order (old ``_whole_documents``)."""
    by_doc = _by_doc(samples, group_key)
    return [s for d in sorted(by_doc, key=lambda d: _doc_order(namespace, d))
            for s in sorted(by_doc[d], key=lambda s: s.selection_key)]


def sampled_documents(samples: Sequence[Sample], *, group_key: str, namespace: str, n_docs: int,
                      questions_per_doc: int) -> list[Sample]:
    """The first ``n_docs`` documents (hash order) with >= ``questions_per_doc`` questions, the first
    ``questions_per_doc`` questions of each (old ``_sampled_documents``)."""
    by_doc = _by_doc(samples, group_key)
    docs = [d for d in sorted(by_doc, key=lambda d: _doc_order(namespace, d))
            if len(by_doc[d]) >= questions_per_doc][:n_docs]
    if len(docs) < n_docs:
        raise ValueError(f"only {len(docs)} documents have >= {questions_per_doc} questions; need {n_docs}")
    return [s for d in docs for s in sorted(by_doc[d], key=lambda s: s.selection_key)[:questions_per_doc]]
