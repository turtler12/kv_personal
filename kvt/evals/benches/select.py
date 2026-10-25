"""Deterministic row selection of the option benches: item ids (:func:`exact_id`) and their order are fixed by sha256
keys.

A row's key is sha256 over (namespace, dataset, split, row index, example id, content hash) joined by NUL; grouped
benches order documents by sha256(namespace NUL document), their questions by row key."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = ["Sample", "sampled_documents", "select", "whole_documents"]


@dataclass(frozen=True)
class Sample:
    """One eligible dataset row."""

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
        """``<dataset>:<split>:<row index>:<example id>:<content sha256>``."""
        return f"{self.dataset}:{self.split}:{self.row_index}:{self.example_id}:{self.content_hash}"


def select(records: Iterable[Mapping[str, object]], *, dataset: str, split: str, text_key: str, id_key: str | None,
           namespace: str, metadata_keys: Sequence[str]) -> list[Sample]:
    """Every row whose ``text_key`` is a non-blank string, in selection-key order (any prefix is a valid eval set)."""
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


def _docs_in_order(samples: Sequence[Sample], group_key: str, namespace: str) -> dict[str, list[Sample]]:
    """document -> its samples in selection-key order; documents in sha256(namespace NUL document) order."""
    from kvt.evals.benches.core import salted_sha

    by_doc: dict[str, list[Sample]] = {}
    for s in samples:
        by_doc.setdefault(str(s.metadata[group_key]), []).append(s)
    return {d: sorted(by_doc[d], key=lambda s: s.selection_key)
            for d in sorted(by_doc, key=lambda d: salted_sha(namespace, d))}


def whole_documents(samples: Sequence[Sample], *, group_key: str, namespace: str) -> list[Sample]:
    """Documents in hash order, each document's questions in selection-key order."""
    return [s for qs in _docs_in_order(samples, group_key, namespace).values() for s in qs]


def sampled_documents(samples: Sequence[Sample], *, group_key: str, namespace: str, n_docs: int,
                      questions_per_doc: int) -> list[Sample]:
    """The first ``questions_per_doc`` questions of the first ``n_docs`` documents (hash order) having at least that
    many."""
    docs = [qs for qs in _docs_in_order(samples, group_key, namespace).values() if len(qs) >= questions_per_doc]
    if len(docs) < n_docs:
        raise ValueError(f"only {len(docs)} documents have >= {questions_per_doc} questions; need {n_docs}")
    return [s for qs in docs[:n_docs] for s in qs[:questions_per_doc]]
