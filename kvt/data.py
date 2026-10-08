"""Deterministic calibration data selection for real KV-transfer experiments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, cast

JsonRecord = Mapping[str, Any]


def _empty_metadata() -> dict[str, Any]:
    return {}


@dataclass(frozen=True, slots=True)
class DatasetExample:
    """One immutable dataset row selected for calibration or evaluation."""

    dataset_name: str
    split: str
    row_index: int
    example_id: str
    content_hash: str
    selection_key: str
    text: str
    metadata: dict[str, Any] = field(default_factory=_empty_metadata)

    @property
    def exact_id(self) -> str:
        """Human-auditable ID that combines dataset coordinates and content hash."""

        return (
            f"{self.dataset_name}:{self.split}:{self.row_index}:"
            f"{self.example_id}:{self.content_hash}"
        )


@dataclass(frozen=True, slots=True)
class TokenizedSample:
    """A selected example after tokenizer-stable truncation."""

    exact_id: str
    content_hash: str
    token_hash: str
    token_ids: tuple[int, ...]
    sequence_length: int


@dataclass(frozen=True, slots=True)
class DatasetSelectionManifest:
    """Deterministic manifest for selected examples and token IDs."""

    dataset_name: str
    split: str
    selector: str
    sample_count: int
    samples: tuple[DatasetExample, ...]
    manifest_hash: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "split": self.split,
            "selector": self.selector,
            "sample_count": self.sample_count,
            "manifest_hash": self.manifest_hash,
            "samples": [asdict(sample) | {"exact_id": sample.exact_id} for sample in self.samples],
        }


def content_sha256(text: str) -> str:
    """Hash text bytes with a stable SHA-256 digest."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_sha256(token_ids: Sequence[int]) -> str:
    """Hash token IDs without depending on Python's non-stable repr details."""

    payload = json.dumps([int(token) for token in token_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_selection_key(
    *,
    namespace: str,
    dataset_name: str,
    split: str,
    row_index: int,
    example_id: str,
    content_hash: str,
) -> str:
    """Build the deterministic sorting key used for sample selection."""

    payload = "\0".join(
        [namespace, dataset_name, split, str(row_index), str(example_id), content_hash]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_deterministic_samples(
    records: Iterable[JsonRecord],
    *,
    dataset_name: str,
    split: str,
    count: int,
    text_key: str = "text",
    id_key: str | None = None,
    namespace: str = "qwen3-kv-transfer-v1",
    min_chars: int = 1,
    exclude_content_hashes: set[str] | frozenset[str] | None = None,
    metadata_keys: Sequence[str] = (),
    max_rows: int | None = None,
) -> DatasetSelectionManifest:
    """Select stable examples by hashing immutable row coordinates and content.

    The input iteration order is treated as the canonical dataset row order. Every
    chosen sample records both the row coordinate and the content hash, so a later
    run can detect dataset drift even if the provider reuses an ID.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    if min_chars < 0:
        raise ValueError("min_chars must be non-negative")
    if max_rows is not None and max_rows < count:
        raise ValueError("max_rows must be at least count")

    excluded = exclude_content_hashes or set()
    candidates: list[DatasetExample] = []
    for row_index, record in enumerate(records):
        if max_rows is not None and row_index >= max_rows:
            break
        raw_text = record.get(text_key)
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if len(text) < min_chars:
            continue
        digest = content_sha256(text)
        if digest in excluded:
            continue
        raw_id = record.get(id_key) if id_key else None
        example_id = str(raw_id if raw_id is not None else row_index)
        selection_key = build_selection_key(
            namespace=namespace,
            dataset_name=dataset_name,
            split=split,
            row_index=row_index,
            example_id=example_id,
            content_hash=digest,
        )
        metadata = {key: record[key] for key in metadata_keys if key in record}
        candidates.append(
            DatasetExample(
                dataset_name=dataset_name,
                split=split,
                row_index=row_index,
                example_id=example_id,
                content_hash=digest,
                selection_key=selection_key,
                text=text,
                metadata=metadata,
            )
        )

    if len(candidates) < count:
        raise ValueError(
            f"requested {count} samples but only found {len(candidates)} eligible rows"
        )

    samples = tuple(sorted(candidates, key=lambda sample: sample.selection_key)[:count])
    manifest_hash = _manifest_hash(samples)
    return DatasetSelectionManifest(
        dataset_name=dataset_name,
        split=split,
        selector=namespace,
        sample_count=count,
        samples=samples,
        manifest_hash=manifest_hash,
    )


def load_and_select_dataset_samples(
    *,
    path: str,
    split: str,
    count: int,
    name: str | None = None,
    text_key: str = "text",
    id_key: str | None = None,
    namespace: str = "qwen3-kv-transfer-v1",
    streaming: bool = False,
    dataset_loader: Callable[..., Iterable[JsonRecord]] | None = None,
    loader_kwargs: dict[str, Any] | None = None,
    max_rows: int | None = None,
) -> DatasetSelectionManifest:
    """Load a Hugging Face dataset lazily and select deterministic samples."""

    loader: Callable[..., Iterable[JsonRecord]]
    if dataset_loader is None:
        from datasets import load_dataset  # type: ignore

        loader = cast(Callable[..., Iterable[JsonRecord]], load_dataset)
    else:
        loader = dataset_loader
    kwargs = dict(loader_kwargs or {})
    dataset = loader(path, name=name, split=split, streaming=streaming, **kwargs)
    dataset_name = path if name is None else f"{path}/{name}"
    return select_deterministic_samples(
        dataset,
        dataset_name=dataset_name,
        split=split,
        count=count,
        text_key=text_key,
        id_key=id_key,
        namespace=namespace,
        max_rows=max_rows,
    )


def tokenize_samples(
    samples: Sequence[DatasetExample],
    tokenizer: Any,
    *,
    sequence_length: int,
    add_special_tokens: bool = False,
    require_exact_length: bool = True,
    allow_empty: bool = False,
) -> tuple[TokenizedSample, ...]:
    """Tokenize selected examples while preserving exact IDs and content hashes."""

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    tokenized: list[TokenizedSample] = []
    for sample in samples:
        token_ids = tuple(_encode(tokenizer, sample.text, add_special_tokens=add_special_tokens))
        if len(token_ids) < sequence_length and require_exact_length:
            continue
        clipped = token_ids[:sequence_length]
        tokenized.append(
            TokenizedSample(
                exact_id=sample.exact_id,
                content_hash=sample.content_hash,
                token_hash=token_sha256(clipped),
                token_ids=clipped,
                sequence_length=len(clipped),
            )
        )
    if not tokenized and not allow_empty:
        raise ValueError("no samples remained after tokenization")
    return tuple(tokenized)


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    if hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    else:
        encoded = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(token) for token in encoded]


def _manifest_hash(samples: Sequence[DatasetExample]) -> str:
    payload = [
        {
            "exact_id": sample.exact_id,
            "selection_key": sample.selection_key,
            "content_hash": sample.content_hash,
        }
        for sample in samples
    ]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
