"""Tests for deterministic real KV-transfer data selection."""

from __future__ import annotations

import sys

import pytest
from router.research.real_kv_transfer.data import (
    content_sha256,
    load_and_select_dataset_samples,
    select_deterministic_samples,
    token_sha256,
    tokenize_samples,
)


def test_deterministic_selection_records_exact_ids_and_content_hashes() -> None:
    records = [
        {"id": "a", "text": "alpha text"},
        {"id": "b", "text": "beta text"},
        {"id": "c", "text": "gamma text"},
        {"id": "d", "text": "delta text"},
    ]

    first = select_deterministic_samples(
        records,
        dataset_name="fake/fineweb",
        split="train",
        count=3,
        id_key="id",
        namespace="unit-test",
    )
    second = select_deterministic_samples(
        records,
        dataset_name="fake/fineweb",
        split="train",
        count=3,
        id_key="id",
        namespace="unit-test",
    )

    assert [sample.exact_id for sample in first.samples] == [
        sample.exact_id for sample in second.samples
    ]
    assert first.manifest_hash == second.manifest_hash
    assert len({sample.selection_key for sample in first.samples}) == 3
    for sample in first.samples:
        assert sample.content_hash == content_sha256(sample.text)
        assert sample.exact_id.startswith("fake/fineweb:train:")
        assert sample.exact_id.endswith(sample.content_hash)


def test_selection_can_exclude_hashes_for_disjoint_splits() -> None:
    records = [{"text": f"sample {index}"} for index in range(10)]
    calibration = select_deterministic_samples(
        records,
        dataset_name="fake",
        split="train",
        count=4,
        namespace="unit-test",
    )
    held_out = select_deterministic_samples(
        records,
        dataset_name="fake",
        split="train",
        count=4,
        namespace="unit-test",
        exclude_content_hashes={sample.content_hash for sample in calibration.samples},
    )

    assert {sample.content_hash for sample in calibration.samples}.isdisjoint(
        {sample.content_hash for sample in held_out.samples}
    )


def test_tokenize_samples_preserves_ids_and_token_hashes() -> None:
    records = [{"id": "x", "text": "abcde"}, {"id": "y", "text": "vwxyz"}]
    manifest = select_deterministic_samples(
        records,
        dataset_name="fake",
        split="train",
        count=2,
        id_key="id",
        namespace="unit-test",
    )

    class OrdTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return [ord(char) for char in text]

    tokenized = tokenize_samples(manifest.samples, OrdTokenizer(), sequence_length=3)

    assert len(tokenized) == 2
    for sample, encoded in zip(manifest.samples, tokenized, strict=True):
        assert encoded.exact_id == sample.exact_id
        assert encoded.content_hash == sample.content_hash
        assert encoded.sequence_length == 3
        assert encoded.token_hash == token_sha256(encoded.token_ids)


def test_dataset_loader_is_injected_so_datasets_import_is_lazy() -> None:
    before = set(sys.modules)

    def loader(path: str, *, name: str | None, split: str, streaming: bool) -> list[dict[str, str]]:
        assert path == "fake/path"
        assert name == "subset"
        assert split == "train"
        assert streaming is False
        return [{"text": "one"}, {"text": "two"}, {"text": "three"}]

    manifest = load_and_select_dataset_samples(
        path="fake/path",
        name="subset",
        split="train",
        count=2,
        namespace="unit-test",
        dataset_loader=loader,
    )

    assert manifest.dataset_name == "fake/path/subset"
    assert "datasets" not in set(sys.modules) - before


def test_selection_rejects_too_few_rows() -> None:
    with pytest.raises(ValueError, match="requested 2 samples"):
        select_deterministic_samples([], dataset_name="fake", split="train", count=2)
