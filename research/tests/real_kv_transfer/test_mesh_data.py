"""Tests for deterministic four-model mesh corpora."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from router.research.real_kv_transfer.mesh_data import (
    CATEGORIES,
    COLORS,
    WIKITEXT_REPO,
    _article_blocks,
    build_wikitext_pin,
    load_wikitext_cases,
    make_cases,
    score_answer,
    validate_case_balance,
)


def test_make_cases_is_deterministic_balanced_and_counterfactual() -> None:
    first = make_cases(24, seed=17)
    second = make_cases(24, seed=17)
    assert first == second
    assert len(first) == 24 * len(CATEGORIES)
    assert len({case["id"] for case in first}) == len(first)
    validate_case_balance(first)
    cells: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for case in first:
        assert case["answer"] != case["counterfactual_answer"]
        assert case["answer"] in case["document"]
        assert case["counterfactual_answer"] in case["counterfactual_document"]
        assert case["answer"] not in case["instruction"]
        assert len(case["records"]) == case["record_count"]
        assert len(case["document"]) == len(case["counterfactual_document"])
        if case["category"] == "comparison":
            assert sum(record["candidate"] for record in case["records"]) == 8
        cells[(case["category"], case["record_count"])][case["answer"]] += 1
    assert set(cells) == {(category, count) for category in CATEGORIES for count in (8, 16, 32)}
    assert all(set(counts) == set(COLORS) for counts in cells.values())


def test_different_seed_changes_novel_keys() -> None:
    one = make_cases(24, seed=1)
    two = make_cases(24, seed=2)
    assert {case["id"] for case in one}.isdisjoint(case["id"] for case in two)
    assert one[0]["document"] != two[0]["document"]


def test_score_answer_is_exact_and_requires_termination() -> None:
    assert score_answer("amber", "amber", True)
    assert score_answer(" amber\n", "amber", True)
    assert not score_answer("Amber", "amber", True)
    assert not score_answer("amber.", "amber", True)
    assert not score_answer("amber", "amber", False)


def test_make_cases_rejects_cells_too_small_for_eight_answers() -> None:
    try:
        make_cases(23, seed=1)
    except ValueError as exc:
        assert "eight answers" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_local_wikitext_loader_is_article_disjoint_and_fingerprinted(tmp_path) -> None:
    rows: list[str] = []
    paragraph = " ".join(["This is a deterministic article sentence."] * 90)
    for index in range(120):
        rows.extend([f"= Article {index} =", f"{paragraph} Unique marker {index:03d}."])
    parquet = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": rows}), parquet)
    manifest = build_wikitext_pin([parquet])
    assert manifest["files"][0]["bytes"] == parquet.stat().st_size
    assert len(manifest["files"][0]["sha256"]) == 64
    assert manifest["license"].startswith("Creative Commons")
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps(manifest))

    splits = {
        split: load_wikitext_cases(
            [parquet],
            split=split,
            count=3,
            seed=91,
            prefix_chars=300,
            continuation_chars=200,
            pin_path=pin,
        )
        for split in ("train", "dev", "test")
    }
    assert all(load_wikitext_cases(
        [parquet], split="test", count=3, seed=91, prefix_chars=300,
        continuation_chars=200, pin_path=pin
    ) == splits["test"] for _ in range(2))
    hashes = [{row["article_sha256"] for row in values} for values in splits.values()]
    assert hashes[0].isdisjoint(hashes[1])
    assert hashes[0].isdisjoint(hashes[2])
    assert hashes[1].isdisjoint(hashes[2])
    assert all(len(row["document_sha256"]) == 64 for values in splits.values() for row in values)
    assert all(
        row["continuation"].startswith(" ")
        and not row["document"].endswith(" ")
        for values in splits.values()
        for row in values
    )


def test_wikitext_subsection_heading_stays_inside_article() -> None:
    body = " ".join(["article body words"] * 30)
    articles = _article_blocks(
        [
            "= First Article =",
            body,
            "= = Subsection = =",
            body,
            "= Second Article =",
            body,
        ]
    )
    assert len(articles) == 2
    assert "= = Subsection = =" in articles[0]
    assert articles[1].startswith("= Second Article =")


def test_wikitext_loader_rejects_missing_unpinned_and_changed_files(tmp_path) -> None:
    rows = ["= Article =", " ".join(["deterministic words"] * 100)]
    parquet = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": rows}), parquet)
    manifest = build_wikitext_pin([parquet])
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps(manifest))

    missing_manifest = json.loads(json.dumps(manifest))
    missing_manifest["files"].append(
        {"path": str(tmp_path / "second.parquet"), "sha256": "0" * 64, "bytes": 1}
    )
    pin.write_text(json.dumps(missing_manifest))
    with pytest.raises(ValueError, match="missing parquet files"):
        load_wikitext_cases([parquet], split="train", count=1, seed=1, pin_path=pin)
    pin.write_text(json.dumps(manifest))

    with pytest.raises(FileNotFoundError):
        load_wikitext_cases(
            [tmp_path / "missing.parquet"], split="train", count=1, seed=1, pin_path=pin
        )
    other = tmp_path / "other.parquet"
    pq.write_table(pa.table({"text": rows}), other)
    with pytest.raises(ValueError, match="frozen pin"):
        load_wikitext_cases([other], split="train", count=1, seed=1, pin_path=pin)

    pq.write_table(pa.table({"text": [*rows, "changed"]}), parquet)
    with pytest.raises(ValueError, match="(size|hash) differs"):
        load_wikitext_cases([parquet], split="train", count=1, seed=1, pin_path=pin)


def test_wikitext_slicing_uses_contiguous_word_boundaries(tmp_path) -> None:
    # Distinct word widths make a character-index regression easy to detect.
    paragraph = " ".join(f"word{index:04d}" for index in range(600))
    rows = ["= Boundary Article =", paragraph]
    parquet = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": rows}), parquet)
    manifest = build_wikitext_pin([parquet])
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps(manifest))
    split = next(
        name
        for name, bounds in {"train": range(70), "dev": range(70, 85), "test": range(85, 100)}.items()
        if int(hashlib.sha256("\n".join(rows).encode()).hexdigest()[:8], 16) % 100 in bounds
    )
    case = load_wikitext_cases(
        [parquet],
        split=split,
        count=1,
        seed=4,
        prefix_chars=303,
        continuation_chars=207,
        pin_path=pin,
    )[0]
    normalized = " ".join("\n".join(rows).split())
    combined = case["document"] + case["continuation"]
    assert normalized.startswith(combined)
    assert case["continuation"].startswith(" ")
    assert not case["document"].endswith(" ")
    assert combined[-1] != " "


def test_wikitext_loader_deduplicates_articles_before_count_selection(tmp_path) -> None:
    body = " ".join(["duplicate article body words"] * 100)
    duplicate_rows = ["= Duplicate Article =", body]
    duplicate_article = "\n".join(duplicate_rows)
    duplicate_hash = hashlib.sha256(duplicate_article.encode()).hexdigest()
    percentile = int(duplicate_hash[:8], 16) % 100
    split = "train" if percentile < 70 else ("dev" if percentile < 85 else "test")

    unique_rows: list[str] | None = None
    unique_hash = ""
    for index in range(1_000):
        candidate_rows = [
            f"= Unique Article {index} =",
            body + f" unique marker {index}",
        ]
        candidate = "\n".join(candidate_rows)
        candidate_hash = hashlib.sha256(candidate.encode()).hexdigest()
        candidate_percentile = int(candidate_hash[:8], 16) % 100
        candidate_split = (
            "train" if candidate_percentile < 70
            else ("dev" if candidate_percentile < 85 else "test")
        )
        if candidate_split == split:
            unique_rows, unique_hash = candidate_rows, candidate_hash
            break
    assert unique_rows is not None
    seed = next(
        value
        for value in range(1_000)
        if hashlib.sha256(f"{value}:{duplicate_hash}".encode()).hexdigest()
        < hashlib.sha256(f"{value}:{unique_hash}".encode()).hexdigest()
    )
    rows = [*duplicate_rows, *duplicate_rows, *duplicate_rows, *unique_rows]
    parquet = tmp_path / "duplicates.parquet"
    pq.write_table(pa.table({"text": rows}), parquet)
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps(build_wikitext_pin([parquet])))

    cases = load_wikitext_cases(
        [parquet], split=split, count=2, seed=seed,
        prefix_chars=300, continuation_chars=200, pin_path=pin,
    )
    assert len(cases) == 2
    assert len({case["id"] for case in cases}) == 2
    assert len({case["article_sha256"] for case in cases}) == 2
    with pytest.raises(ValueError, match="requested 3 unique .* articles, found 2"):
        load_wikitext_cases(
            [parquet], split=split, count=3, seed=seed,
            prefix_chars=300, continuation_chars=200, pin_path=pin,
        )


def test_wikitext_loader_rejects_wrong_pin_without_network(tmp_path) -> None:
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"repo": WIKITEXT_REPO, "revision": "wrong"}))
    try:
        load_wikitext_cases([], split="test", count=1, seed=1, pin_path=pin)
    except ValueError as exc:
        assert "frozen revision" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
