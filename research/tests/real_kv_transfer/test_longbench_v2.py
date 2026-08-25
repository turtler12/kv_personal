from __future__ import annotations

import json
import pytest

from router.research.real_kv_transfer.longbench_v2 import (
    CATEGORIES,
    VARIANTS,
    build_parser,
    extract_answer,
    freeze_sample,
    main,
    score_results,
    validate_cases,
    write_freeze,
)


class Tok:
    model_max_length = 1000000

    def __init__(self, scale: int = 1, max_len: int | None = None):
        self.scale = scale
        self.encode_calls: list[tuple[bool, int | None]] = []
        if max_len is not None:
            self.model_max_length = max_len

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False, max_length: int | None = None):
        self.encode_calls.append((truncation, max_length))
        n = max(1, len(text.split()) * self.scale)
        if truncation and max_length is not None:
            n = min(n, max_length)
        return list(range(n))


def rows(extra_per_category: int = 2):
    out = []
    for cat in CATEGORIES:
        for i in range(10 + extra_per_category):
            out.append({"_id": f"{cat}-{i:02d}", "domain": cat, "context": "ctx " * i, "question": "question?", "choices": {"A": "one", "B": "two", "C": "three", "D": "four"}, "answer": i % 4})
    return out


def test_freeze_exact_balanced_revision_hashes_and_manifest(tmp_path):
    cases = freeze_sample(rows(), source_tokenizer=Tok(), target_tokenizer=Tok(2), seed=7, dataset_revision="rev123")
    again = freeze_sample(rows(), source_tokenizer=Tok(), target_tokenizer=Tok(2), seed=7, dataset_revision="rev123")
    assert [c["id"] for c in cases] == [c["id"] for c in again]
    validate_cases(cases)
    assert len(cases) == 60
    assert {c["provenance"]["dataset_revision"] for c in cases} == {"rev123"}
    assert all(c["prompt_sha256"] and c["source_token_count"] <= 65536 and c["target_token_count"] <= 65536 for c in cases)
    write_freeze(cases, tmp_path, seed=7, per_category=10, dataset_revision="rev123")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["dataset_revision"] == "rev123"
    assert manifest["case_count"] == 60
    assert set(manifest["category_counts"].values()) == {10}


def test_freeze_skips_truncating_rows_but_fails_schema():
    data = rows(3)
    data[0] = {**data[0], "context": "x " * 120}
    cases = freeze_sample(data, source_tokenizer=Tok(max_len=80), target_tokenizer=Tok(max_len=80), seed=1)
    assert data[0]["_id"] not in {c["id"] for c in cases}
    bad = rows()
    bad[0] = {**bad[0], "domain": "not official"}
    with pytest.raises(ValueError, match="official categories"):
        freeze_sample(bad, source_tokenizer=Tok(), target_tokenizer=Tok())


def test_freeze_bounds_eligibility_tokenization_at_cap_plus_one():
    source = Tok()
    target = Tok()
    freeze_sample(rows(), source_tokenizer=source, target_tokenizer=target)
    assert source.encode_calls
    assert target.encode_calls
    assert set(source.encode_calls) == {(True, 65_537)}
    assert set(target.encode_calls) == {(True, 65_537)}


def test_freeze_uses_shortest_exact_fit_long_fallback_when_category_is_short():
    data = rows()
    category = CATEGORIES[0]
    category_rows = [row for row in data if row["domain"] == category]
    for row in category_rows[:5]:
        row["length"] = "long"
    cases = freeze_sample(data, source_tokenizer=Tok(), target_tokenizer=Tok(), seed=3)
    selected = [case for case in cases if case["category"] == category]
    assert len(selected) == 10
    assert sum(case["upstream_length"] == "long" for case in selected) == 3


def test_freeze_redistributes_unavoidable_exact_fit_category_shortfall():
    data = rows()
    scarce = CATEGORIES[4]
    # Leave six exact-fit rows in the scarce category.  The pilot remains 60
    # items and distributes the four missing slots across categories with
    # spare eligible rows instead of truncating evidence.
    data = [row for row in data if row["domain"] != scarce or int(row["_id"].rsplit("-", 1)[1]) < 6]
    cases = freeze_sample(data, source_tokenizer=Tok(), target_tokenizer=Tok(), seed=3)
    counts = {cat: sum(case["category"] == cat for case in cases) for cat in CATEGORIES}
    assert len(cases) == 60
    assert counts[scarce] == 6
    assert sorted(counts.values()) == [6, 10, 11, 11, 11, 11]


def test_parser_is_greedy_a_to_d_only():
    assert extract_answer("B") == "B"
    assert extract_answer("Answer: c because") == "C"
    assert extract_answer("option D") == "D"
    assert extract_answer("I refuse") is None


def test_score_reports_requested_metrics_and_slices():
    cases = freeze_sample(rows(), source_tokenizer=Tok(), target_tokenizer=Tok())
    results = []
    for idx, c in enumerate(cases):
        for variant in VARIANTS:
            ans = c["expected_answer"]
            if variant == "direct":
                ans = "A"
            if variant == "mapped" and idx == 0:
                ans = "Z"
            if variant == "optimized_mapped" and idx == 1:
                ans = "A" if c["expected_answer"] != "A" else "B"
            results.append({"case_id": c["id"], "variant": variant, "generated_text": ans, "answer": ans if ans in "ABCD" else None, "truncated": variant == "direct" and idx == 0})
    report = score_results(cases, results, bootstrap_samples=100)
    assert report["variants"]["target_native"]["accuracy"] == 1.0
    assert report["variants"]["mapped"]["malformed"] == 1
    assert report["case_count"] == 60
    assert report["category_counts"] == {category: 10 for category in sorted(CATEGORIES)}
    assert report["length_counts"] == {"short": 60}
    assert report["improvement_over_direct"] is not None
    assert report["optimized_minus_native_bootstrap_ci"][0] <= 0
    assert set(report["category_slices"]) == set(CATEGORIES)
    assert set(report["length_slices"]) == {"short"}
    assert report["disagreements"]
    assert report["disagreements"][0]["case_id"]
    assert set(report["disagreements"][0]["answers"]) == set(VARIANTS)


def test_cli_validation_requires_explicit_revision_and_exact_ten():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["freeze", "--out-dir", "x", "--source-tokenizer", "s", "--target-tokenizer", "t", "--source-revision", "sr", "--target-revision", "tr"])
    with pytest.raises(SystemExit, match="exactly"):
        main(["freeze", "--dataset-revision", "rev", "--out-dir", "x", "--source-tokenizer", "s", "--target-tokenizer", "t", "--source-revision", "sr", "--target-revision", "tr", "--per-category", "9"])
