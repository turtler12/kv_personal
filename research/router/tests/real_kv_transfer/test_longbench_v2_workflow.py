from __future__ import annotations

import pytest

from router.research.real_kv_transfer.longbench_v2 import CATEGORIES, freeze_sample, score_results, validate_cases
from router.research.real_kv_transfer.longbench_v2_runner import _legacy_tuple
from router.research.real_kv_transfer.mapper import CacheLayer


class Tok:
    def __init__(self, scale: int = 1): self.scale = scale
    def encode(self, text: str, add_special_tokens: bool = True): return list(range(max(1, len(text.split()) * self.scale)))


def test_mapper_native_cache_layers_convert_for_direct_consumption():
    key, value = object(), object()
    assert _legacy_tuple((CacheLayer(keys=key, values=value),)) == ((key, value),)


def rows():
    out=[]
    for cat in CATEGORIES:
        for i in range(12):
            out.append({"_id": f"{cat}-{i}", "category": cat, "question": f"ctx {'x '*i} question?", "choices": ["one", "two", "three", "four"], "answer": "ABCD"[i % 4]})
    return out


def test_freeze_is_balanced_deterministic_and_hashable(tmp_path):
    a = freeze_sample(rows(), source_tokenizer=Tok(), target_tokenizer=Tok())
    b = freeze_sample(rows(), source_tokenizer=Tok(), target_tokenizer=Tok())
    assert [x["id"] for x in a] == [x["id"] for x in b]
    validate_cases(a)
    assert len(a) == 60
    assert all(c["source_token_count"] <= 65536 and c["target_token_count"] <= 65536 for c in a)
    assert all(c["provenance"]["row_sha256"] for c in a)


def test_freeze_fails_closed_on_schema_and_length():
    bad = rows()
    bad[0] = {**bad[0], "category": "other"}
    with pytest.raises(ValueError, match="official categories"):
        freeze_sample(bad, source_tokenizer=Tok(), target_tokenizer=Tok())
    too_long = rows()
    too_long[0] = {**too_long[0], "question": "x " * 70000}
    cases = freeze_sample(too_long, source_tokenizer=Tok(), target_tokenizer=Tok())
    assert too_long[0]["_id"] not in {c["id"] for c in cases}


def test_score_reports_malformed_ci_disagreements_and_slices():
    cases = freeze_sample(rows(), source_tokenizer=Tok(), target_tokenizer=Tok())
    results=[]
    for c in cases:
        for variant, answer in (("target_native", c["expected_answer"]), ("mapped", "Z" if c is cases[0] else c["expected_answer"]), ("direct", "A")):
            results.append({"case_id": c["id"], "variant": variant, "generated_text": answer, "answer": answer if answer in "ABCD" else None})
    report = score_results(cases, results, bootstrap_samples=100)
    assert report["variants"]["target_native"]["accuracy"] == 1.0
    assert report["variants"]["mapped"]["malformed"] == 1
    assert any(row["case_id"] == cases[0]["id"] for row in report["disagreements"])
    assert set(report["category_slices"]) == set(CATEGORIES)
    assert report["mapped_minus_native_bootstrap_ci"][0] <= 0
