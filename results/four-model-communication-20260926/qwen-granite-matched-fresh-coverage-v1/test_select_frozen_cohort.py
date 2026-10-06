from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("fresh_selector", Path(__file__).with_name("select_frozen_cohort.py"))
assert SPEC is not None and SPEC.loader is not None
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


def inventories():
    result = {}
    for split in ("dev", "train"):
        rows = []
        for b, bucket in enumerate(selector.BUCKETS):
            for number in range(48 if split == "dev" else 500):
                case_id = f"{split}-{b}-{number:04}"
                rows.append({
                    "id": case_id, "article_sha256": selector.canonical(case_id),
                    "prefix_bucket": bucket, "split": split,
                    "study_split": "candidate_validation" if split == "dev" else "training",
                    "granite_prefix_quantile_stratum": selector.STRATA[number % 4],
                    "audit_only_eligible_candidate": True,
                    "prospective_candidate_order_sha256": selector.order_hash(split, case_id),
                    **({"prospective_training_order_sha256": selector.order_hash("training-order", case_id)}
                       if split == "train" else {}),
                })
        result[split] = {
            "split": split, "study_split": rows[0]["study_split"],
            "selection_performed": False, "eligible_candidates": rows,
            "eligible_inventory_sha256": selector.canonical(rows),
            "eligible_case_ids_sha256": selector.canonical([r["id"] for r in rows]),
        }
    return result


def rehash(value, split):
    rows = value[split]["eligible_candidates"]
    value[split]["eligible_inventory_sha256"] = selector.canonical(rows)
    value[split]["eligible_case_ids_sha256"] = selector.canonical([r["id"] for r in rows])


def run(value):
    return selector.select(value, exposed_articles=set(), exposed_cases=set())


def test_exact_quotas_deterministic_order_and_donors():
    value = inventories()
    before = deepcopy(value)
    result = run(value)
    assert value == before
    assert len(result["validation_cases"]) == 64
    assert len(result["training_cases"]) == 960
    assert len(set(result["validation_ids"] + result["training_ids"])) == 1024
    assert len({r["article_sha256"] for r in result["validation_cases"] + result["training_cases"]}) == 1024
    for bucket in selector.BUCKETS:
        for q in selector.STRATA:
            assert sum(r["prefix_bucket"] == bucket and r["granite_prefix_quantile_stratum"] == q
                       for r in result["validation_cases"]) == 8
        rows = [r for r in result["validation_cases"] if r["prefix_bucket"] == bucket]
        assert [result["wrong_source_ids"][r["id"]] for r in rows] == [r["id"] for r in rows[1:] + rows[:1]]
    assert result["operative_training_ids"] == sorted(result["training_ids"], key=lambda case: (selector.order_hash("training-order", case), case))
    assert [row["step"] for row in result["training_order"]] == list(range(1, 961))
    assert all(result[k] is False for k in selector.FLAGS)


def test_inventory_order_does_not_affect_frozen_cohort():
    value = inventories()
    expected = run(value)
    for split in value:
        value[split]["eligible_candidates"].reverse()
        rehash(value, split)
    assert run(value) == expected


@pytest.mark.parametrize("split", ["dev", "train"])
def test_insufficient_bucket_fails_without_fallback(split):
    value = inventories()
    bucket = selector.BUCKETS[0]
    value[split]["eligible_candidates"] = [r for r in value[split]["eligible_candidates"] if r["prefix_bucket"] != bucket]
    rehash(value, split)
    with pytest.raises(selector.SelectionError, match="insufficient"):
        run(value)


def test_exposed_article_is_rejected():
    value = inventories()
    article = value["dev"]["eligible_candidates"][0]["article_sha256"]
    with pytest.raises(selector.SelectionError, match="recorded exposure"):
        selector.select(value, exposed_articles={article}, exposed_cases=set())


def test_dev_train_article_overlap_is_rejected():
    value = inventories()
    value["train"]["eligible_candidates"][0]["article_sha256"] = value["dev"]["eligible_candidates"][0]["article_sha256"]
    rehash(value, "train")
    with pytest.raises(selector.SelectionError, match="DEV/TRAIN"):
        run(value)


def test_cross_bucket_articles_cannot_be_selected_twice():
    value = inventories()
    dev = value["dev"]["eligible_candidates"]
    first = next(r for r in dev if r["prefix_bucket"] == selector.BUCKETS[0])
    second = next(r for r in dev if r["prefix_bucket"] == selector.BUCKETS[1])
    second["article_sha256"] = first["article_sha256"]
    rehash(value, "dev")
    result = run(value)
    articles = [r["article_sha256"] for r in result["validation_cases"]]
    assert len(articles) == len(set(articles)) == 64


def test_changed_prospective_hash_is_rejected_even_with_rehashed_inventory():
    value = inventories()
    value["train"]["eligible_candidates"][0]["prospective_candidate_order_sha256"] = "0" * 64
    rehash(value, "train")
    with pytest.raises(selector.SelectionError, match="hash contract"):
        run(value)


def test_unbalanced_train_quartiles_are_allowed():
    value = inventories()
    for row in value["train"]["eligible_candidates"]:
        row["granite_prefix_quantile_stratum"] = "q4"
    rehash(value, "train")
    result = run(value)
    assert all(counts == {"q1": 0, "q2": 0, "q3": 0, "q4": 480}
               for counts in result["training_quartile_counts"].values())
