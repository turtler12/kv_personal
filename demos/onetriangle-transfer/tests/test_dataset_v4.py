from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys

import pytest


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))


def _load():
    spec = importlib.util.spec_from_file_location(
        "onetriangle_dataset_v4", ROOT / "dataset_v4.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dataset_v4 = _load()


def test_v4_is_deterministic_fresh_and_has_original_schema() -> None:
    first = dataset_v4.build_dataset(
        seed=20261005, train_documents=12, dev_documents=4, test_documents=6
    )
    second = dataset_v4.build_dataset(
        seed=20261005, train_documents=12, dev_documents=4, test_documents=6
    )
    assert first == second
    assert first["metadata"]["schema"].endswith(".v4")
    assert first["metadata"]["training_counterfactual_variant_documents"] == 6
    categories = {
        "exact_identifier_copy",
        "service_owner_lookup",
        "two_hop_route_to_runbook",
        "grounded_capacity_arithmetic",
    }
    for documents in first["splits"].values():
        for document in documents:
            assert len(document["questions"]) == 4
            assert {q["category"] for q in document["questions"]} == categories


def test_train_pairs_change_revision_while_preserving_other_context() -> None:
    corpus = dataset_v4.build_dataset(
        train_documents=8, dev_documents=2, test_documents=2
    )
    train = corpus["splits"]["train"]
    for base, counterfactual in zip(train[::2], train[1::2], strict=True):
        base_revision = base["questions"][0]["answer"]
        changed_revision = counterfactual["questions"][0]["answer"]
        assert base_revision != changed_revision
        def normalize(text: str) -> str:
            return re.sub(r"rev-\d{4}\.\d{3}", "<REV>", text)

        assert normalize(base["context"]) == normalize(counterfactual["context"])
        assert base["questions"][1:] == counterfactual["questions"][1:]
        assert counterfactual["training_intervention"]["variant"] == (
            "random_revision_counterfactual"
        )


def test_every_revision_and_wrong_context_are_independently_grounded() -> None:
    corpus = dataset_v4.build_dataset(
        train_documents=10, dev_documents=5, test_documents=5
    )
    revisions_seen = set()
    for documents in corpus["splits"].values():
        for document in documents:
            answer = document["questions"][0]["answer"]
            wrong = document["control"]["wrong_context_question0_answer"]
            assert answer != wrong
            assert document["context"].count(answer) == 1
            assert wrong not in document["context"]
            assert answer not in document["control"]["wrong_context"]
            assert document["control"]["wrong_context"].count(wrong) == 1
            assert document["control"]["wrong_context"] == document[
                "context"
            ].replace(answer, wrong, 1)
            rendered = re.findall(
                r"Rollback configuration is pinned to (rev-\d{4}\.\d{3})\.",
                document["context"],
            )
            assert len(rendered) == len(set(rendered))
            revisions_seen.update(rendered)
    assert len(revisions_seen) > 50


def test_loader_seals_test_and_hashes_match(tmp_path: Path) -> None:
    corpus = dataset_v4.build_dataset(
        train_documents=6, dev_documents=3, test_documents=4
    )
    path = tmp_path / "datasets-v4.json"
    path.write_text(json.dumps(corpus))
    assert set(dataset_v4.load_training_splits(path)) == {"train", "dev"}
    assert corpus["metadata"]["dev_split_sha256"] == dataset_v4._sha256(
        corpus["splits"]["dev"]
    )
    assert corpus["metadata"]["test_split_sha256"] == dataset_v4._sha256(
        corpus["splits"]["test"]
    )


@pytest.mark.parametrize("count", [0, 3])
def test_invalid_or_unpaired_training_counts_fail(count: int) -> None:
    with pytest.raises(ValueError):
        dataset_v4.build_dataset(
            train_documents=count, dev_documents=2, test_documents=2
        )
