from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dataset_v3 = _load("onetriangle_dataset_v3", "dataset_v3.py")
dataset_v1 = _load("onetriangle_dataset_v1", "dataset.py")


def test_deterministic_shared_distribution_and_unique_facts() -> None:
    first = dataset_v3.build_dataset(
        seed=77, train_documents=32, dev_documents=32, test_documents=32
    )
    second = dataset_v3.build_dataset(
        seed=77, train_documents=32, dev_documents=32, test_documents=32
    )
    changed = dataset_v3.build_dataset(
        seed=78, train_documents=32, dev_documents=32, test_documents=32
    )
    assert first == second
    assert first != changed

    splits = first["splits"]
    signatures = [document["fact_signature"] for docs in splits.values() for document in docs]
    assert len(signatures) == len(set(signatures))
    owner_first_names = {
        split: {
            document["questions"][1]["answer"].split()[0]
            for document in documents
        }
        for split, documents in splits.items()
    }
    assert owner_first_names["train"] == owner_first_names["dev"] == owner_first_names["test"]


def test_four_grounded_tasks_controls_lengths_and_distractors() -> None:
    corpus = dataset_v3.build_dataset(
        seed=9, train_documents=20, dev_documents=8, test_documents=8
    )
    categories = {
        "exact_identifier_copy", "service_owner_lookup",
        "two_hop_route_to_runbook", "grounded_capacity_arithmetic",
    }
    observed_lengths = set()
    observed_titles = set()
    for documents in corpus["splits"].values():
        for document in documents:
            assert {question["category"] for question in document["questions"]} == categories
            assert all(question["answer"] in document["context"] for question in document["questions"][:3])
            assert document["context"].count("Service ") >= 3
            length = dataset_v3.approximate_token_count(document["context"])
            assert 256 <= length <= 1060
            observed_lengths.add(min(dataset_v3.TARGET_LENGTHS, key=lambda target: abs(target - length)))
            observed_titles.add(document["context"].splitlines()[0])
            control = document["control"]
            assert control["wrong_context_question0_answer"] in control["wrong_context"]
            assert document["questions"][0]["answer"] not in control["wrong_context"]
            assert all(
                question["answer"] in control["wrong_context"]
                for question in document["questions"][1:3]
            )
    assert len(observed_lengths) >= 4
    assert len(observed_titles) >= 3


def test_schema_is_compatible_and_training_loader_seals_test(tmp_path: Path) -> None:
    corpus = dataset_v3.build_dataset(
        train_documents=6, dev_documents=3, test_documents=4
    )
    # Existing benchmark integrity checks must accept the new corpus unchanged.
    dataset_v1.assert_split_integrity(corpus["splits"])
    path = tmp_path / "dataset-v3.json"
    path.write_text(json.dumps(corpus))
    visible = dataset_v3.load_training_splits(path)
    assert set(visible) == {"train", "dev"}
    assert "test" not in visible
    assert corpus["metadata"]["test_split_sealed_before_training"] is True
    assert corpus["metadata"]["source_evidence"]["external_or_natural_corpus_used"] is False


@pytest.mark.parametrize("field", ["train_documents", "dev_documents", "test_documents"])
def test_counts_must_be_positive_integers(field: str) -> None:
    kwargs = {"train_documents": 2, "dev_documents": 2, "test_documents": 2}
    kwargs[field] = 0
    with pytest.raises(ValueError, match="positive integers"):
        dataset_v3.build_dataset(**kwargs)
