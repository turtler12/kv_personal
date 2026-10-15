"""CPU-only tests for frozen natural-bundle verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import verify_natural_bundle as verifier


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(character) for character in text]


class FakeProtocol:
    front = [101]
    back = [102]

    @classmethod
    def prefix(cls, ids):
        return [*cls.front, *ids]

    @classmethod
    def suffix(cls, ids):
        return [*ids, *cls.back]


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _case(split: str, budget: int, index: int) -> dict:
    prefix = f"Evidence:\n{split}-{budget}-{index}-" + "x" * (20 + index) + "\n\n"
    suffix = f"Question {split}-{budget}-{index}?\nA. one\nB. two\nC. three\nD. four\nAnswer:"
    document_hash = hashlib.sha256(prefix.encode()).hexdigest()
    tokenizer = FakeTokenizer()
    return {
        "id": f"case:{split}:{budget}:{index}",
        "split": split,
        "task": "longbench_v2_multiple_choice",
        "prefix": prefix,
        "suffix": suffix,
        "answer": "B",
        "supervised_answer": "The correct answer is (B)",
        "budget": budget,
        "document_sha256": document_hash,
        "target_prefix_tokens": len(tokenizer.encode(prefix)),
        "target_suffix_tokens": len(tokenizer.encode(suffix)),
        "source_plain_tokens": len(tokenizer.encode(prefix)),
        "metadata": {"support_risk": "middle omitted" if index == 1 else None},
    }


def _fixture(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    counts = {"train": 2, "dev": 2, "final": 2}
    files = {}
    for split, count in counts.items():
        cases = [
            _case(split, budget, index)
            for budget in verifier.BUDGETS
            for index in range(count)
        ]
        raw = json.dumps(cases).encode()
        (bundle / f"{split}.json").write_bytes(raw)
        files[f"{split}.json"] = {
            "sha256": _hash(raw),
            "cases": len(cases),
            "distinct_documents": len({case["document_sha256"] for case in cases}),
        }
    manifest = {
        "dataset": verifier.UPSTREAM_DATASET,
        "revision": verifier.UPSTREAM_REVISION,
        "files": files,
        "final_outcomes_seen": False,
        "document_splits_disjoint": True,
        "source_position_limit": 100_000,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    source = tmp_path / "source-revision"
    target = tmp_path / "target-revision"
    for snapshot in (source, target):
        snapshot.mkdir()
        (snapshot / "config.json").write_text("{}")
        (snapshot / "tokenizer.json").write_text(f'{{"name":"{snapshot.name}"}}')
        (snapshot / "weights.safetensors").write_text("must not be hashed")
    return bundle, source, target, counts


def _verify(tmp_path: Path):
    bundle, source, target, counts = _fixture(tmp_path)
    receipt = verifier.verify_bundle(
        bundle=bundle,
        source_path=source,
        target_path=target,
        source_tokenizer=FakeTokenizer(),
        target_tokenizer=FakeTokenizer(),
        source_config=SimpleNamespace(max_position_embeddings=100_000, to_dict=lambda: {"max_position_embeddings": 100_000}),
        target_config={"max_position_embeddings": 100_000},
        source_protocol=FakeProtocol,
        target_protocol=FakeProtocol,
        source_revision="source-revision",
        target_revision="target-revision",
        expected_counts=counts,
    )
    return receipt, bundle, source, target, counts


def test_verifies_frozen_splits_exact_framing_donors_and_characterization(tmp_path) -> None:
    receipt, _, _, _, _ = _verify(tmp_path)

    assert receipt["passed"] is True
    assert receipt["outcomes_loaded_or_seen"] is False
    assert receipt["document_splits_disjoint"] is True
    assert len(receipt["cases"]) == 12
    assert all(row["wrong_source_id"] != row["id"] for row in receipt["cases"])
    assert len({row["wrong_source_id"] for row in receipt["cases"]}) > 1
    summary = receipt["summaries"]["final"]["32768"]
    assert summary["contains_target_prefix_below_16k"] is True
    assert summary["target_prefix_positions"]["min"] < summary["target_prefix_positions"]["max"]
    assert summary["support_risk_cases"] == 1
    assert "weights.safetensors" not in receipt["source"]["identity_file_sha256"]


def test_rejects_frozen_hash_drift_without_modifying_bundle(tmp_path) -> None:
    _, bundle, source, target, counts = _verify(tmp_path)
    before = {path.name: path.read_bytes() for path in bundle.iterdir()}
    (bundle / "final.json").write_text("[]")

    with pytest.raises(verifier.BundleVerificationError, match="hash mismatch"):
        verifier.verify_bundle(
            bundle=bundle,
            source_path=source,
            target_path=target,
            source_tokenizer=FakeTokenizer(),
            target_tokenizer=FakeTokenizer(),
            source_config={"max_position_embeddings": 100_000},
            target_config={},
            source_protocol=FakeProtocol,
            target_protocol=FakeProtocol,
            source_revision="source-revision",
            target_revision="target-revision",
            expected_counts=counts,
        )
    assert {path.name: path.read_bytes() for path in bundle.iterdir() if path.name != "final.json"} == {
        name: value for name, value in before.items() if name != "final.json"
    }


def test_rejects_revision_count_source_window_and_missing_donor(tmp_path, monkeypatch) -> None:
    bundle, source, target, counts = _fixture(tmp_path)
    common = dict(
        bundle=bundle,
        source_path=source,
        target_path=target,
        source_tokenizer=FakeTokenizer(),
        target_tokenizer=FakeTokenizer(),
        source_config={"max_position_embeddings": 100_000},
        target_config={},
        source_protocol=FakeProtocol,
        target_protocol=FakeProtocol,
        source_revision="source-revision",
        target_revision="target-revision",
        expected_counts=counts,
    )
    with pytest.raises(verifier.BundleVerificationError, match="expected revision"):
        verifier.verify_bundle(**dict(common, source_revision="different"))
    with pytest.raises(verifier.BundleVerificationError, match="expected"):
        verifier.verify_bundle(**dict(common, expected_counts={**counts, "dev": 3}))
    with pytest.raises(verifier.BundleVerificationError, match="source position limit"):
        verifier.verify_bundle(**dict(common, source_config={"max_position_embeddings": 40}))
    def no_donor(*_args, **_kwargs):
        raise ValueError("no eligible wrong-source donor fits the original query budget")

    monkeypatch.setattr(verifier, "select_natural_wrong_source_case", no_donor)
    with pytest.raises(ValueError, match="no eligible"):
        verifier.verify_bundle(**common)


def test_cli_rejects_receipt_inside_frozen_bundle(tmp_path) -> None:
    bundle, source, target, _ = _fixture(tmp_path)
    with pytest.raises(SystemExit):
        verifier.main([
            "--bundle", str(bundle),
            "--source", str(source),
            "--target", str(target),
            "--output", str(bundle / "receipt.json"),
            "--source-revision", "source-revision",
            "--target-revision", "target-revision",
        ])
