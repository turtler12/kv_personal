from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent


def load_freezer():
    spec = importlib.util.spec_from_file_location("coverage_extension_freezer_tested", ROOT / "freeze_data.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rows(module, split: str, per: int):
    result = []
    for bucket in module.BUCKETS:
        for q in module.STRATA:
            for index in range(per):
                identity = f"{split}:{bucket}:{q}:{index}"
                article = hashlib.sha256(identity.encode()).hexdigest()
                result.append({"id": identity, "split": "train" if split == "training" else "dev", "study_split": split, "article_sha256": article, "prefix_bucket": bucket, "granite_prefix_quantile_stratum": q, "render_checks": {"olmo2": {"prefix_tokens": 1, "prefix_ids": {"count": 1, "sha256": "a" * 64}}}})
    return result


def test_training_order_is_seeded_and_deterministic() -> None:
    module = load_freezer()
    sample = rows(module, "training", 256)
    first = module.training_order(sample)
    second = module.training_order(list(reversed(sample)))
    assert first == second and len(first) == 2048
    assert [row["step"] for row in first] == list(range(1, 2049))
    expected = min((row["id"] for row in sample), key=lambda case_id: (hashlib.sha256(f"2026100301:training-order:{case_id}".encode()).hexdigest(), case_id))
    assert first[0]["case_id"] == expected


def test_wrong_source_is_cyclic_within_bucket() -> None:
    module = load_freezer()
    sample = rows(module, "candidate_validation", 8)
    mapping, evidence = module.wrong_source(sample)
    for bucket in module.BUCKETS:
        group = [row["id"] for row in sample if row["prefix_bucket"] == bucket]
        assert [mapping[item] for item in group] == group[1:] + group[:1]
    assert len(evidence) == 64 and all(row["method"] == "cyclic_next_within_bucket" for row in evidence)


def test_rows_reject_exposure_overlap_and_imbalance() -> None:
    module = load_freezer()
    train = rows(module, "training", 256)
    dev = rows(module, "candidate_validation", 8)
    module.validate_rows(train, dev, set())
    with pytest.raises(module.FreezeError, match="exposed"):
        module.validate_rows(train, dev, {train[0]["article_sha256"]})
    changed = copy.deepcopy(dev)
    changed[0]["granite_prefix_quantile_stratum"] = "q2"
    with pytest.raises(module.FreezeError, match="quartile"):
        module.validate_rows(train, changed, set())


def test_closure_requires_exact_reviewed_bindings() -> None:
    module = load_freezer()
    audit = {"bytes": 1, "sha256": "a" * 64}
    exclusions = {"bytes": 2, "sha256": "b" * 64}
    closure = {"schema": "olmo-granite-coverage-extension-exposure-closure/v1", "verdict": "PASS_COMPLETE_HISTORICAL_EXPOSURE_CLOSURE", "candidate_historical_overlap_count": 0, "selection_reperformed": False, "availability_only": True, "data_audit": audit, "exclusion_registry": exclusions, **module.FLAGS}
    module.validate_closure(closure, audit, exclusions)
    closure["data_audit"] = {"bytes": 1, "sha256": "c" * 64}
    with pytest.raises(module.FreezeError, match="binding"):
        module.validate_closure(closure, audit, exclusions)


def test_actual_audit_is_balanced_and_capture_compatible() -> None:
    module = load_freezer()
    audit = json.loads((module.AUDIT_ROOT / "candidate-selection-audit-v1.json").read_text())
    registry = json.loads((module.AUDIT_ROOT / "exclusion-registry-v1.json").read_text())
    train = audit["candidate_training_cases"]
    dev = audit["candidate_validation_cases"]
    module.validate_rows(train, dev, set(registry["article_sha256s"]))
    assert sum(row["render_checks"]["olmo2"]["prefix_tokens"] for row in train + dev) == 830340
    assert module.canonical(module.training_order(train)) == module.canonical(module.training_order(list(reversed(train))))
